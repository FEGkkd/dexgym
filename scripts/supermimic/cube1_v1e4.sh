#!/usr/bin/env bash
# The same archived data and optimization budget are used by all factorial arms.
set -euo pipefail
stage=$1
root=$(realpath "$2")
prior=$(realpath "$3")
manifest=$(realpath "$4")
cd "$(dirname "$0")/../.."
pkg=dexgym.tasks.direct.bimanual_hoi_s0.supermimic.basic_dynamics
run() { bash scripts/supermimic/host.sh -m "$pkg.$1" "${@:2}"; }

case "$stage" in
    fit)
        shift 4
        [[ $# -gt 0 ]]
        regular=( "$prior/d0_train" "$prior/d1_extra" "$@" )
        common=(--initial "$prior/long_main/best.pt" --manifest "$manifest"
                --train "${regular[@]}" --development "$prior/development"
                --pair-train "$root/paired_pilot2" "$root/paired_train"
                --pair-development "$root/paired_development")
        bash scripts/supermimic/host.sh --witness > "$root/gpu_kernel_witness.log" 2>&1
        run targeted_training "${common[@]}" --arm D --parity-only --output "$root/parity" > "$root/parity.log" 2>&1
        for arm in A B C D; do
            run targeted_training "${common[@]}" --arm "$arm" --output "$root/E4-$arm" > "$root/E4-$arm.log" 2>&1
        done
        ;;
    evaluate)
        python3 - "$root" <<'PY'
import hashlib
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
arms = {}
for a in "ABCD":
    directory = root / f"E4-{a}"
    summary = json.loads((directory / "summary.json").read_text())
    if summary["additional_updates"] != 5000:
        raise ValueError(f"Unexpected optimizer budget: {a}")
    path = Path(summary["best_checkpoint"])
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != summary["best_sha256"]:
            raise ValueError(f"Checkpoint hash mismatch: {a}")
    arms[a] = {k: summary[k] for k in ("best_checkpoint", "best_sha256", "best_development_score",
                                      "ordinary_admissible", "additional_updates", "cumulative_counts")}
    arms[a]["selected_additional_updates"] = int(path.stem.split("_")[1])
for key in ("ordinary_valid_steps", "pair_valid_steps", "pair_smooth_responses", "pair_switch_responses"):
    if len({row["cumulative_counts"][key] for row in arms.values()}) != 1:
        raise ValueError(f"Unmatched factorial exposure: {key}")
selection = min(arms, key=lambda x: (not arms[x]["ordinary_admissible"],
                                   arms[x]["best_development_score"], arms[x]["selected_additional_updates"], x))
with (root / "model_selection.json").open("x", encoding="utf-8") as output:
    json.dump({"source": "development only", "arms": arms, "selected": selection}, output, indent=2)
    output.write("\n")
print(selection)
PY
        arms=(--candidate "d0_14k=$prior/long_main/best.pt" --candidate "d0_40k=$prior/long_main/wm_40000.pt")
        for arm in A B C D; do
            arms+=(--candidate "e4${arm,,}=$root/E4-$arm/wm_05000.pt")
        done
        read -r arm update < <(python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); print(d["selected"],d["arms"][d["selected"]]["selected_additional_updates"])' "$root/model_selection.json")
        primary="e4${arm,,}"
        if [[ $update != 5000 ]]; then
            printf -v checkpoint 'wm_%05d.pt' "$update"
            arms+=(--candidate "locked=$root/E4-$arm/$checkpoint")
            primary=locked
        fi
        candidates=(--manifest "$manifest" --split qualification --primary "$primary" --no-default-historical "${arms[@]}")
        run qualification freeze "${candidates[@]}" --registration "$root/independent_lock.json" \
            --replay "$root/qualification" --cold-replay "$root/qualification_cold" --contact-data "$root/paired_qualification" \
            --seed 58201 --count 2048 --usefulness-cases 96 > "$root/independent_freeze.log" 2>&1
        run qualification evaluate --registration "$root/independent_lock.json" --output "$root/independent" \
            --all-gradients --usefulness --native-worlds 24 --batch-size 160 > "$root/independent_evaluate.log" 2>&1
        run qualification freeze "${candidates[@]}" --registration "$root/historical_regression_lock.json" \
            --replay "$prior/qualification" --cold-replay "$prior/qualification_cold" --contact-data "$prior/contact_qualification" \
            --seed 7301 --count 2048 > "$root/historical_freeze.log" 2>&1
        run qualification evaluate --registration "$root/historical_regression_lock.json" --output "$root/historical_regression" \
            --all-gradients --batch-size 160 > "$root/historical_regression.log" 2>&1
        run targeted_same_stage --model-lock "$root/independent_lock.json" --original-split "$manifest" \
            --same-split "$root/same_stage_split.json" --replay "$root/qualification_same_stage" \
            --output "$root/independent_same_stage" > "$root/independent_same_stage.log" 2>&1
        ;;
    *)
        echo "Usage: $0 {fit|evaluate} RUN_ROOT V1E3_ROOT SPLIT_MANIFEST [TARGETED_REPLAY ...]" >&2
        exit 2
        ;;
esac
