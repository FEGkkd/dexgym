#!/usr/bin/env bash
# Select a locked checkpoint using development only, then open the independent data once.
set -euo pipefail
output=$(realpath "$1")
manifest=$(realpath "$2")
cd "$(dirname "$0")/../.."
module=dexgym.tasks.direct.bimanual_hoi_s0.supermimic.basic_dynamics.qualification
qual () { bash scripts/supermimic/host.sh -m "$module" "$@"; }
selected_size="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["selected_data"])' "$output/long_registration.json")"
extra=()
if [[ -f $output/scale_5m_10k/wm_10000.pt ]]; then
    extra+=(--candidate "scale5=$output/scale_5m_10k/wm_10000.pt")
fi

qual freeze --registration "$output/long_dev_lock.json" --manifest "$manifest" --replay "$output/development" \
    --split development --primary long_best --contact-data "$output/contact_development_v2" --count 1024 \
    --candidate "at10k=$output/scale_${selected_size}_10k/wm_10000.pt" \
    --candidate "at20k=$output/long_main/wm_20000.pt" --candidate "at40k=$output/long_main/wm_40000.pt" \
    --candidate "long_best=$output/long_main/best.pt" "${extra[@]}" \
    --no-default-historical > "$output/long_dev_eval.log" 2>&1
qual evaluate --registration "$output/long_dev_lock.json" --output "$output/long_dev_eval" \
    --batch-size 256 >> "$output/long_dev_eval.log" 2>&1

python3 - "$output" <<'PY'
import json
from pathlib import Path
import sys

output = Path(sys.argv[1])
report = json.loads((output / "long_dev_eval" / "qualification.json").read_text())
assert report["split"] == "development"
thresholds = {"object_position_mm": 5.0, "object_rotation_deg": 5.0, "keypoint_mm": 4.0}
comparison = {}
for name in ("at10k", "at20k", "at40k", "long_best", "scale5"):
    if name not in report["registration"]["candidates"]:
        continue
    model = report["models"][name]
    value = 0.
    for cohort, weight in (("continuous", .65), ("contact_stress", .35)):
        stats = model["predictions"][cohort]["4"]["predictors"]["all"]
        value += weight * sum(stats[key]["p95"] / limit for key, limit in thresholds.items())
    comparison[name] = {"score": value, "update": model["update"],
                        "checkpoint": report["registration"]["candidates"][name]["checkpoint"]}
winner = min(comparison, key=lambda key: (comparison[key]["score"], comparison[key]["update"]))
with (output / "final_model_selection.json").open("x", encoding="utf-8") as stream:
    json.dump({"stage": "development only", "horizon": 4, "cohort_weights":
                {"continuous": .65, "contact_stress": .35},
               "selected": winner, "candidates": comparison}, stream, indent=2)
    stream.write("\n")
PY
locked="$(python3 -c 'import json,sys; a=json.load(open(sys.argv[1])); print(a["candidates"][a["selected"]]["checkpoint"]["path"])' "$output/final_model_selection.json")"
cold=()
extended=()
if [[ -f $output/qualification_cold/manifest.json ]]; then
    cold+=(--cold-replay "$output/qualification_cold")
fi
if [[ $locked != "$output/long_main/wm_40000.pt" ]]; then
    extended+=(--candidate "long40=$output/long_main/wm_40000.pt")
fi
qual freeze --registration "$output/independent_lock.json" --manifest "$manifest" \
    --replay "$output/qualification" "${cold[@]}" --split qualification --primary locked \
    --candidate "locked=$locked" --candidate "baseline=$output/matched_baseline/wm_05000.pt" \
    --candidate "d0=$output/matched_d0/wm_05000.pt" --candidate "d1=$output/matched_d1/wm_05000.pt" "${extended[@]}" \
    --contact-data "$output/contact_qualification" --count 2048 --usefulness-cases 64 --seed 7301 \
    > "$output/independent_evaluate.log" 2>&1
qual evaluate --registration "$output/independent_lock.json" --output "$output/independent" \
    --all-gradients --native-worlds 24 --usefulness --batch-size 256 >> "$output/independent_evaluate.log" 2>&1
