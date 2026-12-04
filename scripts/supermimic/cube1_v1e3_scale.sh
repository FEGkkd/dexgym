#!/usr/bin/env bash
# Run the two matched 5k -> 10k branches on the original and expanded physical releases.
set -euo pipefail
output=$(realpath "$1")
manifest=$(realpath "$2")
cd "$(dirname "$0")/../.."

module=dexgym.tasks.direct.bimanual_hoi_s0.supermimic.basic_dynamics
selection="$output/scaling_registration.json"
python3 - "$output" "$selection" <<'PY'
import json
from pathlib import Path
import sys

root, result = map(Path, sys.argv[1:])
candidates = {}
for variant in ("baseline", "d0", "d1"):
    checkpoint = root / ("matched_" + variant) / "wm_05000.json"
    receipt = json.loads(checkpoint.read_text())
    candidates[variant] = {"score": receipt["summary"]["score"],
                           "checkpoint": str(checkpoint.with_suffix(".pt")),
                           "sha256": receipt["checkpoint_sha256"]}
rows = {}
for name in ("fixed4", "object"):
    receipt = json.loads((root / f"ablation_d0_{name}" / "wm_01000.json").read_text())
    rows[name] = receipt["summary"]["score"]
short_every = 4 if rows["fixed4"] <= .97 * rows["object"] else 0
selected = min(candidates, key=lambda name: candidates[name]["score"])
protocol = {"selection": "lowest pre-registered development score at exactly 5000 updates",
            "selected_variant": selected, "candidates": candidates, "fixed_window_scores_at_1000": rows,
            "short_every": short_every, "short_window": 4, "main_window": 8,
            "cold_exploration_episode_probabilities": [0.15, 0.13, 0.34, 0.08, 0.16, 0.14],
            "data_selection": "same split, new episode namespace, corrected for early exploration termination",
            "comparison_end": 10000, "normalization": "same frozen one-million-transition training normalizer",
            "actor_updates": 0, "critic_updates": 0, "policy_updates": 0}
with result.open("x", encoding="utf-8") as stream:
    json.dump(protocol, stream, indent=2)
    stream.write("\n")
PY

read -r variant short_every < <(python3 - "$selection" <<'PY'
import json, sys
receipt = json.load(open(sys.argv[1]))
print(receipt["selected_variant"], receipt["short_every"])
PY
)

bash scripts/supermimic/host.sh -m "$module.collection" --split-manifest "$manifest" --split train \
    --run-id 1 --num-envs 2048 --controls 1024 --shard-steps 64 --fractions 0.15,0.13,0.34,0.08,0.16,0.14 \
    --output "$output/d1_extra" > "$output/d1_extra.log" 2>&1

fit () {
    local name=$1
    shift
    /usr/bin/time -v bash scripts/supermimic/host.sh -m "$module.train" \
        --development "$output/development" --output "$output/$name" --variant "$variant" \
        --batch 1024 --lr 0.0002 --updates 10000 --eval-interval 500 --eval-windows 1024 \
        --short-every "$short_every" --plateau-patience 4 \
        --resume "$output/matched_$variant/wm_05000.pt" "$@" > "$output/$name.log" 2>&1
}
fit scale_1m_10k --train "$output/d0_train"
fit scale_3m_10k --train "$output/d0_train" "$output/d1_extra" --continue-with-more-data
