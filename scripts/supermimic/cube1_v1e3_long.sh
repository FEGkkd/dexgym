#!/usr/bin/env bash
# Continue one real optimizer lineage after the matched 10k data-scaling runs.
set -euo pipefail
output=$(realpath "$1")
cd "$(dirname "$0")/../.."
selection="$output/long_registration.json"
python3 - "$output" "$selection" <<'PY'
import json
from pathlib import Path
import sys

root, destination = map(Path, sys.argv[1:])
scaling = json.loads((root / "scaling_registration.json").read_text())
dev = json.loads((root / "contact_dev_compare" / "qualification.json").read_text())
assert dev["split"] == "development"
thresholds = {"object_position_mm": 5.0, "object_rotation_deg": 5.0, "keypoint_mm": 4.0}

def normalized(row):
    return sum(row[key]["p95"] / limit for key, limit in thresholds.items())

ranks = {}
for size in ("1m", "3m"):
    model = dev["models"]["scale_" + size]
    groups = model["predictions"]
    ordinary = normalized(groups["continuous"]["4"]["predictors"]["all"])
    contact = normalized(groups["contact_stress"]["4"]["predictors"]["all"])
    checkpoint = root / f"scale_{size}_10k" / "wm_10000.pt"
    ranks[size] = {"score": .65 * ordinary + .35 * contact, "continuous": ordinary,
                   "contact": contact, "checkpoint": str(checkpoint), "sha256": model["checkpoint_sha256"]}
winner = min(ranks, key=lambda name: ranks[name]["score"])
with destination.open("x", encoding="utf-8") as stream:
    json.dump({"selected_data": winner, "scores": ranks, "variant": scaling["selected_variant"],
               "short_every": scaling["short_every"], "selection": "65% continuous and 35% restored difficult-contact"
                         " 4-step development P95 normalized by physical thresholds at update 10000",
               "continued_from_optimizer_update": 10000, "planned_final_update": 40000}, stream, indent=2)
    stream.write("\n")
PY

read -r size variant short_every < <(python3 - "$selection" <<'PY'
import json, sys
decision = json.load(open(sys.argv[1]))
print(decision["selected_data"], decision["variant"], decision["short_every"])
PY
)
training=("$output/d0_train")
if [[ $size == 3m ]]; then
    training+=("$output/d1_extra")
fi
/usr/bin/time -v bash scripts/supermimic/host.sh \
    -m dexgym.tasks.direct.bimanual_hoi_s0.supermimic.basic_dynamics.train \
    --train "${training[@]}" --development "$output/development" --output "$output/long_main" \
    --variant "$variant" --batch 1024 --lr 0.0002 --updates 40000 --checkpoints 20000 40000 \
    --eval-interval 500 --eval-windows 1024 --short-every "$short_every" --plateau-patience 4 \
    --resume "$output/scale_${size}_10k/wm_10000.pt" > "$output/long_main.log" 2>&1
