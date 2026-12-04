import hashlib
import json
from pathlib import Path
import sys

import torch

root = Path(sys.argv[1])
paths = [root/"long_main"/name for name in ("wm_20000.pt", "wm_40000.pt", "best.pt")]
output = {}
for file in paths:
    checkpoint = torch.load(file, map_location="cpu", weights_only=True, mmap=True)
    with file.open("rb") as stream:
        sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
    sidecar = json.loads(file.with_suffix(".json").read_text())
    actual = sorted({int(entry["step"]) for entry in checkpoint["optimizer"]["state"].values()})
    assert actual == [sidecar["update"]] == [checkpoint["update"]]
    assert sha256 == sidecar["checkpoint_sha256"]
    assert all(k in checkpoint for k in ("numpy_rng","python_rng","torch_rng","cuda_rng","sampler_rng"))
    assert all(checkpoint[k] == 0 for k in ("actor_updates", "critic_updates", "policy_updates"))
    assert int(checkpoint["model"]["normalization_count"]) > 0
    output[file.name] = {"model_sha256": sha256, "checkpoint_update": checkpoint["update"],
                         "adam_parameter_steps": actual, "adam_parameter_blocks": len(checkpoint["optimizer"]["state"]),
                         "normalizer_fit_count": int(checkpoint["model"]["normalization_count"]),
                         "actor_updates": checkpoint["actor_updates"], "critic_updates": checkpoint["critic_updates"],
                         "policy_updates": checkpoint["policy_updates"]}
(root/"optimizer_state_verification.json").write_text(json.dumps(output, indent=2) + "\n")
print(json.dumps(output), flush=True)
