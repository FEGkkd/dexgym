# S0-5 pretraining candidate evidence

Run directory on the authorized Ubuntu simulation host:

```text
/home/ubuntu/dexgym_data/s0-5/campaign/S05-V1-20261127-490770e/runs/PRETRAINING-READINESS-01/
```

The original raw MANUS/Tracker archives remain in their signed HMB and MCAP locations. The RGB video shows geometry derived from those recordings and from measured MuJoCo states. Full signed root and per-substep logs remain under `fixed-r03/`, `root05-diagnostic-yaw-r03/`, `yaw-depth32/` and `dynamic-r03/` on the host. Their hashes, source identities, failure states and aggregates are in the corresponding JSON receipts. No missing measurements are backfilled.

| Evidence | Reproduce or inspect |
|---|---|
| Original HMB and 32-root gesture audit | [Read-only source audit command](hmb-audit-r02.log) and [gesture scan command](hmb-gestures.log) |
| Signed 54-axis and Teleop model bridge audit | [Command](model-audit-r03.log) and [compressed receipt](model-audit-r03.json.gz) |
| Fixed rotation and diagnostic yaw, depth 24 | [Fixed rotation command and result](native-fixed-r03.log), [yaw command and result](native-root05-diagnostic-yaw-r03.log), [independent counters](review-native-yaw-r03.json) |
| Same start with depth 32 reserved for retaining the issued hold | [Command and result](native-depth32.log), [terminal proof](terminal-depth32-proof.json), [independent counters](review-native-depth32.json) |
| Independent temporal functional geometry | [Command](dynamic-r03.log), [implementation receipt](dynamic-r03/summary.json) and [independent counters](review-dynamic.json) |
| CPU interface and regression | [CPU run command](rl-r03.log), [array archive](rl-r03/synthetic_physical_wm_trace.npz), [regression result](regressions-r04.log) |
| Four synchronized columns | [Final video](video-depth32-proxy/root05-native-full-body.mp4), [video receipt](video-depth32-proxy/receipt.json) and [render command](video-depth32-proxy.log). The version labeled `video-yaw` belongs to `yaw-r02`. |

The independent ledgers can be verified by passing the relevant run directory to [review-native.py](review-native.py) or [review-dynamic.py](review-dynamic.py). Use the run-specific artifact identity check in each script. Running against preliminary receipts may require the version of the review script identified by that run. [Gate snapshot](readiness_gate.json) · [Artifact and code hashes](evidence.sha256)
