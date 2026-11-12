# Marvin M6 arms + Wuji Hand2.2 hands

The default asset uses the calibrated 54-DoF MJCF and contact-enabled Newton USD in
`hand2_2/generated/`. `response_alignment.json` records the named position-servo gains
from the real command replay. Metadata records the packaged model hash, joint order,
keyframes, and drive limits. The real-data evaluation is in
[response alignment](../../../../docs/robots/marvin54_response_alignment.md).

The hands use the official left and right Hand2.2 assets and their respective geometry.
The arm-and-mount source provides the original arm geometry, joint properties and
TCP-to-mount transforms. The builder preserves the fixed-base inertias and applies
the response calibration before exporting the Newton USD.

Rebuild inside the Isaac Lab runtime:

```bash
bash scripts/supermimic/host.sh -m dexgym.assets.marvin_wuji.build_hand2_2 \
  --importer-root /path/to/standalone/isaacsim
```

For contact diagnostics, generate an explicit temporary overlay with
`scripts/assets/disable_marvin_hand_contacts.py`.
