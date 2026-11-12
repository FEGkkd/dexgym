# Marvin M6 and Wuji Hand2 response alignment

Calibrated on the Ubuntu host on 2026-11-12. The Teleop driver loads its canonical `dual_arm_marvin.xml` and `sim.yaml`. DexGym S0 loads `source/dexgym/assets/marvin_wuji/hand2_2/generated/dual_arm_marvin.xml` and the corresponding contact-enabled USD. `train` selects that MJCF by default.

The Teleop arm response keeps the existing bias compensation and arm command conditioning. Its 40 finger servos use the fitted gains. DexGym uses the fitted 54 position servos and body gravity compensation in both MJCF and Newton USD. The rigid-body geometry, joint ranges, collision geometry, inertia and torque limits stay as authored for each asset. The calibrated DexGym servo state consists of joint positions and velocities.

## Held-out response

| Real command replay | Arms RMSE (°) | Hands RMSE (°) | Hands absolute error P95 (°) |
| --- | ---: | ---: | ---: |
| Teleop MuJoCo, 2 ms command grid | 0.144 → 0.144 | 3.636 → 3.496 | 1.948 → 1.606 |
| Isaac Lab + Newton, 2 ms command grid | 0.805 → 0.163 | 3.476 → 3.427 | 1.883 → 1.590 |
| Isaac Lab + Newton, 50 Hz control | 0.780 → 0.198 | 3.509 → 3.440 | 1.966 → 1.660 |

The cross-simulator RMSE on the same 2 ms command grid decreased from 0.782° to 0.091° for arms and from 1.145° to 0.546° for hands. The 50 Hz Newton evaluation held each sampled command for ten physics steps.

Identification used three dated `bag_no_camera` recordings. Four other complete recordings supplied 137 arm windows, 14 left-hand windows and 15 right-hand windows. Each window was three seconds. Scoring started after 350 ms and used original command timing without a response-dependent shift. Arm targets and feedback came from the SDK submission trace. Hand targets came from `/left_hand/applied_command` and `/right_hand/applied_command`. Feedback used valid hand samples and the receipt timestamp. Exact matched arm poses bridged the trace and ROS clocks with less than 0.12 ms P95 residual. Finger commands were position-only in the simulators.

In `bag_no_camera_20261103_161044`, the measured left pinky PIP differs from its submitted target by up to 143°. The 36–39 s window accounts for about 77% of the aligned Newton hand squared error. It is included in all aggregate figures. The recordings do not establish the cause of this mismatch.

## Reproduction on the training host

Scripts, bag indexes, window selections, curves and per-bag metrics are in `/home/ubuntu/dexgym_data/marvin54_response_alignment_20261112/`. `reports/holdout_summary.json` records all held-out metrics and `reports/heldout_response.png` shows representative traces. `retired_variants/` contains archived working copies and a manifest. Tracked asset deletions can be recovered from the previous Git revision.

`motion_library/{train,val,test}.json` in the same experiment directory binds the existing 1,445 training, 210 validation and 177 test clips to the calibrated MJCF. `scripts/data/rebind_marvin54_s0_library.py` checks the compiled geometry, joint limits and source clip hash before writing a new library. The S0 loader verified all three manifests.

The packaged MJCF and USD form one runtime asset. The arm-and-mount MJCF and the official hand components are build inputs. Generate any temporary collision diagnostics with `scripts/assets/disable_marvin_hand_contacts.py --output /tmp/marvin_no_hand_contacts.usda` and pass that explicit USD to the diagnostic tools.
