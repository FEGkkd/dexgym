# DCR-011 Native event replay and functional intent for the offline RMB

**PENDING_HUMAN_REVIEW · DIAGNOSTIC_ONLY**

| Input | Verified revision |
|---|---|
| DexGym `s0-5` | `a2d65dee869345795d3f5f31112f3724ac3dd231` |
| Whole-Body Teleop simulation branch | `6d0b0b5b2601618f1b0052d93ef2403eea9b064a` |
| Dependency | [DCR-010](DCR-010_offline_rmb_first.md), also pending |
| Scope | Isolated MuJoCo candidate, named Train roots, synthetic work on V1-B and V1-C0 |

## Evidence and decision

The seven fixed-arm windows reproduced the full native Wuji input, session history and filtered output. On the signed model the repeated native path kept observed measured finger speed below 5 rad/s in those windows. The independent hand scorer also found 187 static feasible pinch poses using its own kinematics. Full-body dynamic continuity, scheduling, signed-time feedback and matching model semantics require their own evidence. [Historical replay](../reports/ROOT5_NATIVE_INTENT_results.md) · [Independent verification](../reports/ROOT5_NATIVE_INTENT_independent_review.md)

Use the complete per-hand recorded MANUS writer-event stream through native C++ Wuji and the original command smoother. The simulation schedules recorded-event releases before a 500 Hz physics clock, native Marvin at 250 Hz and causal observation at 50 Hz. A sample records its actual availability timestamp. The recorder chronology is qualified as `RECORDED_EVENT_REPLAY`. Historical DDS and callbacks remain unobserved. Every root starts with independent session state. A storage boundary has no reset authority. An actual generation change invalidates history and requires the defined recovery.

## Candidate RMB identity and data contract

Candidate output uses a separately versioned run receipt and hashes of the implementation, signed model XML and external assets, servo settings, SDK, START manifest, source bytes and runtime trace. The [frozen RMB contract](../specs/V2_rmb_contract.md) continues to govern production ingestion. Diagnostic artifacts, including explicit failures and preliminary target layers, stay outside that loader.

| Candidate layer | Semantics and dimensions |
|---|---|
| Raw observations | Immutable MANUS nodes and Tracker records, writer identity, available/capture times in ns, topology, partition, generation, source masks. An archived selected pose is separate from the complete per-hand writer sequence. |
| `HUMAN_FUNCTIONAL_INTENT` | Independent unscaled human measurements, wrist proxy translation `[2,3]` in m, orientation `[2,4]` XYZW when expressed as a quaternion, hand-local landmarks `[2,5,4,3]` in m, pairwise fingertip vectors, normalized aperture, direction and finger flexion. Left then right, thumb through little finger. The underlying raw target and validity masks remain available when a derived goal is absent. |
| `ROBOT_MORPHOLOGY_TARGET` | Human-derived functional vectors and local targets in the signed robot palm convention, robot geometry and link lengths, per-field validity and support. A proposed fit carries its own model identity and error. The old M0, M1 and START scores remain individually identifiable. |
| `ROBOT_FEASIBLE_TARGET` | A certified `[54]` joint state and its signed FK where present, corresponding continuous path certificate and exact constraint envelope, predecessor identity, temporal checks and error to the independent goal. Static endpoint proof and full-body temporal proof are separate masks. |
| Native nominal | Wuji raw and smoothed `[2,20]`, signed driver command, Marvin result `[2,7]`, proposed `q_{nominal}[54]`, IK status and source timing. Order is signed left arm, right arm, left hand, right hand, all angular command fields in rad after conversion. |
| Execution | `q_{issued}`, `q_{applied}`, `q_{measured}` and `qd_{measured}` as separately masked `[54]` row values. Optional signed actuator torque in N·m. Distinguish the 500 Hz per-step availability time, native command proof result and 50 Hz reference time. |
| Qualification | Same 20 ms HMB grid, original row identities and masks, START state, ACTIVE/HOLD/FALLBACK/FAILED/UNKNOWN, admitted groups and measured physics substeps, five-frame validity, physical contact, clearance, constraint violation and recovery. Absent feedback stays absent. |

START uses the signed fixed virtual rotation and a single joint translation of both wrist proxies derived from the causal anchor and signed Home. Wrist separation and relative orientation follow the rigid transform. Root 5's additional handoff yaw remains a diagnostic control. Wrist–anatomical-palm extrinsics remain UNKNOWN, with `WRIST_PROXY_ONLY` and `ANATOMICAL_PALM_UNQUALIFIED` provenance. Unqualified anatomy masks stay off. No geometry layer reads Wuji nominal, command admission or measured state to define the independent human target.

Candidate temporal feasibility checks retain the previous valid solution as a fitting seed, measure elapsed source time and use the signed model for FK and proof. A missing path certificate, generation break or speed violation invalidates temporal feasibility. Static witnesses remain available separately when a temporal connection fails. A best observed fit holds its explicit scope and limitations. The model on the simulation path must be identical across RMB FK, goal audit, B0/B54 and evaluation. The Teleop model difference remains a deployment bridge issue. Keep the existing signed collision policy and 0.500 mm clearance in this candidate. Any future legal-contact pattern with zero physical clearance needs independent asset evidence, a separately approved contact policy and penetration regression controls.

## Transition criteria

1. Root 5 uses frozen source bytes, robust fixed START, native library parity, actual full 54 DoF feedback and independent temporal intent review. Record every original row. A locally failed or unproven command can enter only a separately certified hold or bounded recovery. After a read-only proof confirms the same unchanged hold envelope, an isolated Root 5 retry may use depth 32 for the unchanged hold path when base depth 18 stopped at MAX_SUBDIVISION_DEPTH. The query cap remains 8,191 and the offline deadline remains 2 seconds per proof. The earlier result keeps its original identity. If even the hold lacks a continuous proof, preserve the failed step and keep remaining rows with explicit execution masks.
2. Six previously frozen Train roots use identical settings and pass independently before full 32-root execution. Validation data stays out of calibration, fitting, reward tuning and selection.
3. Formal bank release follows DCR approval and an independent recomputation on both original splits. Coverage uses each split's original joint-valid denominator for 85% and original five-frame candidates for 70%. Full active requires all 54 axes target-qualified, certified and actual valid execution over ten substeps. A history window requires five such consecutive rows with the expected source generation and HMB segmentation. Record partial admission, HOLD, missing timing and UNKNOWN as separate causes.
4. Synthetic V1-B and V1-C0 preparation can proceed in parallel. G-B requires actual signed CPU/GPU comparability and qualified RMB loading. G-C0 uses measured MuJoCo transitions and a separately authorized, evaluated model thereafter. The isolated checkpoint ABI check uses a disposable file. This readiness run creates no production checkpoint or optimizer update.

## Alternatives and residual risks

Sparse 50 Hz Wuji updates change session inputs, and a nominal model bridge has known fingertip geometry differences. An isolated original-event adapter makes those effects explicit while preserving the underlying datasets. A detailed simulation proof may still reject long portions of a root. Re-optimizing unproven trajectories, moving the human goal toward issued commands or treating feedback availability as active coverage would change what gets measured. The proposed candidate preserves the frozen denominator, limits, clearances, split and historical receipts.
