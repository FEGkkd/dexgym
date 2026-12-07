# V1-G training performance audit

The measured baseline is the 4096-world 10,000-update run, with a single
745D/52D policy, 165 controller colliders and ten 500 Hz solves per control
interval. The reward, termination, asset, reference and checkpoint are
unchanged. Across iterations 5211 through 5310 the original ledger averaged
0.677 s per iteration, with 0.303 s in collection, 0.213 s in world-model
training, 0.138 s in actor training and 0.022 s in critic training. Iteration
9947 took 0.711 s. The isolated probes shared an RTX 5090 with another job,
so none measures the new 4096-world iteration time.

## Replay

The real schema requires 2,150 bytes per transition. The 1000 x 4096
ring is 8.20 GiB before staging, sampler scratch and checkpoint copies.
Actual restored CPU Replay takes median 24.35 ms for five window gathers
and 0.71 ms for one Actor gather, before PCIe transfer. With 128 stored
ticks and identical Replay indices, the pinned CPU mode took 39.15 ms and
the GPU gather mode took 16.40 ms for the same six draws. All sampled
fields and prefix masks agreed exactly. The production Replay stays on
the CPU. A GPU cache should use global sampling and fetch misses from the
CPU, or the full ring should move without losing episode, cursor, timeout,
pre-reset target, or checkpoint RNG semantics.

## Contact reduction and simulation graph

The fused Warp reduction classifies all remote collider IDs. In 80 actual
500 Hz solver steps across 512 worlds, peak normal force and depth agreed
exactly with the tensor implementation on the same buffers. The maximum
regional normal-load difference was 0.000046 N. The load labels, overflow
and numerical-failure flags all agreed. The contact-reduction portion of
a 10-step interval took median 5.35 ms with tensor reduction and 0.62 ms
with the Warp kernel under shared GPU load. This excludes other parts of
the interval and does not verify end-to-end speed or long-rollout parity.

The ten-substep capture prototype recorded raw Warp calls inside external
capture. It advanced the fixed-command test by the expected simulation
time. For 256 worlds it took 59.50 ms per control interval including state
reads, versus 57.39 ms with the existing solver graph. Reset-and-repeat
variation was large even within the existing path. Hence state equivalence
has not been established on a restored identical solver snapshot and the
full-segment graph is not integrated.

## World model and geometry

The same recorded B1024 x H8 replay batch had 7,629 valid positions.
Batched keypoint supervision kept every predicted state and the total
loss unchanged, and changed the full WM gradient by 1.47e-6 relative L2.
Sequential WM timing samples put this path at 71.88 ms versus the baseline
83.59 ms under a shared GPU. The per-step features used as autoregressive
model input still use per-step FK and SDF.

The BF16 option limits autocast to the D0 MLP, retains FP32 geometry and
normalization, and returns FP32 to the delta codec and loss. Its measured
graph time was 49.61 ms. Against the FP32 rollout, object position and
rotation differed by P95 0.379 mm and 0.481 degrees. The WM parameter
gradient cosine was 0.999608 and relative L2 difference was 2.83 percent.
This compares WM gradients on one recorded replay batch. A separate
same-input H16 action-gradient and physical policy test is needed before
turning BF16 on by default.

## Optimizers, logging and verification

The failure head was already disabled in the current Actor and loss
contract. The learner now skips the five unused head updates per round
while retaining the checkpoint slots. The retained WM loss and gradient
match exactly in the fixed-batch probe. This leaves 26 optimizer updates.
Gradient assignment, clipping and Adam remain outside the training graphs.
A capturable Adam path should preserve optimizer state and update counts
before replacing the existing path. Device-side metrics and CUDA event
timing could remove phase-wide synchronization, subject to maintaining
the numerical and solver alerts. Neither change is included.

The normal V1-G entry accepts --fused-contacts, --wm-mlp-bf16 and
--batched-wm-keypoints, with corresponding --no- flags. Fresh runs in this
candidate default to the fused reducer and FP32 unbatched supervision.
Exact resume retains the saved performance identity, with older manifests
using the original reducer. The base run was not resumed or modified.
46 regression tests passed. The real 16-world V1-G smoke ran a save and
resume path, and a separate BF16-plus-batched smoke completed the joint
update. Both ended with 10 WM, 1 Actor and 20 Critic updates and no reported
solver overflow or numerical failures in their logged intervals.

Raw sources and evidence are under the Ubuntu directory
/home/ubuntu/dexgym/artifacts/bimanual_hoi_s0/v1g_uni_perf.NkeEDH.
The sampling and phase profiles are replay_cpu.json, replay_resident_probe.json,
contact512.json, control256_issued.json and *_wm.json. Matched numerical
results are in wm_numerical_parity.json. The upstream comparison is pinned
to Uni-SuperMimic 25065f6e9b877fac683ecb1498e579c79edd119b.

[Archived measurements and smoke-test logs](evidence/performance_seed49/) include the
10,000-update tracking-only run used as the benchmark baseline.
