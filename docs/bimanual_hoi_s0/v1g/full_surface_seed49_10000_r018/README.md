# V1-G Remote Controller wrist regularization continuation

This December 7, 2026 experiment continued seed 49 from the [6,000-update full-surface run](../full_surface_seed49_06000/README.md) to 10,000 updates. The wrist residual regularization weight changed from **0.012 to 0.018** at update 6,001. The run restored the Actor, Critic, World Model, optimizer states, normalizers, solver state, RNGs, and physical Replay. Prior Replay rewards are historical diagnostics. The Critic uses fresh physical rewards and imagination under the active reward. The watchdog started a new return comparison window at the reward boundary.

The same single 745D/52D Actor, 4,096 Warp worlds, 1g gravity, full-surface reference, 165-part collision asset, exploration noise, termination, and controller settings were used. The learner performed 20,000 World Model updates, 4,000 Actor updates, and 80,000 Critic steps on 32,768,000 additional valid physical control intervals. Mean iteration time was 0.623 s and continuation wall time was 2,526 s. The training ledger reported zero numerical failures, solver overflows, or incomplete solver intervals.

## Physical evaluation at 1g

For each checkpoint, each backend attempted five frame-zero rollouts with its deterministic Actor and the same initial state. Each trial targeted 1,232 control intervals (24.64 s). Evaluation used free-object physics and one initialization per attempt.

| Backend | Update | Controls per trial | Duration per trial | Complete | Drops | Observed peak hand-object penetration |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Native MuJoCo | 6,000 | 18/1,232 | 0.36 s | 0/5 | 5/5 | 3.56 mm |
| Native MuJoCo | 10,000 | 16/1,232 | 0.32 s | 0/5 | 5/5 | 1.78 mm |
| MuJoCo Warp | 6,000 | 15/1,232 | 0.30 s | 0/5 | 5/5 | 2.60 mm |
| MuJoCo Warp | 10,000 | 14/1,232 | 0.28 s | 0/5 | 5/5 | 1.75 mm |

The 10,000-update Actor reached 16 Native controls and 14 Warp controls. The measured hand-object peak was lower over each observed prefix, and the object dropped sooner in both backends. Both backends scored 0/5 on the full-trajectory precision gate.

## Evidence

- [Training and comparison summary](evidence/continuation_summary.json)
- [Run manifest](evidence/manifest.json), [reward revision receipt](evidence/wrist_reward_revision.json), and [training milestones](evidence/training_milestones.json)
- [Ten physical trial receipts](evidence/nominal_evaluation.json), [trial metrics](evidence/trials.csv), and [request, issued command, and wrist cost diagnostics](evidence/wrist_reward_diagnostics.json)
- [Wrist and tracking plot](evidence/wrist_residual_and_tracking.png)
- [Publication validation](evidence/publication_validation.json) with 28 regression tests, six-control physical smoke replays for both weights in both backends, and a restore-only check of the 6,000-update learner and Replay
- [Checkpoint and Replay identities](evidence/latest_checkpoint.json) and [evidence checksums](evidence/SHA256SUMS)

The executed training source was [da4a7eac](https://github.com/FEGkkd/dexgym/commit/da4a7eac344b5ce6c9a0083a6132db3471b6614f). The manifest and summary record the execution environment, input hashes, and artifact directories on the Ubuntu training host.

## Reproduce the continuation on the training host

Use the original 6,000-update run directory as BASELINE and a fresh run directory on the same filesystem as RUN. This preserves independent manifests and logs while sharing the archived inputs and checkpoint files. The current entry point selects the audited reward revision through the wrist-r018 flag. The original 0.012 default remains available for its baseline checkpoints.

~~~bash
src="$BASELINE/learner"
dst="$RUN/learner"
mkdir -p "$dst/evaluations" "$RUN/input"
ln "$BASELINE/input/reference.npz" "$BASELINE/input/rsi_qualification.json" "$RUN/input/"
ln "$src/checkpoint_06000.pt" "$src/checkpoint_06000.replay.pt.zst" "$src/checkpoint_06000.actor.pt" "$dst/"
cp "$src/manifest.json" "$src/latest_checkpoint.json" "$src/training_metrics.jsonl" "$dst/"
cp "$src/manifest.json" "$dst/reward_revision_source_manifest.json"
cp -a "$src/evaluations/06000" "$dst/evaluations/"
printf '%s\n' "$BASELINE" > "$RUN/parent_run.txt"

bash scripts/supermimic/host.sh \
  -m dexgym.tasks.direct.bimanual_hoi_s0.supermimic.v1g_train \
  --wrist-r018 --resume latest --seed 49 --iterations 10000 --evaluation-interval 6000 \
  --reference "$RUN/input/reference.npz" --qualification "$RUN/input/rsi_qualification.json" \
  --output "$dst"

tools=docs/bimanual_hoi_s0/v1g/full_surface_seed49_10000_r018/tools
bash scripts/supermimic/host.sh "$tools/evaluate_10000.py" "$RUN"
bash scripts/supermimic/host.sh "$tools/analyze_10000.py" "$RUN"
bash scripts/supermimic/host.sh "$tools/verify_10000.py" "$RUN"
~~~
