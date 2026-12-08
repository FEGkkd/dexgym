# Remote Controller S0 Round 3

Run root on Ubuntu: `/home/ubuntu/dexgym/artifacts/bimanual_hoi_s0/v1g_round3_seed49/`.

## Step 0  Fixed-distribution evaluation

**PASS.** The full E2b 6000 evaluation took 284.03 s on the Ubuntu host. The paired runs use the same 165-piece scene, 1g, starts, object perturbations and termination. Each return is divided by the full 200 controls, with a zero-valued tail after termination.

| Backend | Policy | Nominal controls, median | Nominal population SD | Nominal + 12 median | Fixed return/control | Mean absolute H8 gap/control |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Native | Zero | 139 | 0 | 149 | 0.345193 | 0.114543 |
| Native | E2b 6000 | 181 | 0 | 127 | 0.170440 | 0.107170 |
| Warp | Zero | 139 | 0 | 139 | 0.338448 | 0.115620 |
| Warp | E2b 6000 | 168 | 39.961982 | 139 | 0.168659 | 0.099731 |

Native nominal traces are byte-identical across the reproducibility repeat for each policy. They contribute one outcome each to the survival statistic. Warp E2b nominal executions reached 168, 193, 111, 199 and 105 controls. The mean signed E2b H8 reward gap was +0.101990 Native and +0.091487 Warp. E2b's apparent nominal survival gain did not persist in the fixed-distribution return or the perturbed survival result.

- [Acceptance and hashes](evidence/eval_v2_summary.json)
- [Paired zero-residual floor](evidence/zero_residual_floor_v2.json)
- [All evaluation metrics](evidence/e2b_06000_eval_v2.json)

The command was run from the Ubuntu worktree with the V1-G 6000 actor-only and dynamics checkpoints.

```bash
run=/home/ubuntu/dexgym/artifacts/bimanual_hoi_s0/v1g_round3_seed49
e2b=/home/ubuntu/dexgym/artifacts/bimanual_hoi_s0/v1g_next_steps_seed49/E2B/checkpoint_06000
bash scripts/supermimic/host.sh -m dexgym.tasks.direct.bimanual_hoi_s0.supermimic.eval_v2 \
  --actor "$e2b.actor.pt" --checkpoint "$e2b.pt" \
  --reference "$run/inputs/reference.npz" --qualification "$run/inputs/rsi_qualification.json" \
  --output "$run/eval"
```
