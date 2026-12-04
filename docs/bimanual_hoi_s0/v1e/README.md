# Bimanual HOI S0 V1-E

V1-E 使用独立的 Cube1 物理学习工作树与 V1-D 的 R0 单轨迹任务，复用 DexGym SuperMimic 的 Replay、World Model、Actor BPTT 和 Critic TD(λ) 接口。

- [阶段协议](00_plan.md)
- [状态、命令和任务契约](01_state_and_task_contract.md)
- [PPO6000 物理基线](../v1d/11_cube1_formal_run_06000.md)

```bash
bash scripts/supermimic/host.sh -m dexgym.tasks.direct.bimanual_hoi_s0.supermimic.preflight \
  --library data/hoi/processed/cube1_1085186d_000165_000543 \
  --teacher models/bimanual_hoi_s0/cube1_v1d_seed49_update_006000.pt \
  --output artifacts/bimanual_hoi_s0/v1e_preflight

bash scripts/supermimic/host.sh -m dexgym.tasks.direct.bimanual_hoi_s0.supermimic.train \
  --output artifacts/bimanual_hoi_s0/v1e_seed49 \
  --num-envs 512 --physical-budget 500000 --wm-iterations 300 \
  --codec hybrid --online-budget 500000
```

初始训练 Replay 由真实 Warp 重建。模型和 Replay 复用时使用 `--resume` 和 `--replay`，训练与预算参数记录在运行目录的清单。检查点身份需与场景、参考及执行命令契约一致。
