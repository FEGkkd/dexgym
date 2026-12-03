# V1-D Baseline-3000

主种子 49，4,096 个并行世界，每次 PPO rollout 64 步，目标为 3,000 次更新和 786,432,000 个控制 transition。冻结任务使用 757D 观测、52D 动作、512/512/256 网络和 65/35 跟踪奖励。物理使用完整 165 块凸分解、2 ms 子步和 20 ms 控制间隔。固定任务源码、Reference、训练编排和 PPO 采样入口的 SHA-256 见运行目录中的 `manifest.json`。

## 预检和运行

本轮先测 4,096 世界的 192 个采样控制周期，再用正式 PPO 网络、rollout 和求解容量做五次更新，实测 0、0.25、0.50、0.75 和 1.00g 及一次课程长度切换。预检结果和资源峰值记录在 `preflight.json`。第 0 轮使用零残差和原 200 轮 checkpoint 进行物理对照。

Ubuntu 恢复运行目录为 `/home/ubuntu/dexgym/worktrees/bimanual-hoi-v1d/artifacts/bimanual_hoi_s0/v1d/baseline_3000_seed49_4096_g0_1200_nj1536/`。本机训练面板通过 SSH 回环转发访问 `http://127.0.0.1:17649/`，每 5 秒同步训练、显存、重力、评估和 checkpoint 状态。

原运行 `baseline_3000_seed49_4096_g0_1200/` 用 768 行约束容量，第 330 轮观测到 801 行并触发停机保护。恢复运行将每世界约束容量提高到 1,536，沿用第 100 轮的模型、优化器、观测归一化和随机数状态，从第 101 轮继续。仿真世界在恢复时从已验证的参考初态重置。原运行的全部日志单独保留。`recovery_000100.json` 记录恢复来源和容量配置。

## 课程与评估

- 固定评估轮次为 0、100、300、500、600、900、1,000、1,200、1,500、2,000、2,500、3,000。每次从第 0 帧独立回放同一完整目标，并按当前课程和运行计划评估固定的 1、3 或 8 秒窗口。
- 训练重力为第 1–300 轮 0g、第 301–600 轮 0.25g、第 601–900 轮 0.50g、第 901–1,200 轮 0.75g、第 1,201–3,000 轮 1.00g。重力切换在 rollout 和 PPO 更新都完成后同步重置。全部正式物理评估使用 1.00g。观测中的重力 Z 使用固定的物理标准化尺度，均值 −4.905 m/s²、标准差 4.905 m/s²。其余观测统计仍来自实际 rollout。
- 课程保留 50、150、400、1,232 个控制步。晋级需要至少 80% 的固定窗口完整执行，匹配位置或姿态 RMSE 改善，另一项回退不超过 1 mm 或 1°，求解无数值异常，执行命令和穿透处于既有约束内。每次评估记录同时满足绝对跟踪门槛的窗口数。
- 正式 checkpoint 每 500 轮保留。非 500 倍数轮的 checkpoint 用于当次评估，若入选最佳策略则另行保留。最佳模型优先比较完整验收，随后比较第 0 帧起位置和姿态同时在 30 mm 和 30° 内的最长连续前缀及有效物理覆盖。
- `training/training_metrics.jsonl` 和 `training/tensorboard/` 保存每轮指标，`training_gpu.csv` 保存设备采样，`evaluation/` 保存真实物理轨迹、报告和渲染，`best.pt` 与 `best.json` 保存当前最优模型和选取依据。

## 运行入口

恢复入口使用原运行的 `best.pt`。先准备截至该 checkpoint 的 `training_metrics.jsonl`、评估索引和对应评估目录。实际恢复命令与准备过程见恢复运行目录中的 `launch_nj1536.sh`。

```bash
V1D=/home/ubuntu/dexgym/worktrees/bimanual-hoi-v1d/artifacts/bimanual_hoi_s0/v1d
RUN="$V1D/baseline_3000_seed49_4096_g0_1200_nj1536"
CHECKPOINT="$V1D/baseline_3000_seed49_4096_g0_1200/best.pt"
TASK=dexgym.tasks.direct.bimanual_hoi_s0
bash scripts/supermimic/host.sh -m "$TASK.validation.validate_training" \
  --qualification "$V1D/d2_final/rsi_qualification.json" --output "$RUN/preflight_physics" \
  --counts 4096 --sections scaling --benchmark-cycles 192 --warmup 8 --contacts 256 \
  --constraints 1536 --seed 49 --horizon 50
bash scripts/supermimic/host.sh -m "$TASK.baseline_3000" --root "$RUN" --worlds 4096 \
  --qualification "$V1D/d2_final/rsi_qualification.json" --historical "$V1D/d6_pose_seed49_p2_a/latest.pt" \
  --preflight-only
bash scripts/supermimic/host.sh -m "$TASK.baseline_3000" --root "$RUN" --worlds 4096 \
  --qualification "$V1D/d2_final/rsi_qualification.json" --historical "$V1D/d6_pose_seed49_p2_a/latest.pt" \
  --resume "$CHECKPOINT"
python3 scripts/bimanual_hoi_s0/baseline_panel.py --run "$RUN" --port 17649
```

首条命令执行指定的缩放项。其报告中的 4,096 世界行给出专项结果，总状态仍对应 D4 的完整门槛。正式入口还要求完整 PPO 与四次重力切换的预检通过。
