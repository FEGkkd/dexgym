# Bimanual HOI S0 V1-E.1

本轮从 V1-E 交付的混合 World Model 起步，复用同一份 499,712 条普通 Warp Replay、权重、优化器和归一化统计。正式策略沿用 R0、757D 观测、52D 残差动作和 64D 已下发指令。主线想象长度为 4 个控制区间，共 80 ms。

- [快照恢复与重复性](01_snapshot_validation.md)
- [接触采样、分区和样本成本](02_contact_sampling.md)
- [四步动力学和策略验收](03_repair_and_acceptance.md)
- [V1-F.0 离线任务设计](../v1f/README.md)

新物理分区冻结了训练、开发与独立资格的参考区间和原始 episode，并将此前使用过的十二个资格起点留作历史回归。继承的 V1-E 模型和历史数据仍来自同一条 Cube1 轨迹。此实验的独立性限于新增采集及本轮适配，不能代表未见过的新动作序列。

## 执行顺序

```bash
MODULE=dexgym.tasks.direct.bimanual_hoi_s0.supermimic
bash scripts/supermimic/host.sh -m "$MODULE.physical_snapshot" --device cpu --output "$RUN/native.json"
bash scripts/supermimic/host.sh -m "$MODULE.physical_snapshot" --device cuda:0 \
  --frame 118 --prefix-steps 6 --restore-warp-workspace --output "$RUN/warp_118.json"

bash scripts/supermimic/host.sh -m "$MODULE.contact_repair" collect --checkpoint "$V1E_WM" \
  --output "$RUN/train" --contact-manifest "$RUN/split.json" --split train --num-envs 64 \
  --historical-qualification "$V1E_GATE" --snapshot-receipt "$RUN/warp_118.json" --contact-wrenches
bash scripts/supermimic/host.sh -m "$MODULE.contact_repair" collect --checkpoint "$V1E_WM" \
  --output "$RUN/development" --contact-manifest "$RUN/split.json" --split development --num-envs 48 \
  --physical-budget 32000 --historical-qualification "$V1E_GATE" \
  --snapshot-receipt "$RUN/warp_118.json" --contact-wrenches
bash scripts/supermimic/host.sh -m "$MODULE.contact_repair" fit --checkpoint "$V1E_WM" \
  --replay "$INITIAL_REPLAY" --output "$RUN/repair" --contact-manifest "$RUN/split.json" \
  --train-data "$RUN/train" --development-data "$RUN/development" --updates 240
```

第二候选在开发集观察到第一轮失败后启用。用第一轮开发集选中的检查点重跑 `fit --contact-geometry`。独立测试用相同清单的 `collect --split qualification --physical-budget 60000 --num-envs 48`，再用 `qualify --selection "$RUN/selected/selection.json" --qualification-data "$RUN/qualification" --replay "$INITIAL_REPLAY"` 一次性测试选定检查点。独立原始数据和选模配置分开。

历史 Replay 使用 V1-E 初始物理采集重建，复用训练主机保留文件；源检查点见 [V1-E 权重](../../../models/bimanual_hoi_s0/cube1_v1e_seed49_world_model.pt)。完整原始包、阶段耗时和未通过的结果见本目录的证据。
