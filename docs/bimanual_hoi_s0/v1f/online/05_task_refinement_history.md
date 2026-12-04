# V1-F 任务版本与物理评价

| 适用区间 | 版本 | 依据 |
| --- | --- | --- |
| 1–500 | Task-R0 | 冻结的 Cube1 任务，真实采样与 World Model 更新，Actor 和 Critic 权重固定 |
| 501–5000 | Task-R0 | 固定 H16 的首次正式评价区间 |
| 5000 轮评价后 | 待检查点记录 | 记录当前问题、单项候选改动、预期收益、容许退化与回滚条件 |

正式结论取自对应检查点的 `completed.json` 与 `review.json`。物体位置和姿态以 Native MuJoCo 的 `observed_time_metrics` 记录，完整性单独查看已执行控制拍数与精度资格。训练时探索动作的指标和确定性评价使用各自的日志字段。Warp 训练接触比例按控制拍统计，Native 评价接触比例按已求解的 500 Hz 子步统计。WM 预测图使用独立 Warp 物理轨迹的 H1/H2/H4/H8/H16 P95，每个预测跨度的物理窗口数位于 `world_model_metrics.json`。

优先定位任务完成、落物、求解异常、命令不可行、物体跟踪、过转与手物接触问题。持续改善时保留当前版本。候选 Reward 先在实际回放上核验目标指标及可用梯度。若有足够证据支持更改，使用同一可信检查点、固定物理初态和匹配预算进行对照。对照成本单独记账，评价同时保留冻结 R0 的口径。

## 持续图表

```bash
bash scripts/supermimic/host.sh -m dexgym.tasks.direct.bimanual_hoi_s0.supermimic.online_monitor \
  --run /home/ubuntu/dexgym/artifacts/bimanual_hoi_s0/v1f_seed49/formal --watch 60
```

默认在正式运行目录的 `figures/` 保存八张 PNG 与 `progress.json`，程序只读取训练产物。省略 `--watch` 可生成一次快照。 `--status-only` 可在未安装 Matplotlib 时生成 JSON。镜像到 Windows 后可以用本地 Python 运行同一监控入口。状态依据最近写入的训练记录和已发布的评价文件，日志时间用于判断更新间隔。

`progress.json` 单列初始化采样、主训练尝试数、有效转移、物理子步、优化器更新、求解器事件及已完成的正式评价。轮次耗时统计包含实际记录的轮次，给出均值、P50 与 P95。图表保留缺测间隔；尚无正式评价时显示等待状态。
