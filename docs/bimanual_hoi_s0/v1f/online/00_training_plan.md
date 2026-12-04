# Cube1 V1-F 从零在线 SuperMimic

主实验 `cube1_v1f_from_scratch_online` 使用种子 49、4096 个 MuJoCo Warp 环境、正常重力和 Cube1 参考 `1085186d/000165_000543`。50 Hz 控制，每拍执行 10 个 2 ms 求解子步。参考共有 641 个状态，首帧回合最多可执行 640 拍。

| 配置 | 设定 |
| --- | --- |
| WM | D0、370 输入、2048×3 SiLU + LayerNorm、92 增量、解析双腕 |
| 在线 Replay | 1000 拍 × 4096 环境，FP32 原值保存在主机内存，固定大小 GPU 传输批 |
| WM 更新 | 窗口 8、批大小 1024、每轮 5 次、学习率 0.0002 |
| Actor | 757D → 52D，批大小 1024、H16、学习率 0.0001 |
| Critic | 学习率 0.0002、每轮 5 epochs × 4 minibatches |
| 回合 | 完整剩余参考、25/50/25 首帧 / 均匀 RSI / 自适应 RSI |
| 实际采样 | 每轮 2 个控制拍，64 拍初始化单独记账 |
| 检查点 | 第 500 轮和第 5000 至 50000 轮，每 1500 轮一次正式评价 |
| 评估 | 确定性 Native MuJoCo、独立 Warp 批量、固定扰动、1 秒与 3 秒窗口 |

Actor、Critic、D0、优化器以及 Normalizer 从本轮种子和新物理预填充建立。PPO6000 作为冻结的历史物理比较；V1-E 的离线 WM 资格结论见各版本历史报告。Actor 在第 501 轮开始学习。Critic 的 bootstrap 权重在实际 Actor 更新累计达到 100 次时线性增至 0.65。

Task-R0 使用第 6000 轮任务契约。每次正式检查点登记训练版本和实际物理结果。保留当前任务也是有效的检查点决策；任务版本只应按预登记、可复验的单变量实验变更。

## 执行

在 Ubuntu 训练 worktree 运行。

```bash
bash scripts/supermimic/host.sh -m dexgym.tasks.direct.bimanual_hoi_s0.supermimic.online_training \
  --output /home/ubuntu/dexgym/artifacts/bimanual_hoi_s0/v1f_seed49/formal \
  --backend cuda_graph --seed 49
```

恢复时在相同命令后追加 `--resume latest`，并保持相同的配置与物理身份。独立测试用 `--smoke` 和单独的输出目录，生成的小批量检查点仅用于实现验证。训练日志以 `training_metrics.jsonl` 为准，预填充单独存入 `prefill.json`。训练和独立评价各自记账。
