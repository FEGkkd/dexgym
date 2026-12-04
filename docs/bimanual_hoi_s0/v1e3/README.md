# V1-E.3 双手手物动力学

本阶段学习 Cube1 的物理转移。PPO6000、有限幅值的连续动作和固定初始化策略只负责采集。Cube1、参考轨迹 `1085186d/000165_000543`、1g、50 Hz 控制、500 Hz 求解、R0、757D 策略观测和 52D 残差契约继承 V1-E.2。Actor 更新、Critic 更新和在线策略训练全部为 0。

**结论 · RESEARCH_NEGATIVE_RESULT · BASIC_WORLD_MODEL_NOT_QUALIFIED**

[实验结果](03_results.md) · [执行和复验](02_execution.md) · [归档证据](evidence/seed49/) · [独立复核](evidence/seed49/independent_review.json) · [31.5 秒实测与预测对照](evidence/seed49/visualization/actual_vs_predicted.mp4) · [可续训模型](../../../models/bimanual_hoi_s0/v1e3/)

## 模型与数据

[固定版本源码分析](01_reference_analysis.md)记录本轮借鉴的 NDM Gym Hand、HDMI 和两套人形操作 World Model。

| 模型 | 输入 | 92D 回归目标 |
| --- | --- | --- |
| Baseline | 旧版世界系状态、几何和控制上下文 | 世界系状态增量 |
| WM-D0 | 当前物体系手物几何、位姿、速度和控制误差 | 物体系状态增量 |
| WM-D1 | 与 WM-D0 相同 | 速度变化及施加该速度后剩余的位姿残差 |

三者共用 2048×3 SiLU/LayerNorm、解析双腕、六组物理单位损失和同一训练集。四元数和旋转矩阵通过 SO(3) 组合积分。训练窗口只使用起点真实状态，随后递归使用模型预测和实际下发指令。归一化由训练集拟合并冻结。困难、失败前和合法末态继续提供监督。模型没有接触力辅助训练头。

Warp 分片保留完整 20 ms 控制周期、重置前真实下一状态、程序写入求解器后的实际指令、前一拍腕部控制及 episode ID。释放、建立、切换、滑动和单手或双手受力均在真实物理解算后定义。首帧上一拍接触未知时单独标记。各数据集合具备预登记的半开参考区间及独立 episode 编号。历史模型可能训练过同一条示范，比较的范围是单条任务的新物理回放。

## 从已有运行复验

入口均从 DexGym 根目录执行，宿主 Python 由现有 `scripts/supermimic/host.sh` 提供。原始 GPU 数据以带哈希的分片目录保存。已登记区间、采集配置、实际用量、伴随回执及命令在阶段证据中归档。

```bash
MOD=dexgym.tasks.direct.bimanual_hoi_s0.supermimic.basic_dynamics
bash scripts/supermimic/host.sh -m "$MOD.collection" --help
bash scripts/supermimic/host.sh -m "$MOD.coverage" --help
bash scripts/supermimic/host.sh -m "$MOD.train" --help
bash scripts/supermimic/host.sh -m "$MOD.qualification" --help
bash scripts/supermimic/host.sh -m "$MOD.figures" --help
bash scripts/supermimic/host.sh -m "$MOD.visualize" --help
```

评估在选择好候选后冻结模型字节、数据分片、样本种子和物理验收阈值。同一回放给每个预测器相同初态及指令记录。独立资格沿用 4 步物体位置、旋转和关键点 P95 门槛 5 mm、5° 和 4 mm。真实同快照扰动额外评估左右手动作响应，保留原有 80% 方向一致率、0.7 中位余弦和每通道 24 个有效响应门槛。冻结 R0 的收益方向用真实重复物理分支诊断。
