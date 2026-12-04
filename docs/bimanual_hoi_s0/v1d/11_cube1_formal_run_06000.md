# Cube1 单轨迹 PPO 阶段报告

2026 年 12 月 4 日，种子 49 的训练按要求暂停在第 **6,000 / 10,000** 轮。保存的 6,000 轮检查点与本次运行选出的最佳检查点具有同一 SHA-256。策略在 Native MuJoCo、1g 下完成 12.8 秒整段回放，位置与姿态 RMSE 为 **13.77 mm / 8.54°**。 [运行状态](evidence/cube1_formal_seed49_06000/status.json) · [检查点](../../../models/bimanual_hoi_s0/cube1_v1d_seed49_update_006000.pt) · [第 6,000 轮同步回放](evidence/cube1_formal_seed49_06000/evaluation/update_06000/video/reference_zero_ppo_sync.mp4)

## 当前任务

| 项目 | 配置 |
| --- | --- |
| 仿真场景 | 双 Wuji Hand 2.2，50 × 50 × 100 mm 的自由 Cube1 刚体 |
| 单轨迹目标 | `1085186d/000165_000543`，641 个参考状态，640 个 50 Hz 控制区间 |
| PPO | 4,096 个环境，64 步 rollout，种子 49，10,000 轮目标 |
| 观察和动作 | 757D 观察，52D 残差动作，Actor 隐层 512 / 512 / 256 |
| 物理 | 50 Hz 控制，500 Hz MuJoCo Warp 训练物理，独立 Native MuJoCo 回放 |
| 重力 | 0g 起步，在第 300、600、900、1,200 轮后各提高 0.25g |
| 第 6,000 轮任务状态 | 1g、150 控制步训练窗口、物体与手部权重 65/35 |
| 奖励和评估 | 物体误差项乘积，手部姿态及相对位姿跟踪，接触量用于诊断 |
| 采样量 | 已完成 1,572,864,000 个控制转换 |

本次发布的便携轨迹库只包含指定片段，保留原始机器人和人体 NPZ 的字节及 SHA-256。原轨迹库清单摘要另行记录。Cube1 的物理模型和名义参数来自 DexGym。 [单轨迹库清单](../../../data/hoi/processed/cube1_1085186d_000165_000543/manifest.json) · [任务说明](10_cube1_single_reference.md) · [运行源码与数据摘要](evidence/cube1_formal_seed49_06000/source_provenance.json)

## 1g 评估

每轮使用相同的六个 1 秒起点及第 0 帧的整段回放。1 秒精度要求跑满窗口，位置和姿态 RMSE 不超过 15 mm 和 15°，P95 不超过 30 mm 和 30°。

| 轮次 | 从第 0 帧执行 | 位置 RMSE | 姿态 RMSE | 1 秒跑满 | 1 秒精度达标 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [2,000](evidence/cube1_formal_seed49_06000/evaluation/update_02000/review.json) | 12.80 秒 | 33.85 mm | 24.63° | 6/6 | 0/6 |
| [3,000](evidence/cube1_formal_seed49_06000/evaluation/update_03000/review.json) | 12.80 秒 | 21.74 mm | 16.57° | 6/6 | 1/6 |
| [4,000](evidence/cube1_formal_seed49_06000/evaluation/update_04000/review.json) | 10.24 秒后掉落 | 27.49 mm | 13.89° | 6/6 | 2/6 |
| [5,000](evidence/cube1_formal_seed49_06000/evaluation/update_05000/review.json) | 12.80 秒并达标 | 13.91 mm | 8.03° | 6/6 | 3/6 |
| [6,000](evidence/cube1_formal_seed49_06000/evaluation/update_06000/review.json) | 12.80 秒并达标 | 13.77 mm | 8.54° | 6/6 | 4/6 |

表中 RMSE 基于各回放实际执行的区间。第 6,000 轮整段位置和姿态 P95 分别为 24.18 mm 和 16.12°。三个连续检查点补测了相同的六个 3 秒窗口，均跑满，精度达标依次为 2/6、4/6、5/6。 [第 6,000 轮原始物理报告](evidence/cube1_formal_seed49_06000/evaluation/update_06000/native_replay.json) · [3 秒窗口报告](evidence/cube1_formal_seed49_06000/evaluation/update_06000/native_3s_report.json)

## 右手接触

右手接触以 500 Hz 物理求解中的真实接触为准。每个物理子步要求接触距离不超过 0.5 mm，且至少一个手部区域的法向合力大于 0.05 N。在同一个 2 到 7 秒区间，结果如下。

| 轮次 | 左手受力 | 右手受力 | 两手同时受力 |
| --- | ---: | ---: | ---: |
| 4,000 | 2,419/2,500 | 405/2,500 | 382/2,500 |
| 5,000 | 2,422/2,500 | 401/2,500 | 379/2,500 |
| 6,000 | 2,399/2,500 | 558/2,500 | 516/2,500 |

第 5,000 轮中，右手没有受力接触的 378 个控制步有 337 步的参考右手在方块表面 2 mm 以内。手和物体执行位姿都影响实际间隙，人体采集数据提供几何接触线索。第 6,000 轮在同一时间段的右手受力接触率升至 22.32%，双手同时受力率升至 20.64%。整段仍出现 0.80 秒的连续右手无受力接触，最大手物穿透为 13.87 mm，高于上轮的 12.97 mm。该结果来自一个种子和一条轨迹。 [分手接触报告](evidence/cube1_formal_seed49_06000/evaluation/update_06000/contact_audit.json) · [实际 500 Hz 接触记录](evidence/cube1_formal_seed49_06000/evaluation/update_06000/contact_audit.npz)

## 已应用调整与恢复记录

| 测评轮次 | 随后应用的调整 |
| --- | --- |
| 2,000 | 物体线速度奖励尺度由 0.20 改为 0.35 m/s |
| 3,000 | 物体角速度奖励尺度由 3 改为 5 rad/s |
| 4,000 | 训练窗口由 50 改为 150 控制步 |
| 5,000 | 手腕相对方块的位置奖励尺度由 35 改为 25 mm |
| 6,000 | 完成测评并暂停 |

第 1,266 轮曾遇到 Warp 溢出，从第 1,250 轮恢复。主机离线后重新开机，从第 4,260 轮的完整检查点续训。第 4,259 和 4,260 轮的两条训练指标日志缺失，检查点中的步数、模型、优化器和随机数状态经过校验。损坏日志片段和恢复依据随报告归档。 [已应用的调整](evidence/cube1_formal_seed49_06000/decisions/) · [中断记录](evidence/cube1_formal_seed49_06000/incidents/) · [训练、GPU 和运行日志](evidence/cube1_formal_seed49_06000/logs/)

## 复现材料

仓库随附便携单轨迹库、Native 和 Warp 初态资格、物理轨迹、视频、接触审计脚本及最佳检查点。所有导入的二进制产物与日志都有 SHA-256 摘要。 [证据文件摘要](evidence/cube1_formal_seed49_06000/sha256.json) · [评估脚本](evidence/cube1_formal_seed49_06000/reproduce/)

Ubuntu 发布前核验通过。便携库可加载 641 个参考状态和 640 个共享合格初态，检查点可加载且身份与第 6,000 轮一致。V1-D 的 MDP、参考、评估和训练契约测试共 32 项通过。

```bash
library=data/hoi/processed/cube1_1085186d_000165_000543
evidence=docs/bimanual_hoi_s0/v1d/evidence/cube1_formal_seed49_06000
replay=artifacts/bimanual_hoi_s0/cube1_replay_06000
mkdir -p "$replay"
cp -a "$evidence/evaluation/update_06000/." "$replay/"

bash scripts/supermimic/host.sh "$evidence/reproduce/contact_audit.py" \
  "$library" "$library/rsi_qualification.json" \
  models/bimanual_hoi_s0/cube1_v1d_seed49_update_006000.pt "$replay"
```
