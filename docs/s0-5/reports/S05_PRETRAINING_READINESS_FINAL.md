# S0-5 训练前准入审计

**PRETRAINING_BLOCKED · DIAGNOSTIC_ONLY · 2026-11-29**

第 5 根在固定虚拟旋转下未到达 START。历史诊断偏航到达 START 后，54 DoF MuJoCo 按原时轴执行至 **4.142 s／96.068 s**，随即停在无法取得连续证明的保持命令。完整 4,804 拍都有状态记录，4,596 拍标为 `NOT_EXECUTED`。六个冻结 Train Pilot、本版全量 RMB 和正式训练资格均未开始。DCR-010 与 DCR-011 仍待审核。 [DCR-010](../dcr/DCR-010_offline_rmb_first.md) · [DCR-011](../dcr/DCR-011_native_rmb_pretraining_candidate.md) · [机器可读准入](../evidence/pretraining_readiness/readiness_gate.json)

## 版本、来源和适用范围

| 项目 | 本轮核对值 |
|---|---|
| DexGym 基线 | `a2d65dee869345795d3f5f31112f3724ac3dd231`，远端 `s0-5` |
| Teleop 仿真基线 | `6d0b0b5b2601618f1b0052d93ef2403eea9b064a`，远端 `codex/whole-body-sim-phase1` |
| 输入和归档 | 原 HMB、原始 MCAP 和已归档 Wuji 全事件输出只读，数据根 `capture:b63bc72d2e8b2ee395e966f6` |
| MuJoCo 签名模型 | `939b3651e2426e596eed482e70a68c2382720df1fd55b124aa5f0893b640e92d` |
| 手部命令来源 | 原生 Wuji C++ SDK、滤波和 driver handoff，左右各 11,621 条完整原事件；`RECORDED_EVENT_REPLAY` |
| 输入与反馈时序 | 原生手部 writer 事件、约 120 Hz，Marvin 250 Hz，物理 500 Hz，RMB 50 Hz。反馈按原始 HMB 签名拍取此前不足 2 ms 可用的最近实测。历史 ROS 回调／DDS 调度保持 UNKNOWN。 |
| 解剖与部署资格 | `WRIST_PROXY_ONLY`，腕掌解剖外参 UNKNOWN，真机、实时和真实物理标定留在独立部署门禁。 |

原 HMB 审计核对 224 份原始资产的哈希和所有分区的来源。Train 和 Validation 母源及原始资产摘要交集为零。只读动作代理扫描使用相同固定几何规则，Train 和 Validation 分别发现 39 和 3 次拇中捏合代理段。连续快速开合代理在两组各为零。该结论适用于已登记的采样率与动作规则。 [HMB 回执](../evidence/pretraining_readiness/hmb-audit.json) · [动作代理扫描](../evidence/pretraining_readiness/hmb-gestures.json)

| 原始范围 | 母源 | 分区 | 计划拍 | 联合有效拍 | 五帧候选 |
|---|---:|---:|---:|---:|---:|
| Train | 24 | 228 | 86,338 | 85,382 | 82,559 |
| Validation | 8 | 80 | 30,275 | 29,150 | 28,237 |
| 合计 | 32 | 308 | 116,613 | 114,532 | 110,796 |
| 第 5 根 | 1 | 13 | 4,844 | 4,831 | 4,741 |
| 第 5 根 START 后 | 1 | 13 | 4,804 | 4,794 | 4,708 |

## 第 5 根控制、执行和连续证明

| 候选 | START | 物理子步 | 实测仿真 | 50 Hz 严格反馈 | ACTIVE／4,794 | 五帧／4,708 |
|---|---|---:|---:|---:|---:|---:|
| 固定旋转，深度 24 | 未到达 | 0 | 0 s | 0 | 0 | 0 |
| 历史诊断偏航，深度 24 | 到达 | 2,067 | 4.134 s | 206 | 143 | 138 |
| 历史诊断偏航，深度 32 | 到达 | 2,071 | 4.142 s | 207 | 143（2.98%） | 138（2.93%） |

固定旋转的 START 探测结束于 `NATIVE_PAIR_HOLD`，两腕位置仍偏差约 238 和 169 mm。历史诊断偏航的最终 START 双腕位置误差约 0.281／0.252 mm，姿态误差约 0.0032°／0.0020°。偏航组的双腕动态位置 P95 为 13.71／37.47 mm，姿态 P95 为 14.42°／8.85°，由 207 个有因果反馈的拍计算，实测范围只覆盖最前面的 4.142 s。 [固定旋转回执](../evidence/pretraining_readiness/fixed-r03/receipt.json) · [偏航回执](../evidence/pretraining_readiness/root05-diagnostic-yaw-r03/receipt.json) · [深度 32 回执](../evidence/pretraining_readiness/yaw-depth32/receipt.json)

深度 24 的失败记录定位到右拇指与食指的指尖传感器碰撞体。将同一个保持包络的细分深度提高到 32 后取得连续证明，净空仍为 0.500 mm。复验新增四个实际子步，随后同一对的另一个保持包络又未获得连续证明。该包络在单独的只读深度 40 复核中取得证明，本轮没有据此重新启动。已执行前缀没有观测到接触、穿透或实际速度超限。前缀最小观测净空为 1.184 mm，最大手部速度为 3.218 rad/s，实际阈值为 5 rad/s。余下未执行拍保留人体与目标，视频第四栏标明缺测。 [原终止保持复算](../evidence/pretraining_readiness/terminal-hold-proof.json) · [后续终止保持复算](../evidence/pretraining_readiness/terminal-depth32-proof.json) · [四栏同步视频](../evidence/pretraining_readiness/video-depth32-proxy/root05-native-full-body.mp4)

## 人体意图和模型

新的候选把人体功能几何、机器人形态目标、签名模型运动学见证分层。全根记录 4,844 拍，START 后有 4,792 拍生成独立形态拟合，只有 70 拍产生经过连续证明的移动近似，4,722 拍只证明原状态可保持，12 拍输入不合格。首个固定旋转的目标未同时满足腕部误差与路径资格。旧的 187 个近捏合静态见证须与动态跟踪分开统计，本轮未取得对应的连续功能跟踪资格。 [运动学回执](../evidence/pretraining_readiness/dynamic-r03/summary.json) · [独立复算](../evidence/pretraining_readiness/review-dynamic.json)

原生链路映射 54 个命名关节。签名和 Teleop 两个模型各通过 54 轴双向独立扰动核验。48 组混合姿态仍显示左／右手最大指尖差约 6.789／5.823 mm，替代模型手部桥接掩码均关闭。候选物理、FK 和 CPU 环境统一使用同一签名模型。接触证明、Score Site、传感器碰撞代理和实体穿透分别核算。 [模型审计](../evidence/pretraining_readiness/model-audit-r03.json.gz)

## 训练接口和资源

签名模型 CPU 验证累计 269 条真实 MuJoCo 合成 transition，B0 与零残差 B54 在两组 16 拍 episode 逐值一致。通过 54 轴正反向物理响应、投影、批量隔离、reset、观测因果和 Actor 到独立奖励的梯度检查。额外执行状态及掩码使诊断候选五帧观测为 8,625 维，现行 8,515 维生产输入仍按原契约。V1-C0 对训练侧和留出侧的实际合成 transition 检查了回放和 1／4／8 步随机初始化推理接口，优化器更新数为 **0**。临时 checkpoint 只验证格式。33 项 pytest、5 项子检查，以及原生时钟和动态目标专项测试通过。正式 RMB admission 拒绝合成库。 [CPU 接口回执与轨迹](../evidence/pretraining_readiness/rl-r03/interface_report.json) · [回归日志](../evidence/pretraining_readiness/regressions-r04.log)

实测 CPU 进程峰值约 1.96 GiB。当前丰富的候选回放字节布局，按 1,024 环境 × 1,800 步推算约 **187.2 GiB**，远超已探测 32 GiB GPU 的物理容量。该估算只含回放。实际训练需要以可回溯的帧索引、去重后的因果历史或受控 CPU→GPU 批量加载测试内存占用。GPU 当时满载，Warp 对等与吞吐保持 UNKNOWN。 [资源估算](../evidence/pretraining_readiness/rl-r03/interface_report.json)

## 准入处置

G0 原始数据谱系通过。G2、G3、G5 与 G6 有明确失败证据。历史原生一致性、单一签名资产与 CPU 接口提供了诊断支持。正式 RMB、两组独立覆盖、真实 RMB 训练隔离、正式 Reward 资格和 GPU／World Model 资格保持 UNKNOWN。独立 Reviewer 维持 BLOCK，机器检查将拒绝把本轮产物提升为训练就绪。

接续工作的必要条件是固定 START 按相同原始目标取得完整双臂双手的实际证据，解决后续保持和恢复的连续证明，获批 DCR 后依序完成六根、全量 RMB 及每 split 的 85%／70% 审核，完成合格数据下的 B0/B54、CPU/Warp 对等和 C0 准入。正式训练需另行授权。 [独立审核](S05_PRETRAINING_READINESS_independent_review.md) · [文件及产物 SHA](../evidence/pretraining_readiness/evidence.sha256)
