# S0-5 正式训练前独立技术复核

**复核结论为 `PRETRAINING_BLOCKED`。** 固定旋转方案未进入第 5 根历史段的物理执行。共同偏航诊断方案完成 START，最新运行走完 2,071／48,040 个历史物理子步后停止。六根先导与 32 根正式 RMB 的前置门未满足，G13 保留训练阻断。

## 复核范围与来源

本报告由独立审查子代理编写。审查者与实现者使用独立任务上下文，属于同一模型家族。审查从 DexGym `a2d65dee869345795d3f5f31112f3724ac3dd231` 和原生 Teleop `6d0b0b5b2601618f1b0052d93ef2403eea9b064a` 出发。实际运行身份按各回执核对。检查对象包括诊断构建器、控制与 Servo、独立意图求解、54 轴模型、合成 V1-B／V1-C0 接口和训练准入检查器。 [原生事件基线复核](ROOT5_NATIVE_INTENT_independent_review.md) · [DCR-010 原始技术复核](DCR-010_offline_rmb_independent_review.md)

DCR-010 和 DCR-011 均为 `PENDING_HUMAN_REVIEW`。本次独立复核和所有候选 evidence 适用范围为 MuJoCo 仿真。实物腕掌外参为 `UNKNOWN`，人体腕目标沿用 `WRIST_PROXY_ONLY`。本次复核使用源码、签名输入、日志和合成控制，训练授权和硬件授权均为 `false`。 [DCR-010](../dcr/DCR-010_offline_rmb_first.md) · [DCR-011](../dcr/DCR-011_native_rmb_pretraining_candidate.md) · [冻结 RMB 契约](../specs/V2_rmb_contract.md)

## 数据与因果链路

- 复算本地签名生产计划与 HMB manifest 的 SHA-256，核对 32 根及 24／8 分组和 86,338／30,275 个原计划拍。第 5 根在原计划为 13 分区、4,844 拍。START 后原历史窗口 96.068267152 s，4,804 个控制区间包含 48,040 个计划物理子步，即 96.080 s 仿真预算。原联合有效／五帧候选分母分别为 4,794／4,708。 [签名生产计划](../evidence/P01_E_E1/production_plan.json) · [签名 HMB manifest](../evidence/P01_E_E1/hmb_manifest.json)
- 原生侧封存每手 11,621 条原始写入事件，既有独立复算逐事件对齐 L2／L3／L4，两个完整输出逐字节一致。本次构建器从已核验的原始事件和原生 Wuji 输出载入，普通分区延续状态，原生 Marvin 以 250 Hz 更新，按 500 Hz 执行并在原 50 Hz 签名拍读出。驱动接收参数使用同一重建时间作为命令与到达时刻，因果读取取签名拍之前不足 2 ms 的最近可用状态。历史 ROS callback 和 DDS 调度仍为 `UNOBSERVED`。 [全事件回执](../campaign/evidence/native-intent-root05/native-event-replay-summary.json) · [上轮逐事件独立复算](../campaign/evidence/native-intent-root05/independent-recompute.json)
- 人体源、原生名义参考和实测分别保存。功能拟合读取原 MANUS、腕代理与签名模型，以前一可行状态为种子。R03 校验源的时钟世代、标定和 topology，并将静止回退标为 `CERTIFIED_HOLD_ONLY`。运动学候选的 `dynamic_tracking_qualified` 为 `false`。评分点、签名碰撞体和 MuJoCo 接触分别取证。0.500 mm 正净空维持，零间隙合法接触资格仍缺实际证据。 [DCR-011 候选契约](../dcr/DCR-011_native_rmb_pretraining_candidate.md)

原始 HMB 审计覆盖 224 份原始资产哈希。两组母源身份与原始资产哈希交集均为 0。独立读取本地审计回执，按签名计划核对每根在原分组中的身份、原分区数及计划拍，重加每根的原联合有效拍及五帧候选。固定 50 Hz 姿态代理在 32 根中识别 42 段拇中捏合，快速重复开合在该规则下为 0 段。后者保留 `INSUFFICIENT_SOURCE_EVIDENCE`，结论限定于本次采样与规则。动作分类供来源清点，Validation 记录没有用于拟合、选择或更改资格。 [HMB 审计回执](../evidence/pretraining_readiness/hmb-audit.json) · [32 根动作代理账本](../evidence/pretraining_readiness/hmb-gestures.json)

| 来源 | 母源 | 分区 | 原计划 | 原联合有效 | 原五帧候选 |
|---|---:|---:|---:|---:|---:|
| Train | 24 | 228 | 86,338 | 85,382 | 82,559 |
| Validation | 8 | 80 | 30,275 | 29,150 | 28,237 |
| 合计 | 32 | 308 | 116,613 | 114,532 | 110,796 |

## 第 5 根执行与复算

独立复算脚本核对输入产物哈希、全部 4,804 个签名行与 48,040 个计划子步的键和值、可用时标、最近因果反馈、每个实际步的命令或保持证明、三个关节状态字段与 Servo 递推。R03 的固定旋转和诊断共同偏航均通过复算。R04 使用追加 START 检查的脚本验证各阶段事件、已推进物理的前置许可和历史起始实测状态，返回 0。静态与实际反馈的真值范围仍以各自日志为限。 [固定旋转独立复算](../evidence/pretraining_readiness/review-native-fixed-r03.json) · [共同偏航独立复算](../evidence/pretraining_readiness/review-native-yaw-r03.json)

| 路线 | START | 历史物理子步 | 严格签名反馈拍 | 名义活动拍 | 诊断五帧 | 未执行拍 |
|---|---|---:|---:|---:|---:|---:|
| R03 固定旋转 | `START_UNQUALIFIED` | 0 | 0 | 0 | 0 | 4,804 |
| R03 共同偏航，保持证明深度 24 | `START_REACHED` | 2,067 | 206 | 143 | 138 | 4,597 |
| R04 共同偏航，保持证明深度 32 | `START_REACHED` | 2,071 | 207 | 143 | 138 | 4,596 |

固定旋转方案的腕阶段用尽 500 个控制拍，Dwell 仍为 0。终点的左右腕位置误差为 238.18／168.52 mm，角误差为 41.16°／14.96°。共同偏航 R03 完成 11 阶段，最后一个阶段的左右腕误差为 0.281／0.252 mm 和 0.00324°／0.00197°。两个本地 START 摘要的字节均与其运行回执哈希相同。 [R03 固定旋转 START](../evidence/pretraining_readiness/fixed-r03/start.json) · [R03 诊断共同偏航 START](../evidence/pretraining_readiness/root05-diagnostic-yaw-r03/start.json)

R03 在 recorder-relative 4.920 s 的签名拍触发 `HOLD_INFEASIBLE:SWEEP_UNPROVEN`。终止叶涉及签名模型碰撞对 2425。只读复证明保留该次实际下发、Servo 滤波和实测边界，深度 32 对相同包围盒取得许可。R04 以这一更深的预算只复证不变保持，推进四个额外 2 ms 子步，在 4.940 s 签名拍的子步索引 1 再次停止。仍是右拇食传感器碰撞对 2425。该新终点的独立扫掠在深度 32 未证，采样最小间隙 0.584 mm，更深的只读深度 40 获证且物理子步为 0。常规候选运动仍走原证明限制，R04 的物理结论沿用实际运行的边界。 [R03 终点复证明](../evidence/pretraining_readiness/terminal-hold-proof.json) · [R04 终点复证明](../evidence/pretraining_readiness/terminal-depth32-proof.json)

R04 实测前缀共有 207 个完整控制拍、64 个活动恢复尝试拍，观测接触和穿透各为 0。实测最小间隙约 1.184 mm，臂／手轴速度峰值约 0.653／3.218 rad/s，连续两子步实测手轴加速度差分峰值约 77.403 rad/s²。START 的 980 条阶段记录覆盖 3.920 s 仿真，阶段采样的手轴速度峰值约 3.980 rad/s。4,596 个未执行拍保留在分母。复算报告、START 摘要及终点诊断均与同一运行回执相符。 [R04 运行回执](../evidence/pretraining_readiness/yaw-depth32/receipt.json) · [R04 独立复算](../evidence/pretraining_readiness/review-native-depth32.json)

独立重算 R04 及早期 R02 的 MP4、海报、各自运行回执和签名账本的哈希绑定。R04 四栏视频以 25 fps 输出 2,402 帧，103 帧具有签名拍因果实测。缺测画面保留无反馈状态。 [R04 四栏视频及回执](../evidence/pretraining_readiness/video-depth32/receipt.json) · [R02 视频回执](../evidence/pretraining_readiness/video-yaw/receipt.json)

新版 R04 视频沿用同一签名账本，第二栏绘制经过共同刚体变换的注册腕代理，海报选用 0.040 s 有因果实测反馈的画面，独立核对了运行回执、账本、视频和海报的哈希绑定。 [新版四栏视频](../evidence/pretraining_readiness/video-depth32-proxy/root05-native-full-body.mp4) · [新版视频回执](../evidence/pretraining_readiness/video-depth32-proxy/receipt.json)

R03 动态意图账本通过独立的逐行哈希、因果时标、相邻状态和五次多项式导数复算。4,844 行包含 40 个 START 前拍、12 个输入无效拍及 4,792 个形态拟合拍。70 个拟合拍获得移动近似证书，4,722 个证书只支持保持。固定旋转首锚点的腕代理误差超出 START 容差，Home 路径为 `UNKNOWN`。该账本的运动学速度峰值为臂 1.350 rad/s、手 0.935 rad/s，加速度峰值为臂 207.846 rad/s²、手 143.973 rad/s²。加速度为描述统计，现有证据没有登记对应的加速度验收阈值。该账本的物理步数为 0。训练用手部目标的连续跟踪、接触恢复和实际执行须另有证据。 [动态候选摘要](../evidence/pretraining_readiness/dynamic-r03/summary.json) · [动态候选独立复算](../evidence/pretraining_readiness/review-dynamic.json)

## 模型与合成接口

签名模型和 alternate Teleop 模型各自通过同名 54 轴正负扰动和独立变换树 FK。独立复算两模型各 108 个轴向探针的误差及通过掩码。腕部桥接通过本次探针阈值。48 个混合姿态中本地评分指尖的最大差为左约 6.79 mm／右约 5.82 mm。两侧手目标的同名关节桥接掩码均未达到阈值。签名模型的实际状态和 FK 有可追溯身份，备用模型手部桥接仍缺资格。 [模型审计及逐探针证据](../evidence/pretraining_readiness/model-audit-r03.json.gz)

R03 合成预检通过 269 次实际 MuJoCo 环境转移，覆盖 54 轴正负动作、NaN 回退、批次与复位隔离、因果历史及有掩码的独立目标。独立读取本地 NPZ，核对其 SHA-256，B0 和零残差 B54 的请求、签名下发、应用、控制、复位前实测、事件及 Reward 字节完全相同。世界模型使用实际反馈和实加控制，做单步与多步的未训练接口检查，合成留出 lane 与拟合用 normalizer 分离。一次性 checkpoint 用来核对版本与独立 task ID，优化器更新计数为 0。Ubuntu 回归记录为 33 项测试和 5 项子测试通过，另有 3 项原生候选和 4 项动态候选检查通过。直接 Reward 软梯度属于合成探针。共享想象适配器的 `soft` 参数转发以及不合格腕姿态的 rotation 指标仍需在正式接口集成时验收。 [合成接口回执](../evidence/pretraining_readiness/rl-r03/interface_report.json) · [实测合成数据](../evidence/pretraining_readiness/rl-r03/synthetic_physical_wm_trace.npz) · [Ubuntu 回归日志](../evidence/pretraining_readiness/regressions-r04.log)

## 仍阻断训练的事项

| 门 | 独立判断 |
|---|---|
| G2、G5、G6 | 固定旋转 START 未合格。R04 经过有限物理前缀后仍因保持命令的连续证明不足而停止。完整运动与恢复资格缺失。 |
| G7、G8、G9 | 共同偏航诊断以原分母得到 143／4,794 名义活动拍（2.983%）和 138／4,708 五帧活动历史（2.931%），低于 4,075 和 3,296 的对应门槛。正式覆盖分子和两组正式 RMB 未产出。原始 HMB 的母源隔离只能支持来源审计。 |
| G1、G3、G4 | 固定根原生 Wuji 恢复、签名 FK 和独立运动学见证可审查。全套原生 54 轴动态执行、手部评分模型的有效桥接、运动中对捏与碰撞恢复需要专门的实际证据。 |
| G10、G11、G12 | 独立目标 Reward 和 54 维接口允许合成和零残差检查。正式 Reward 审批、合格 RMB 联调、签名 GPU 可比性和有资格的实际世界模型验证仍缺。 |
| G13 | 已形成独立的技术复核结论。训练关键依赖仍开启，G13 维持阻断。 |

准入检查器现在只允许 G0 以 `HMB_SOURCE_ONLY` 通过。它要求候选 DCR 字节哈希、原 HMB 审计及签名计划，并把当前状态固定为 `PRETRAINING_BLOCKED`。Windows 本地单独执行五项标准库门禁测试全部通过，包含拒收诊断资格、拒绝改变原始分母和拒绝外部证据路径。 [准入检查器](../../../scripts/s0_5_campaign/pretraining_readiness.py) · [准入控制用例](../../../tests/s0_5/unit/test_pretraining_readiness.py)
