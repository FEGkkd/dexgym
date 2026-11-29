# S0-5 v2.2.0 任务修订与训练准入独立复核

**正式训练准入结论为 `PRETRAINING_BLOCKED`。** DCR-012 的签名仿真证据可用于评审直接人体几何、原生名义参考和有界 SuperMimic 接口。正式 G-A 依据原 85% 合法名义覆盖和 70% 签名五帧覆盖分别审核 Train 与 Validation。G-B、G-C0、独立 Final Test 和真实机器人另有各自的验收条件。 [候选变更](../dcr/DCR-012_direct_human_geometry_candidate.md) · [冻结 V1-A](../specs/V1-A_offline_rmb.md) · [冻结 V1-B](../specs/V1-B_residual_environment.md) · [冻结 V1-C0](../specs/V1-C0_world_model.md)

审查者为独立子代理 `/root/readiness_independent`。审查对象为 `3372770d82e48cbd92fe6f7bf12f02c0020de0f9` 上的 DCR-012 候选工作区、调用的共享源码和运行证据。审查者与实现者属于同一模型家族。执行由主任务承担，独立复核采用本地归档回执、留出轨迹、源码和签名原始索引。Ubuntu 逐拍候选数组和学习检查点的本体仍需在保管位置做独立复核。

## 全量候选与原分母复核

逐根核对 Train 和 Validation 回执与签名计划的母源、分区和计划拍。两组共有 32 个母源、308 个分区、116,613 个原计划拍。32 个根都有 `SCREENED_CANDIDATE` 回执，逐根拒绝原因与完成拍之和等于原计划。签名白名单的 168 个 Train 和 56 个 Validation 资产 SHA 无交集。Root 5、五个额外 Train Pilot、24 个 Train 和 8 个 Validation 回执的已登记 freeze 字段完全一致。五个有登记的本地源码文件按原字节匹配 freeze。原生构建首轮在 Wuji 名称接线处退出，修订后核验 SDK 名称与模型执行器别名并绑定有名关节。 [签名计划](../evidence/P01_E_E1/production_plan.json) · [原始白名单](../evidence/P01_D/products/source_whitelist.json) · [构建首轮失败](../evidence/task_redesign_20261129/root5-initial-attempt.log) · [Pilot](../evidence/task_redesign_20261129/pilot-stage.json) · [Train](../evidence/task_redesign_20261129/train-stage.json) · [Validation](../evidence/task_redesign_20261129/validation-stage.json)

| 已核对的候选计数 | Train | Validation |
| --- | ---: | ---: |
| 母源／分区 | 24／228 | 8／80 |
| 原计划拍／联合有效拍／签名五帧候选 | 86,338／85,382／82,559 | 30,275／29,150／28,237 |
| 名义可用拍／联合有效拍 | 71,315／85,382（83.52%） | 24,570／29,150（84.29%） |
| 采样物理完整拍，按联合有效拍计 | 51,280／85,382（60.06%） | 18,128／29,150（62.19%） |
| 采样物理完整拍，按原计划拍计 | 51,280／86,338（59.39%） | 18,128／30,275（59.88%） |
| 连续有效五拍且当前在原签名五帧集合内 | 45,775／82,559（55.45%） | 16,624／28,237（58.87%） |
| 实际仿真积分子步 | 516,473 | 182,010 |

表中五帧分子取连续的完整物理拍，五拍都具备双腕及十指直接目标，末拍属于原签名五帧集合。按较宽的候选名义可用计数对照 85% 数值门，两组分别差 1,260 和 208 拍。采样五帧交集对照 70% 门分别差 12,017 和 3,142 拍。正式分子还需实际主动跟踪及连续证明。跨两组最大拒绝原因是名义姿态净空 23,707 拍，其次是名义未就绪 17,439 拍。物理积分记录的接触和贯穿子步均为零，另有实际净空拒绝 400 拍和实际限位拒绝 1,200 拍。五帧交集来自逐数组审计产物，本复核对照阶段汇总和签名索引复算分母与拒绝守恒。 [候选全量审计](../evidence/task_redesign_20261129/candidate-cohort-manifest.json) · [固定覆盖分母](../specs/V2_1_home_anchored_data_gate_proposal.md)

## Root 5 的几何与物理结果

Root 5 的 13 个分区保留 4,844 个计划拍和 4,831 个联合有效拍。4,618 拍名义可用，3,339 拍开始实际积分，3,248 拍完整通过采样物理筛查，2,854 拍满足直接目标五帧历史且落在原 4,741 个历史候选内。32,780 个实际子步中，32,480 个属于完整通过的物理拍，另有 300 个在拒绝拍中执行。1,175 拍名义净空不足、104 拍命令超步长、73 拍实际限位拒绝、18 拍实际净空拒绝，其余拒绝归于输入无效、START 或名义未就绪。接触及贯穿子步为零。 [Root 5 回执](../evidence/task_redesign_20261129/root5-stage.json) · [直接几何](../evidence/task_redesign_20261129/root5-geometry.json)

3,248 个共同物理拍上，先取每拍十指中的最大世界位置差，再取跨拍 P95。名义 FK 对人体代理为 **81.70 mm**，实测 FK 对同区间人体代理为 **92.05 mm**，实测 FK 对下发名义 FK 为 **26.05 mm**。相同物理拍上，单侧腕位置合池 P95 依次为 3.94、11.89、9.00 mm。人体原注册腕间距经 START 后的最大数值差为 2.22×10⁻¹⁶ m。旧审计 63.20 mm 对应腕对齐后的两套机器人手型，取其各自历史目标和分母。新测量说明实际跟踪和人机形态差各需独立关注，分位数无可加的误差分解。 [当前几何审计](../evidence/task_redesign_20261129/root5-geometry.json) · [旧形态对照](ROOT5_LEGACY_START_INTENT_ERROR_ATTRIBUTION.md)

Root 5 视频的 SHA 和候选／物理 manifest SHA 与归档对齐。帧索引覆盖 4,844 个计划拍的每隔一拍，总计 2,422 帧、96.88 秒。原始拓扑和直接目标两个人体画面使用各自适配的视图比例，物理画面显示已执行区间末值及完整或拒绝状态。 [视频回执](../evidence/task_redesign_20261129/video/receipt.json) · [视频元数据](../evidence/task_redesign_20261129/video/ffprobe.json)

## 因果、坐标与物理路径

- 原生手侧按 writer 事件时钟推进。每侧取当前截止前已发布且时龄有效的最新输出，source instance、手套或拓扑换代时重置相应 Wuji 会话。Marvin 在 4 ms 网格使用已到达的双腕输入和前次名义指令做提案，50 Hz 参考保留当前拍的关节和年龄。共享 START 由尾随稳定窗口锁存一个单位尺度刚体变换，原生 ROS/DDS 回调时刻仍是 `UNKNOWN`。 [名义构建](../../../scripts/s0_5_campaign_teleop/build_causal_native_rmb.py)
- 人体分支读取带原时钟和有名拓扑的原 MANUS 与 Tracker。局部指标保存人体的米制长度，并按固定签名 Home 尺度给出归一化分量。腕及世界指尖在工程代理坐标下比较，解剖腕掌外参为 `UNKNOWN`。实际腕代理须由 sidecar 的掌姿和固定附件复算，sidecar 中的 `actual_wrist_*` 是模型 TCP。名义与实际几何的 Actor 路径使用同一个有名 FK 和特征提取。 [人体特征](../../../source/dexgym/tasks/direct/wholebody_s05/v1/rmb/human_motion_features.py) · [Actor 与 reward](../../../source/dexgym/tasks/direct/wholebody_s05/v2/task.py)
- 物理筛查以 50 Hz 发出候选关节向量，在重力下执行最多十个 2 ms 子步。边界从合法名义位置、零速度和同值 Servo 初始化。筛查记录已执行子步、状态、施加控制、力矩、接触、净空及首个拒绝原因。筛查对积分终点取 0.500 mm 净空。烟测通过共享任务入口使用原签名独立投影和连续关节扫掠。筛查的物理末值位于输入截止后，与区间内保持的人体参考比较。 [离散筛查](../../../scripts/s0_5_campaign_teleop/screen_causal_rmb_physics.py) · [实际 Servo](../../../source/dexgym/tasks/direct/wholebody_s05/v1/task/physics.py) · [扫掠](../../../source/dexgym/tasks/direct/wholebody_s05/v1/task/native_sweep.py)

## 有界学习语义

Actor 当前帧包含直接目标、名义及实测 FK、有效掩码和控制记忆，配合四个较早帧及 54 个有名残差轴。复位、输入失效、时钟间断和世代改变触发历史边界。两条物理 lane 分属不同 Train 母源，拟合一条，另一条供相同执行命令的 1／4／8 步检查。拟合对原始动作使用固定脉冲，WM 以实测区间首态、Servo 初态和真实施加目标的均值预测复位前的关节和速度。Replay 保存下发值和全部子步的目标、控制及力矩。世界模型增量采用末值减首值。 [参考窗口](../../../source/dexgym/tasks/direct/wholebody_s05/v2/reference.py) · [Replay 和学习适配](../../../source/dexgym/tasks/direct/wholebody_s05/v2/learning.py)

WM 和 Critic 使用 Adam，Actor 使用无权重衰减的 AdamW。Actor 对冻结的 WM、几何 reward 与受限价值终项反传输入梯度，Critic 回归从该想象轨迹计算的 λ-return。烟测要求三个参数组分别出现一次有限非零更新，并核对其他组的参数差。FailureHead 优化步数为零。留出窗口按同一实加控制检查 Servo 递推、持久状态和恒速度基线。Checkpoint 核查网络、优化器、归一化和同输入推理，再从新鲜复位做四拍实测，恢复策略是 `refill_required`。 [烟测](../../../source/dexgym/tasks/direct/wholebody_s05/v2/smoke.py) · [共享优化器与迭代](../../../source/dexgym/algorithms/supermimic/dex_reference/engine.py)

## 实际烟测与复算

两次 R04 均使用 MuJoCo 3.13.0 同一签名资产和匹配的 Servo 身份。Root 5 的 12 拍为拟合窗口，Pilot 母源 `capture:1bc59d07cb650ee219d5adbf` 的 12 拍为留出窗口。两条 lane 都有筛查初态见证，程序逐元素比对 `q_start=q_nominal` 并要求 `qd_start=0`。两个入口均得到 Actor 输入 `[2,26695]`、54 轴、48 个合法采集转移和重载后的 8 个合法转移，总计各 56 个实际物理转移／560 子步。每端均有 16 个计数独立的想象转移。R02 Warp 因与筛查的运行身份不同触发拒绝，归档保留该次日志。 [CPU R04](../evidence/task_redesign_20261129/smoke-cpu.json) · [Warp R04](../evidence/task_redesign_20261129/smoke-warp.json) · [旧 Warp 拒绝](../evidence/task_redesign_20261129/warp-rejected-runtime.log)

| 独立核对项目 | CPU | Warp（RTX 5090） |
| --- | ---: | ---: |
| WM／Actor／Critic 优化步 | 1／1／1 | 1／1／1 |
| WM／Actor／Critic 裁剪前梯度范数 | 53.2487／0.0012783／7.1428 | 63.4379／0.0018080／7.2515 |
| 观察到参数更新的阶段 | WM → Actor、Critic | WM → Actor、Critic |
| 重载物理 rollout | 两条 lane 各 4 拍，零事件 | 两条 lane 各 4 拍，零事件 |
| 1／4／8 步抽样个数／独特起始时标 | 4／4 | 4／2 |
| 端到端运行时间 | 3.62 s | 14.54 s |

参数最大绝对变化均约 1.10×10⁻⁴。Warp 本进程 PyTorch 峰值分配为 587,860,992 字节，峰值保留为 635,437,056 字节。两端的同姿态奖励约 1.000，指尖与捏合扰动后约 0.970，硬失败为零。读取两个归档 NPZ，逐项核对 SHA、全部 20 ms 相邻时标、连续首末状态、事件、接触、Servo 初末及实际均值。独立递推与记录的最坏差值小于 2.39×10⁻⁷ rad。用实际关节状态及三个预测的保存值，分别以 ° 和 rad/s 独立重算全部 q／qd 分位数，最大数值差约 1.42×10⁻⁶。CPU 的留出轨迹覆盖一个真实复位起点，实测速度为零且 q 与初始 Servo 同值。 [CPU 采集](../evidence/task_redesign_20261129/collection-cpu.json) · [Warp 采集](../evidence/task_redesign_20261129/collection-warp.json) · [CPU 留出 trace](../evidence/task_redesign_20261129/heldout-cpu.npz) · [Warp 留出 trace](../evidence/task_redesign_20261129/heldout-warp.npz)

动作头梯度收据与两端 R04 烟测和优化器检查点的 SHA 声明相符。按左臂、右臂、左手、右手计，CPU 和 Warp 的非零输出轴均为 7／7／20／20。该观测表明本次想象更新的梯度到达全部动作头输出参数，真实动作方向、效应大小与低误差域的物理可控性仍按 G-C0 的独立差分试验判定。 [动作头梯度](../evidence/task_redesign_20261129/action-group-gradients.json) · [动作导数及边界资格](../specs/V1-C0_world_model.md#动作梯度边界和模型利用)

| 同一已执行控制的每拍最差十指 P95 | 1 步 | 4 步 | 8 步 |
| --- | ---: | ---: | ---: |
| CPU WM／持久／恒速（mm） | 5.34／1.06／0.66 | 20.38／2.98／3.01 | 38.24／3.01／6.78 |
| Warp WM／持久／恒速（mm） | 5.38／1.10／0.20 | 19.95／2.47／1.91 | 37.65／2.40／6.33 |
| 原 G-C0 十指 P95（mm） | 2 | 5 | 8 |

WM 在所有实测步长的十指误差高于两条基线。8 步最大轴关节误差 P95 为 CPU 12.88°、Warp 12.60°，原限值为 3°。留出窗内没有主动捏合误差样本。两条轨迹证明了算法链路能运行和有限梯度能更新参数，正式模型质量门在现有数据和误差下缺乏通过证据。 [CPU 指标](../evidence/task_redesign_20261129/smoke-cpu.json) · [Warp 指标](../evidence/task_redesign_20261129/smoke-warp.json) · [原质量门](../specs/V1-C0_world_model.md)

候选 Root 5 的 B0／零残差 B54 实测对照完成 12 拍静态及 12 拍动态，每拍比较下发、实加、控制、复位前状态、事件及 reward。NaN 动作触发独立回退，10 个子步且 reward 为零。四个已证直线路径的静态帧上，B14、B40、B54 的受限贪心 reward 增量范围分别为 0–0.01800、0.00297–0.00312、0.00297–0.01961，试探使用静态几何分数和直线路径净空。共享签名物理另有 CPU 全 54 轴共 108 个正负探针，每个 10 子步并验证相应方向。CPU／Warp 的 15 个自由响应工况在两世界下共记录 340 个实际受守卫区间，最大 q 差 2.742×10⁻⁶ rad、指尖差 1.123 μm。相关归档测试为 18 个几何/任务测试和 3 个原生时钟单元测试通过。 [候选静动与容量](../evidence/task_redesign_20261129/root5-residual-capacity.json) · [CPU 轴探针](../evidence/task_redesign_20261129/cpu-signed-pulses.json) · [自由响应对等](../evidence/task_redesign_20261129/cpu-warp-free-response.json) · [几何与任务回归](../evidence/task_redesign_20261129/geometry-and-task-tests.log) · [时钟回归](../evidence/task_redesign_20261129/native-unit-tests.log)

## 正式资格前的发现

| 发现 | 证据与影响 |
| --- | --- |
| 逐对净空的数值故障 | `NativeSweep.minimum_gap` 用 Python 的 `min` 累积窄相位返回值。单对的 NaN 或正无穷可能被有限的 5 mm 报告上限吞掉，候选筛查只看到聚合值。生产扫掠的 `_probe` 对单对距离另有有限性检查。候选净空证据需要逐对异常注入和明确拒绝，才能取证该失效路径。 |
| 跨分区片段与名义速度 | HMB 的 `segment_id` 是分区内编号。筛查跨文件比较相同局部编号，边界是否续算可能受编号巧合影响。构建器的 `qd_nominal_mask` 使用相邻时间、世代及各组状态，名义速度仍可采用上一联合无效拍或旧签名片段的关节值。人体速度另有合法端点和相邻性检查。正式登记需要根级连续身份、相应的速度边界回归与原五帧成员逐行复核。 |
| 片段初始化证据 | R04 已将入口限为经过筛查的复位边界并比对初态，片段首帧的名义速度显式为零且 mask 关闭。两次 R04 均绑定实际选段。后续全量资格仍需逐段核查物理与观测边界。 |
| 运行身份 | 阶段 freeze 锁定显式输入、原生库与部分构建和筛查源码。共享 HMB reader、safety、窄相位以及入口自身的可执行内容需通过运行源码包或附加清单绑定。Validation 阶段收据相同的 freeze 字段提供局部复算依据。 |
| 仿真学习与评价规模 | 1／4／8 步窗口从一个留出 Train 母源的一段固定参考中有放回抽取。正式 G-C0 要求六个留出母源中的调试与资格隔离、至少 1,024 个合格锚点和 4,096 个同控制案例，并核查独立探索、梯度、故障边界和实际 watchdog。 |

[签名 HMB 分段](../../../source/dexgym/tasks/direct/wholebody_s05/data/hmb_build.py) · [跨分区筛查](../../../scripts/s0_5_campaign_teleop/screen_causal_rmb_physics.py) · [阶段冻结](../../../scripts/s0_5_campaign_teleop/run_direct_rmb_candidate.py) · [正式 G-C0](../specs/V1-C0_world_model.md)

正式 G-A 仍需过原合法覆盖与连续证明，并获得签名低误差和共同改善域。G-B 仍需接入通过 G-A 的 RMB，在至少 16 源各 32 拍复核真样本和复位，完成部署 Builder 对等、边界、批量和长窗取证。G-C0 按独立适用域验证误差、54 轴探索、梯度、故障边界和真实 watchdog。DCR-012 的批准、正式训练预算与实际机器人授权由项目用户分别签核。 [验收与风险](../dcr/DCR-012_direct_human_geometry_candidate.md) · [正式数据门](../specs/V1-A_offline_rmb.md) · [正式环境门](../specs/V1-B_residual_environment.md) · [正式模型门](../specs/V1-C0_world_model.md)
