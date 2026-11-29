# S0-5 任务修订、全量候选库和训练准入结论

**2026-11-29 · DIAGNOSTIC_ONLY · PRETRAINING_BLOCKED**

32 个签名母源均完成原生因果名义参考构建和实际 MuJoCo 筛查。69,408 个原计划拍完成全部 10 个子步并通过该版本的采样资格。新 54 DoF 任务在 CPU 和 RTX 5090 MuJoCo Warp 各执行 56 个物理区间，并各完成一次 World Model、Actor、Critic 参数更新及检查点重载。两组覆盖和独立 World Model 资格仍限制正式训练。 [候选 DCR](../dcr/DCR-012_direct_human_geometry_candidate.md) · [独立审查](S05_TASK_REDESIGN_AND_TRAINING_READINESS_INDEPENDENT_REVIEW.md)

## 版本与资产

| 项目 | 核验结果 |
| --- | --- |
| DexGym `s0-5` 起点 | `3372770d82e48cbd92fe6f7bf12f02c0020de0f9` |
| 读取的 DexGym `main` | `e7f747e16e83aea4f8e6549e216cdd751bede229` |
| 原生 Teleop | `6d0b0b5b2601618f1b0052d93ef2403eea9b064a` |
| HMB manifest SHA-256 | `e63df2698feb812bc300593d9bf8d1ad3dcae1d2dc59aa4d3a3dfa96851d8074` |
| 训练／FK／物理统一模型 XML SHA-256 | `939b3651e2426e596eed482e70a68c2382720df1fd55b124aa5f0893b640e92d` |
| Wuji SDK SHA-256 | `1bdc160c6c27a9b1bfa727dfb7c33c8b01fbb5acbefc8cfdfa17b2fd84c75282` |
| Servo 和依赖签名 | `2a61a720dbf83c3094805830922dc9f95c93c678d8c84ad82d8d9d61492f6b4a`，MuJoCo 3.13.0 |

复用成熟的原生 Wuji、Marvin 适配器、命名关节、分段参考和 CPU/Warp Servo。以前的名义手型形态目标保留在历史对照报告中。新路径用完整 MANUS writer 事件保持原生会话历史，在签名 HMB 的 50 Hz 控制拍取因果输出。Marvin 继续在 250 Hz 推进。实际回放和训练用签名模型，每拍 10 个 2 ms 步。手部 SDK 固件名按签名模型的 actuator transmission 对应到解剖命名铰链。 [候选总体设计](../MASTER_DESIGN_v2.2.0_candidate.md) · [候选数据和任务契约](../specs/V2_2_direct_geometry_candidate.md) · [候选库清单](../evidence/task_redesign_20261129/candidate-cohort-manifest.json)

## START、人体监督和 Root 5

Root 5 在 0.60–0.80 秒的因果稳定窗口通过通用锚点判定。从签名 Home 腕间轴与当前录制几何计算共同偏航和平移。4,804 个已映射拍的双腕间距与原始注册腕数据最大差为 $2.22\times10^{-16}$ m。原计划拍 4,844，原联合有效拍 4,831，原五帧候选 4,741。名义可用 4,618，3,248 拍实际通过，观测到 32,780 个物理子步，观测到穿透数为 0。154 个独立片段和 2,854 个五帧窗口均保留原分母与失效信息。物理失败中包括 18 个实际净空不足和 73 个关节限制。静态初筛有 1,175 个名义净空拒绝。 [Root 5 阶段回执](../evidence/task_redesign_20261129/root5-stage.json) · [完整五栏实测视频](../evidence/task_redesign_20261129/video/root5-direct-geometry-physical.mp4)

人体路径使用有名的 25 点原始节点、工程腕代理、固定掌系和签名模型的固定尺度。特征含骨段单位方向、弯曲角、归一化指尖位置、所有指对、捏合、开合及双腕相对 SE(3)。该路径独立接收人端数据，复用同一几何函数从机器人 FK 生成对应分量。Root 5 原始右拇食 ≤20 mm 有 187 拍，左／右拇中分别有 42／129 拍。低屈曲、高屈曲和宽开合分别按固定代理条件报告。逐指动作类型与快开合的完整任务覆盖仍需独立验证。工程腕代理的世界指尖误差可在签名仿真中比较，解剖腕掌外参保持 `UNKNOWN`。 [逐手、逐指和代理动作统计](../evidence/task_redesign_20261129/root5-geometry.json)

下表使用同一批 3,248 个完整执行拍。实测项以每个控制周期末的物理状态与该周期内保持的人体目标比较。括号内为 P50／P95／P99。世界误差中的毫米适用于工程坐标，局部指尖和开合使用固定尺度归一化。各列分位数各自计算。

| 分项 | 名义 FK 对人体 | 实测 FK 对人体 | 实测 FK 对下发参考 |
| --- | ---: | ---: | ---: |
| 每拍十指最大误差，mm | 73.20／81.70／104.16 | 74.66／92.05／129.62 | 5.04／26.05／45.82 |
| 腕位置，mm | 0.39／3.94／11.70 | 1.48／11.89／33.03 | 1.17／9.00／27.47 |
| 腕朝向，° | 0.16／5.74／17.77 | 0.91／10.88／23.49 | 0.74／6.04／7.40 |
| 骨段方向，° | 23.77／70.80／84.30 | 24.52／71.26／84.86 | 1.19／2.81／4.80 |
| 局部指尖，归一化 | 0.476／0.696／0.737 | 0.491／0.710／0.765 | 0.019／0.041／0.064 |
| 捏合向量，mm | 19.17／49.08／57.56 | 19.87／50.05／58.48 | 2.01／4.73／7.24 |
| 开合，归一化 | 0.043／0.158／0.203 | 0.048／0.173／0.222 | 0.007／0.027／0.045 |
| 双腕相对位置，mm | 0.81／19.90／48.87 | 4.39／42.58／113.54 | 3.43／29.26／54.16 |

掌内差距在名义重定向阶段已经出现。Servo 执行产生的腕部和世界坐标偏差可另外量化。先前 63.20 mm 的 FunctionalFit 对照仍按原目标身份释读。 [历史误差归因](ROOT5_LEGACY_START_INTENT_ERROR_ATTRIBUTION.md)

## 完整候选库和局部失败

Root 5 单独跑通后，使用已登记的其余五个 Train 母源验证同一实现。随后处理全部 24 个 Train 母源，再用同一冻结输入和实现处理 8 个 Validation 母源。复算了每个根的候选／物理 manifest 哈希、同拍标识、实现和 Servo 签名、原五帧成员交集以及原始资产 split 交集。32 个根均有完整候选和筛查回执。

| 指标 | Train | Validation | 总计 |
| --- | ---: | ---: | ---: |
| 母源／分区 | 24／228 | 8／80 | 32／308 |
| 原计划拍 | 86,338 | 30,275 | 116,613 |
| 原联合有效拍 | 85,382 | 29,150 | 114,532 |
| 原五帧候选 | 82,559 | 28,237 | 110,796 |
| 名义可用拍 | 71,315 | 24,570 | 95,885 |
| 实际采样资格拍 | 51,280 | 18,128 | 69,408 |
| 实际采样资格／原计划 | 59.39% | 59.88% | 59.52% |
| 执行的 2 ms 物理子步 | 516,473 | 182,010 | 698,483 |
| 执行合格连续段 | 2,140 | 503 | 2,643 |
| 连续五拍全目标且属于原五帧候选 | 45,775 | 16,624 | 62,399 |
| 上行／各 split 原五帧候选 | 55.45% | 58.87% | 56.32% |

拒绝台账的主项为 23,707 个名义关节姿态净空不足、17,439 个名义参考不可用、2,081 个 HMB 输入失效、1,208 个 START 尚不可用、1,170 个命令步幅超限、1,200 个实际关节限制和 400 个实际采样净空不足。两组实际子步观测到的接触与穿透均为 0。完整库包含所有拒绝行、尝试子步、可恢复边界、原始目标及独立采样侧车。离散全身几何筛查适用于受测的物理采样点。正式连续证明和硬件资格须另行取得。 [Train 回执](../evidence/task_redesign_20261129/train-stage.json) · [Validation 回执](../evidence/task_redesign_20261129/validation-stage.json) · [Pilot 回执](../evidence/task_redesign_20261129/pilot-stage.json)

## 实际任务和学习验证

Actor 实际输入为 5 × 5,339 维，一次输出 54 维。名义、反馈、人体特征及有效性均在同一版本接口，复位点清除上一段观察与速度。其中一条独立 Train 根用来拟合，另一条原 Train 根用于留出推理。选择与筛查相同的复位点，验证名义关节、零初速度及 Servo 身份。实际 Reward 使用执行后 FK，包含腕部与相对腕、骨段方向、屈曲、归一化地标、指对、对捏和开合等分量。

新任务的真实 Root 5 片段中，B0 与零输出 B54 在 12 拍动态和 12 拍静态保持配对的下发、Servo、状态及奖励逐值相同。NaN 手部动作触发原安全动作负控并获得零奖励。另对签名原生环境实际完成 54 轴正负方向物理脉冲。CPU/Warp 在 15 个同条件的两世界自由响应试验中通过既有容差，最大关节状态差 2.742e-6 rad，最大指尖差约 0.00112 mm。4 个固定样本的有界静态探测发现 B40 和 B54 的独立合法改善见证。B14 在其中 2 个样本有改善。该探测提供局部空间内的见证，动态能力和泛化需闭环取证。 [残差测试与见证](../evidence/task_redesign_20261129/root5-residual-capacity.json) · [54 轴实际脉冲](../evidence/task_redesign_20261129/cpu-signed-pulses.json) · [CPU/Warp 对照](../evidence/task_redesign_20261129/cpu-warp-free-response.json)

| R04 实际检查 | CPU | RTX 5090 Warp |
| --- | ---: | ---: |
| 采样＋重载后实测区间 | 56 | 56 |
| 物理子步 | 560 | 560 |
| World Model／Actor／Critic optimizer step | 1／1／1 | 1／1／1 |
| 三类梯度范数 | 53.249／0.001278／7.143 | 63.438／0.001808／7.251 |
| 真实留出 8 步指尖最大误差 P95 | 38.24 mm | 37.65 mm |
| 留出 8 步恒位基线 P95 | 3.01 mm | 2.40 mm |
| 实际运行秒数 | 3.62 | 14.54 |
| Torch 峰值分配显存 | CPU | 560.6 MiB |

两个回执都验证了 Replay 中记录的真实施加控制、1／4／8 步、有限非零参数变化、checkpoint 和新鲜复位后的四拍闭环。对已保存 AdamW 首步状态只读复算，在 CPU 与 Warp 两侧，左臂 7、右臂 7、左手 20、右手 20 个输出轴均有有限非零梯度。留出抽样的原始时间和相同控制的预测轨迹已归档。单次更新后的 8 步误差大于恒位基线，World Model 只通过接口运行验证。 [CPU 参数更新](../evidence/task_redesign_20261129/smoke-cpu.json) · [Warp 参数更新](../evidence/task_redesign_20261129/smoke-warp.json) · [54 轴输出层梯度](../evidence/task_redesign_20261129/action-group-gradients.json) · [CPU 轨迹](../evidence/task_redesign_20261129/heldout-cpu.npz) · [Warp 轨迹](../evidence/task_redesign_20261129/heldout-warp.npz)

## 独立准入结论

正式训练保持 `PRETRAINING_BLOCKED`。原 85%／70% 的原分子、分母和阶段状态保留。候选名义可用率以原联合有效拍计为 Train 83.52%、Validation 84.29%。物理后的候选五帧交集为 55.45%／58.87%。这些候选指标提供缺口估计，正式资格继续依赖已登记的独立安全和覆盖证据。

1. 先解决正式参考和物理覆盖缺口。当前最大损失来自重复出现的名义净空不足和名义控制不可用。逐对净空的非有限返回负控、跨分区根级片段身份和名义后向速度掩码仍需补足后再冻结生产口径。学习烟测入口已单独校验 RSI 证据并在切片边界清零名义速度。
2. 按正式 V1-C0 使用足够且隔离的留出母源、真实探索和独立边界检查资格化 WM。小规模学习结果给出了反例级量化证据，当前 8 步预测能力需要改进。
3. 用户审核候选人体几何计量、覆盖语义和 DCR-012。正式学习预算、独立 Final Test、实时和真机另按原门禁执行。 [独立审核及未结项](S05_TASK_REDESIGN_AND_TRAINING_READINESS_INDEPENDENT_REVIEW.md)

## 复现和存储

Ubuntu 根目录为 `/home/ubuntu/dexgym_data/s0-5/campaign/S05-V1-20261127-490770e/runs/TASK-REDESIGN-DCR012-01`。其中 `{root5-r02,pilot-r02,train-r02,validation-r02}/attempts/<root>/reference` 保存每根原始分母上的名义和独立人体数组，旁边的 `physical` 保存实际执行及逐子步记录。原事件、多 GB 参考库、checkpoint 和完整运行目录保存在 Ubuntu。Git 保存候选模型配置、代码、逐根哈希、摘要、代表证据和视频。各阶段回执的 `steps[].command` 保存执行过的子命令和退出码。 [文件哈希](../evidence/task_redesign_20261129/evidence.sha256)

```bash
RUN=/home/ubuntu/dexgym_data/s0-5/campaign/S05-V1-20261127-490770e/runs/TASK-REDESIGN-DCR012-01
cd "$RUN/dexgym"
PY=/home/ubuntu/miniconda3/envs/manus_wuji_real/bin/python
MODEL="$PWD/source/dexgym/assets/marvin_wuji/hand2_2/generated/dual_arm_marvin.xml"
FIT="$RUN/root5-r02/attempts/b63bc72d2e8b2ee395e966f6"
HELD="$RUN/pilot-r02/attempts/1bc59d07cb650ee219d5adbf"
export PYTHONPATH="$PWD/source:$PWD/scripts/s0_5_campaign_teleop"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
"$PY" scripts/s0_5_campaign_teleop/audit_direct_rmb_candidate.py \
  --cohort "$RUN/cohort.json" --train "$RUN/train-r02/stage-receipt.json" \
  --validation "$RUN/validation-r02/stage-receipt.json" --out /tmp/s05-candidate-cohort-recheck.json
"$PY" -m dexgym.tasks.direct.wholebody_s05.v2.smoke --model "$MODEL" \
  --bank "$FIT/reference/manifest.json" --physical "$FIT/physical/manifest.json" \
  --bank "$HELD/reference/manifest.json" --physical "$HELD/physical/manifest.json" \
  --device cpu --output /tmp/s05-direct-smoke-cpu-recheck
```

Warp 重跑使用同一 Python 和签名 MuJoCo，仅将运行目录内的 `warp-module` 加到 `PYTHONPATH`，并使用 `--device cuda:0` 和独立输出位置。早期尝试因原始 Wuji 别名核验、SciPy 单测输入格式和整体 Warp overlay 改变 MuJoCo 版本而失败，随后分别修复、复验。最终 18 项 pytest 与 3 项原生单元回归通过。 [初次构建日志](../evidence/task_redesign_20261129/root5-initial-attempt.log) · [早期运行时拒绝](../evidence/task_redesign_20261129/warp-rejected-runtime.log) · [最终 pytest](../evidence/task_redesign_20261129/geometry-and-task-tests.log) · [原生单测](../evidence/task_redesign_20261129/native-unit-tests.log)
