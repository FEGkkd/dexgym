# S0-5 SDK 后手指微调与全量 MuJoCo 回放

本轮覆盖原始 32 个母源、308 个分区、116,613 个计划拍。用同一签名模型和 0 mm 门槛对照原始 Wuji 名义参考与微调后的参考。微调修复 **20,302 / 20,404** 个静态重叠姿态，完整执行增加 **5,510** 拍。执行中仍有 **14,960** 拍发生实测穿透并被停止。

结果为 `DIAGNOSTIC_ONLY`。采样仿真使用 0 mm；历史覆盖门和正式控制契约仍按各自原始定义核验。没有学习更新或硬件执行。本报告中的“完整执行”表示一个 20 ms 控制拍完成全部 10 个真实 MuJoCo 子步，并通过对应采样条件。

## 实现与证据

- 用已有因果 50 Hz 名义库作为输入，保持 SDK 会话、原生滤波、Marvin IK、START、人体目标和时钟不变。只在保存的 Wuji 手指输出进入离线仿真名义参考前处理。父参考由路径与内容哈希锁定，逐拍保留原始和修订后的 54 轴命令。
- 最小化手指关节角修正量。按碰撞体依赖确定变量，先限每轴 3°，再限 5°。有限局部求解和固定种子的有界回退只使用当前姿态或同世代此前的修正。非负间隙且合法的姿态逐值保留。未找到候选的行保留失败原因。
- 候选序列按 float32 写盘后复算整机碰撞对与关节条件。带符号几何距离按 0 mm 判定。静态接触复核使用 1 nm 数值容差。双臂及其耦合、手指硬关节范围、控制拍步幅、实际速度和 Servo 条件保留。非有限几何查询按失败处理。
- 回放使用 50 Hz 命令和 500 Hz 物理子步。动态阶段实测负穿透触发停止。后续合法拍可以从记录在案的独立片段初态继续。所有失败和重置保留原始拍号。检查覆盖已采样物理状态。连续路径证明、真实机器人和正式训练资格仍须独立验收。

[候选库清单](../evidence/sdk_hand_zero_20261129/cohort-manifest.json) ·
[独立复算](../evidence/sdk_hand_zero_20261129/full-audit.json) ·
[投影实现](../../../scripts/s0_5_campaign_teleop/sdk_hand_zero_projection.py) ·
[全量执行入口](../../../scripts/s0_5_campaign_teleop/reprocess_sdk_hand_zero.py)

## 静态重处理

| 划分 | 原计划拍 | 原本无重叠 | 静态修复 | 仍未修复 | 无有效名义指令 |
|---|---:|---:|---:|---:|---:|
| Train，24 母源 | 86,338 | 55,548 | 15,705 | 62 | 15,023 |
| Validation，8 母源 | 30,275 | 19,933 | 4,597 | 40 | 5,705 |
| 合计 | 116,613 | 75,481 | 20,302 | 102 | 20,728 |

95,783 拍获得静态候选。修复拍的最大单轴偏移 P50/P95/最大值为 **0.98° / 3.00° / 5.00°**。每拍最大指尖位置变化 P50/P95/最大值为 **1.49 / 7.02 / 17.43 mm**。这些数字衡量相对原 Wuji 手型的变化。独立人体跟踪精度沿用独立目标另行计分。

## 实际执行

| 指标 | 历史原始参考 +0.5 mm | 本轮原始参考 0 mm | 本轮微调参考 0 mm |
|---|---:|---:|---:|
| Train 完整执行，分母 86,338 | 51,280 | 52,963 | 57,326 |
| Validation 完整执行，分母 30,275 | 18,128 | 19,682 | 20,829 |
| 全量完整执行，分母 116,613 | 69,408 | 72,645 | 78,155 |
| 完整执行率 | 59.52% | 62.30% | 67.02% |
| 动态穿透停止拍 | 0 | 344 | 14,960 |
| 关节或耦合限制停止拍 | 1,200 | 1,266 | 1,330 |
| 命令步幅拒绝拍 | 1,170 | 1,226 | 1,338 |

两组 0 mm 重放中，**72,603 拍**都完整执行，**5,552 拍**仅微调后完整执行，**42 拍**仅原始参考完整执行。完整执行净增 **5,510 拍**，即原始分母的 **4.73 个百分点**。用原始 110,796 个五帧候选作分母，原始 0 mm 与微调 0 mm 的已观察历史交集分别为 **65,588** 和 **68,131**，对应 **59.20%** 和 **61.49%**。完整执行和五帧交集均为仿真诊断口径。

微调后尝试物理执行 **94,445 拍**，其中 **14,960 拍**观察到穿透并停止。穿透深度 P50/P95/最大值为 **0.00140 / 0.00579 / 1.257 mm**。这解释了为什么静态修复率达到 **99.50%**，实际执行率只有 **67.02%**。接近接触边界的静态指令经过 Servo，仍可能在积分后的姿态产生负间隙。后续对照应优先定位穿透发生的子步、相邻手指和指令变化，再分析步幅与原名义不可用。

## 第 5 根

原始 **4,844 拍**完整留在时间轴上。**3,583 拍**原样保留，**1,035 拍**修复，**226 拍**缺少有效名义参考。

| 回放 | 完整执行拍 | 动态穿透停止 | 与原五帧候选的交集 |
|---|---:|---:|---:|
| 原始参考 0 mm | 3,400 | 1 | 3,012 |
| 微调参考 0 mm | 4,021 | 362 | 3,493 |

第 5 根视频时长 **96.88 秒**，四栏依次显示原始名义参考、原始实际回放、微调名义参考和微调后的实际回放。全量 **32 条视频**覆盖 **2,332.26 秒**源时间。第 5 根以 12.5 FPS 显示，其余以 6.25 FPS 显示。每个显示区间选取一条实际记录，优先显示有反馈的停止拍。原本没有执行的格子显示缺失状态，重置有单独标记。

[第 5 根视频](../evidence/sdk_hand_zero_20261129/root5.mp4) ·
[32 条视频哈希与源身份](../evidence/sdk_hand_zero_20261129/video-index.json)

## 复现与独立核验

基线提交为 `2e3f330c9aca101ce16700d133c867d489a9d4e8`。候选输入清单 SHA-256 为 `1d0666926ec14b1ac4ad55b065fbd3b12f624196a14a7d8984178cc02864eb4f`，签名 MJCF 为 `939b3651e2426e596eed482e70a68c2382720df1fd55b124aa5f0893b640e92d`。Ubuntu 使用 MuJoCo 3.13.0、SciPy 1.17.1。本轮运行目录为 `/home/ubuntu/dexgym_data/s0-5/campaign/S05-V1-20261127-490770e/runs/SDK-HAND-ZERO-20261129-01`。逐拍数组和全套视频分别位于 `full/` 和 `media/`，其中 `media/index.html` 是本地播放列表。

```bash
RUN=/home/ubuntu/dexgym_data/s0-5/campaign/S05-V1-20261127-490770e/runs/SDK-HAND-ZERO-20261129-01
PARENT=/home/ubuntu/dexgym_data/s0-5/campaign/S05-V1-20261127-490770e/runs/TASK-REDESIGN-DCR012-01
PY=/home/ubuntu/miniconda3/envs/manus_wuji_real/bin/python
cd "$RUN/dexgym"
export PYTHONPATH="$PWD/source" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
MODEL="$PWD/source/dexgym/assets/marvin_wuji/hand2_2/generated/dual_arm_marvin.xml"
RECEIPT="$PWD/docs/s0-5/campaign/evidence/dcr009-stage-two/model_frame_receipt.json"
SCRIPTS=scripts/s0_5_campaign_teleop
"$PY" "$SCRIPTS/reprocess_sdk_hand_zero.py" --cohort "$PARENT/export/candidate-cohort-manifest.json" \
  --model "$MODEL" --model-receipt "$RECEIPT" --workers 10 --raw-zero-all --out "$RUN/reproduction"
"$PY" "$SCRIPTS/audit_sdk_hand_zero.py" --cohort "$RUN/reproduction/cohort-manifest.json" \
  --out "$RUN/reproduction-audit.json"
MUJOCO_GL=egl "$PY" "$SCRIPTS/render_causal_rmb_cohort.py" --cohort "$RUN/reproduction/cohort-manifest.json" \
  --model "$MODEL" --model-receipt "$RECEIPT" --workers 5 --baseline-label 'Raw SDK 0 mm' \
  --out "$RUN/reproduction-media"
```

独立 Reviewer 核对了 32 个来源和 308 个分区与签名生产计划的一致性，并检查了 0 mm 诊断边界。依照审查结论，最终运行校验了模型资产回执、Servo 签名、关节步幅和父分区身份。两条新路线使用相同 0 mm 静态与动态采样门，五帧结果与原始候选掩码求交。独立账本检查逐分区验证了原始命令、双臂逐值一致、修正上限、缺失掩码及已完成拍的实测子步。全量回放、账本检查、32 条视频生成均成功退出。

[审计脚本](../../../scripts/s0_5_campaign_teleop/audit_sdk_hand_zero.py) ·
[运行回执与内容 SHA](../evidence/sdk_hand_zero_20261129/evidence.sha256)
