# 第 5 根共享 START Reference 的 Intent 叠加和误差归因

**2026-11-29 · DIAGNOSTIC_ONLY · 名义 Reference 正运动学**

第 5 根新 Reference 的指尖误差主要来自独立 Intent 与 Wuji 名义手型在掌内的几何差距。双腕对齐后，每拍最大十指误差的 P95 仍为 **63.20 mm**。录制末尾的最大峰值还叠加了原生 Teleop 的右腕位置与姿态限速。 [Reference 生成报告](ROOT5_LEGACY_START_INTENT_REFERENCE.md) · [完整统计](../evidence/legacy_start_intent_overlay_root05/intent-overlay-audit.json)

## 叠加画面与计分范围

青色为独立 Intent，橙色为名义 Reference 指尖，红线连接同一根手指的两个指尖。右侧局部图将两套手型放到同一工程掌系。左侧机器人由保存的 54 维名义关节参考做 MuJoCo 正运动学，腕掌解剖外参保持 `UNKNOWN`。安全准入和 Servo 动态跟踪须通过独立闭环验证。 [完整 96.88 秒视频](../evidence/legacy_start_intent_overlay_root05/root5-reference-intent-overlay.mp4) · [视频核验](../evidence/legacy_start_intent_overlay_root05/ffprobe.json)

[2.08 秒开场](../evidence/legacy_start_intent_overlay_root05/frame-0104.png) · [21.76 秒手型偏差](../evidence/legacy_start_intent_overlay_root05/frame-1088.png) · [62.80 秒腕转向与手型偏差](../evidence/legacy_start_intent_overlay_root05/frame-3140.png) · [95.12 秒末尾峰值附近](../evidence/legacy_start_intent_overlay_root05/frame-4756.png)

从提交 `9f4d9e63500d4586a1dfc68a596c5c0c13911199` 的完整 Reference 试验复用数据、START 和 MuJoCo 资产。固定母源为 `capture:b63bc72d2e8b2ee395e966f6`。原始 50 Hz 时间轴保留 4,844 个计划拍，40 个 START 前拍保留空目标。4,804 个可配对拍含 4,692 个名义可用拍、106 个输入保持拍和 6 个臂部保持或回退拍。视频以 25 fps 显示每两个记录拍中的第一个，统计使用原 50 Hz 样本。 [输入回执](../evidence/legacy_start_intent_root05/full_recording/receipt.json)

## 逐指误差拆解

设同拍工程腕 TCP 为参考的 $(R_f,p_f)$ 和目标的 $(R_t,p_t)$。将参考指尖 $x_f$ 表示在参考腕系中，得到 $l_f=R_f^\top(x_f-p_f)$。把同一个参考手型放到目标腕上，得到 $\hat{x}_f=p_t+R_tl_f$。对独立指尖目标 $x_t$，

$$
x_f-x_t=(p_f-p_t)+(R_f-R_t)l_f+(\hat{x}_f-x_t).
$$

三项依次是腕平移、腕旋转和掌内手型差。逐拍验证向量恒等式、掌系与 TCP 系下局部误差的等价性，以及重新计算的指尖误差与原账本一致。表内先按拍统计十指最大值，再对每一列分别取 P95。三列的 P95 取自各自的分布。

| 指标 | 4,692 名义可用拍 P95 | 4,804 配对拍 P95 |
| --- | ---: | ---: |
| 世界指尖差 | 64.61 mm | 64.63 mm |
| 对齐腕部后保留的局部指尖差 | 63.20 mm | 63.18 mm |
| 腕平移造成的指尖偏移 | 0.0071 mm | 0.0071 mm |
| 腕旋转造成的指尖偏移 | 11.51 mm | 11.70 mm |

在误差最高的 235 个名义可用拍，对每拍最差指尖沿其实际误差方向计算带符号的贡献，平均得到腕平移 **3.74 mm**、腕旋转 **12.32 mm**、局部手型 **58.13 mm**，合计 **74.19 mm**。右食指在其中 83 拍为最差指尖，左小指为 43 拍，右小指为 33 拍。 [按手、按指及尾部统计](../evidence/legacy_start_intent_overlay_root05/intent-overlay-audit.json)

## 手型差与对捏保真

**21.78 秒**，右腕位置差约 0.001 mm，右食指世界差为 78.11 mm，腕姿对齐后仍为 78.11 mm。将该拍原始 MANUS 的十对指尖相对向量旋转到工程掌系后，形态目标与原始向量的 P95 差为 23.92 mm，Wuji 名义手型与原始向量的 P95 差为 45.15 mm。两者使用相同的十个指尖对。该拍同时显示形态适配和名义重定向的偏差，量化结果适用于这段运动和当前模型。 [邻近视频帧](../evidence/legacy_start_intent_overlay_root05/frame-1088.png)

下表在 4,692 个名义可用拍中，按原始 MANUS 指尖间距 ≤20 mm 选择各自的近捏合子集。表中的向量误差同拍配对，包含距离和方向。20 mm 是评分指尖间距条件，接触资格需要另行验证。

| 手与指对 | 原始近捏合拍 | 目标仍 ≤20 mm | Reference 仍 ≤20 mm | 人体到形态目标向量误差 P95 | 形态目标到 Reference 向量误差 P95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 左手拇食 | 195 | 195 | 188 | 0.49 mm | 8.31 mm |
| 左手拇中 | 44 | 44 | 41 | 0.30 mm | 11.66 mm |
| 右手拇食 | 186 | 186 | 179 | 0.56 mm | 11.28 mm |
| 右手拇中 | 128 | 128 | 125 | 0.26 mm | 9.87 mm |

旧手部归档与本次名义手部关节参考的有限共同样本逐轴最大差为 0 rad。当前形态目标根据原始人体功能几何单独拟合，量化差异涉及名义 Wuji 手型、形态适配和两者的目标语义。 [原 Reference 回执](../evidence/legacy_start_intent_root05/full_recording/receipt.json) · [近捏合统计](../evidence/legacy_start_intent_overlay_root05/intent-overlay-audit.json)

## 末尾右腕峰值

**95.14 秒**（源行 4757），右中指世界差为 **149.60 mm**，掌内形状差为 **44.95 mm**。右腕距原目标 **52.64 mm、24.72°**。沿用同一原生 Marvin 适配器、START 热身和 250 Hz 步进，14 个臂关节在全部重放拍上与原账本最大差为 **0 rad**。

在该拍，原目标与实际送入 Marvin 的目标相差 **52.64 mm、24.72°**，实际请求至 Marvin FK 的位置残差约为 **0.000031 mm**。原生 Teleop 先按每个控制周期的 TCP 平移和旋转预算确定 `step_target`，该拍的 IK 请求使用限速后目标。工作空间投影处于未触发状态。在 JSON 中，`rate_limited` 是原生结果另行记录的标志，该拍的 TCP 限速由目标各阶段的姿态差和控制器代码共同确认。 [原生腕部追踪](../evidence/legacy_start_intent_overlay_root05/wrist-spike-attribution.json)

## 复现与证据身份

输入账本 SHA-256 为 `f4b515d4e84bec3b0bd3a21dac22edb78bb04f0d393a92da13a33fd195ce57a3`。MuJoCo 模型 XML SHA-256 为 `be69f387f5bc25c8011a992a88ac2c2449c2c0419e09318b740fcdcd1402871d`，同时核对原模型回执所列 include 和网格资产。视频 SHA-256 为 `5238aa67c69d4c0fd294fbdd28456f22d2faf4b1d5d803d8bb4875c38740a38d`。 [证据 SHA-256 清单](../evidence/legacy_start_intent_overlay_root05/evidence.sha256) · [实际渲染日志](../evidence/legacy_start_intent_overlay_root05/run.log)

从 Ubuntu 仓库根目录执行以下命令，输出目录使用新路径。完整逐拍账本留在 Ubuntu 的输入目录。脚本和证据目录中的分析产物仅用于这条录制的名义参考诊断。

```bash
CAMP=/home/ubuntu/dexgym_data/s0-5/campaign/S05-V1-20261127-490770e
INPUT="$CAMP/runs/PRETRAINING-READINESS-01/LEGACY-START-INTENT-FULL-01"
MODEL=/home/ubuntu/teleop_ws/src/whole_body_mujoco_driver/model/dual_arm_marvin.xml
PY=/home/ubuntu/miniconda3/envs/manus_wuji_real/bin/python
OUT=/tmp/s05-root5-intent-overlay-recheck
export PYTHONPATH="$PWD/source:$PWD/scripts/s0_5_campaign_teleop"
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl EGL_PLATFORM=surfaceless \
  LIBGL_ALWAYS_SOFTWARE=1 LP_NUM_THREADS=2 CUDA_VISIBLE_DEVICES= \
  "$PY" scripts/s0_5_campaign_teleop/analyze_legacy_start_intent_overlay.py \
  --input "$INPUT" --model "$MODEL" \
  --model-receipt docs/s0-5/campaign/evidence/dcr009-stage-two/model_frame_receipt.json \
  --out "$OUT" --render
OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES= \
  "$PY" scripts/s0_5_campaign_teleop/audit_legacy_start_wrist_spike.py "$INPUT" "$OUT"
```

[叠加与误差分解脚本](../../../scripts/s0_5_campaign_teleop/analyze_legacy_start_intent_overlay.py) · [右腕原生链路复算脚本](../../../scripts/s0_5_campaign_teleop/audit_legacy_start_wrist_spike.py)
