# 第 5 根旧参考链路的共享 START 与独立人体目标试验

**2026-11-29 · DIAGNOSTIC_ONLY · 名义 Reference**

基于 DexGym `s0-5` 的 `918437d277cd0aa29554e4176d72d3d05ff541dd` 和 Teleop 仿真分支 `6d0b0b5b2601618f1b0052d93ef2403eea9b064a`。固定母源 `capture:b63bc72d2e8b2ee395e966f6`，旧档案 ID 为 `18e74d55f7a665ed-b811820d75b53465`。先生成 0.80–7.20 秒的单段样例，再沿用同一 START 和处理规则生成整条 96.88 秒的四栏对照。 [实现](../../../scripts/s0_5_campaign_teleop/preview_legacy_start_intent.py) · [整段视频](../evidence/legacy_start_intent_root05/full_recording/s05-reference-upgrade.mp4) · [6.40 秒样例](../evidence/legacy_start_intent_root05/segment/s05-reference-upgrade.mp4)

## 共享 START 和名义动作

旧档案的锚点索引为 2。本次选用录包索引 40（0.80 秒）作为共享 START，无论渲染短片还是完整录制都固定该锚点。使用当前已核验的仿真轴约定，公共偏航 −85.681557° 将人体左右腕的水平连线对齐到机器人 Home 的左右腕连线。平移将两腕共同中点对齐 Home。以列向量记法，对左右腕始终施加同一个变换

$$
R=R_z(\psi)R_{W\leftarrow OpenVR},\qquad
t=m_{home}-R m_{human,start},\qquad
T=
\begin{bmatrix}R&t\\0&1\end{bmatrix}.
$$

每拍核对 $(T T_L)^{-1}(T T_R)=T_L^{-1}T_R$。START 腕间距映射前后均为 **564.7318 mm**，中点对齐误差约为 $1.15\times10^{-16}$ m。配对腕目标以固定工程附件变换换算为 Marvin TCP。该转换使用历史工程腕系，解剖腕掌外参仍为 `UNKNOWN`。

Wuji 手部沿用旧 `run_hand_sdk`，同一 C API 库逐侧处理各 11,621 条原始消息，使用原有 ±15° 预旋转和滤波，再按旧规则对齐到 50 Hz。两侧无 SDK 调用异常。有限共同样本中，与归档手部关节参考的最大绝对差为 0 rad。新臂部使用同一原生 Marvin Teleop 内核的显式目标入口，50 Hz 腕目标逐拍保持并以 250 Hz 迭代。旧外层 START 映射及插值滤波行为需独立比较，当前沿用旧档案时间栅格，不能据此授予在线因果资格。 [旧 Wuji 与 Marvin 处理入口](../../../source/dexgym/tasks/direct/wholebody_s0/retarget.py) · [整根回执](../evidence/legacy_start_intent_root05/full_recording/receipt.json)

## 独立 Human Intent

独立目标从 MANUS 语义节点和 Tracker 腕部信号构造。人体原始手型和功能向量单独保存。形态目标在机器人 Home 掌系内逐手做静态拟合，使用机器人连杆、关节范围、手指方向和指尖相对向量，再放到共享映射后的腕部。输出包含目标腕姿态、掌内骨架、世界十指尖点、捏合向量、跨手指尖向量和开合描述。名义 Wuji 输出不参与拟合。过程不求解整身动态可行轨迹，静态拟合没有授予碰撞或执行资格。

短片内，原始左／右手拇食距离不超过 20 mm 的 50／64 拍，在形态适配目标中仍全部满足该描述门。距离变化的中位绝对值为 0.10／0.13 mm。其间新名义参考的拇食向量误差中位数分别为 4.44／1.70 mm。此处 20 mm 衡量得分指尖的间距，功能接触需单独取证。 [短片回执](../evidence/legacy_start_intent_root05/segment/receipt.json)

## 整根统计与视频

| 指标 | 结果 |
|---|---:|
| 原档案计划拍，50 Hz | 4,844 |
| START 前 | 40 |
| 名义可用 | 4,692 |
| 输入缺失或部分保持 | 106 |
| 原生保持或回退 | 6 |
| 具有独立意图目标 | 4,804 |
| 旧／新 FK 同目标可配对拍 | 4,698 |
| 视频 | 2,422 帧，25 fps，96.88 秒 |

| 对同一新 Human Intent 目标的名义误差 | 旧 Reference | 新 Reference |
|---|---:|---:|
| 双腕位置 P95，左／右（mm） | 108.16／70.51 | 0.0063／0.0047 |
| 双腕姿态 P95，左／右（°） | 24.00／35.68 | 1.51／4.37 |
| 每拍十指最大误差 P95（mm） | 161.35 | 64.60 |

旧参考使用历史腕部目标。本表比较它与新目标的几何差距，S0-4 当年的实际物理成绩应按其原评分协议阅读。两列机器人画面都由关节参考做 MuJoCo FK。整段保留 START 前、缺测、保持和回退。整段与已交付短片的重合 320 拍中，新 `q_nominal[54]` 的最大逐轴差为 **0 rad**。可视化不计入正式 85%／70% 资格；未进行策略训练或硬件操作。 [整段回执](../evidence/legacy_start_intent_root05/full_recording/receipt.json) · [媒体核验](../evidence/legacy_start_intent_root05/full_recording/ffprobe.json) · [先前训练准入报告](S05_PRETRAINING_READINESS_FINAL.md)

## 复现

在具备原始档案、原生 Marvin／Wuji 资产和 MuJoCo 的 Ubuntu 环境下，从仓库根目录运行以下命令。短片省略 `--full-recording` 并使用新输出目录。

```bash
CAMP=/home/ubuntu/dexgym_data/s0-5/campaign/S05-V1-20261127-490770e
TELEOP=/home/ubuntu/dexgym_worktrees/teleop-sim0-study
SOURCE=/home/ubuntu/dexgym/data/processed/wholebody_s0/2026-11-12/episodes/18e74d55f7a665ed-b811820d75b53465
PY=/home/ubuntu/miniconda3/envs/manus_wuji_real/bin/python
BRIDGE=/dev/shm/s05-resume-490770e/teleop-native-02/obj/libs05_teleop.so
MODEL=/home/ubuntu/teleop_ws/src/whole_body_mujoco_driver/model/dual_arm_marvin.xml
FRAMES="$CAMP/runs/HOME-ANCHORED-DIAGNOSTIC-DCR009-01/plan/diagnostic_runtime_frames.txt"
VENDOR="$CAMP/runs/TELEOP-PARITY-ROOT05-01/vendor"
PYTHONPATH="$PWD/source:$PWD/scripts/s0_5_campaign_teleop:$VENDOR" \
  OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  MUJOCO_GL=egl EGL_PLATFORM=surfaceless LIBGL_ALWAYS_SOFTWARE=1 LP_NUM_THREADS=2 \
  CUDA_VISIBLE_DEVICES= "$PY" scripts/s0_5_campaign_teleop/preview_legacy_start_intent.py \
  --source "$SOURCE" --model "$MODEL" \
  --model-receipt docs/s0-5/campaign/evidence/dcr009-stage-two/model_frame_receipt.json \
  --frames "$FRAMES" --teleop "$TELEOP" --bridge "$BRIDGE" \
  --marvin-config "$TELEOP/third_party/marvin_kinematics/config/ccs_m6_40.MvKDCfg" \
  --wuji "$TELEOP/third_party/wuji_c_api/lib/libwuji_sdk_c.so" \
  --out /tmp/s05-legacy-start-intent-recheck --full-recording
```

完整逐拍账本、运行命令和源资产留在 Ubuntu。试验目录为 `$CAMP/runs/PRETRAINING-READINESS-01/LEGACY-START-INTENT-PREVIEW-01` 和 `$CAMP/runs/PRETRAINING-READINESS-01/LEGACY-START-INTENT-FULL-01`。整根账本 SHA-256 为 `f4b515d4e84bec3b0bd3a21dac22edb78bb04f0d393a92da13a33fd195ce57a3`。 [版本化文件的 SHA-256](../evidence/legacy_start_intent_root05/evidence.sha256)
