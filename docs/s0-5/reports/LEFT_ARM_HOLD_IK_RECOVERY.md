# S0-5 原 START、5° 余量及左臂 HOLD 离线换解

本轮保存原始 START 映射、腕目标、录包、Train／Validation 划分和全部原始分母。采样 MuJoCo 使用签名机器人模型、50 Hz 控制拍和每拍 10 个 500 Hz 物理子步。两臂原生关节余量为 5°，硬关节限位和耦合约束保持原配置。结果为 `DIAGNOSTIC_ONLY`，本轮未启动训练。

## 32 个母源的基础回放

先用 5° 余量重生全部名义参考，再对原 START 映射后的原生 TCP 目标执行 Marvin SDK 臂展检查。检查使用对应腕部朝向下的腕中心几何。任一侧超出各自外界的拍保留在原分母与失败账本，候选执行须满足双侧均有证据且在外界内。共观测到 3,031 拍超臂展，其中 4 拍同时输入无效，按原主因优先级计为输入无效。其余 3,027 拍以超臂展为主因。

| 指标 | Train | Validation | 合计 |
|---|---:|---:|---:|
| 原始母源 | 24 | 8 | 32 |
| 原始计划拍 | 86,338 | 30,275 | 116,613 |
| 原 START、5° 完整执行 | 68,577 | 24,539 | 93,116 |
| 完整执行率 | 79.43% | 81.05% | 79.85% |

保留原始 308 个分区、114,532 个联合有效拍和 110,796 个五帧候选。基础回放完整执行的 93,116 拍，比前一版亚毫米采样回放增加 531 拍。数据按原采样静态 0 mm、实际子步有符号间隙严格大于 −1 mm 的诊断规则执行，原生步幅与反馈约束继续生效。 [基础回放汇总](../evidence/left_ik_recovery_20261130/start-original-margin5/coverage-summary.json) · [32 根明细](../evidence/left_ik_recovery_20261130/start-original-margin5/root-coverage.csv)

## 左臂 HOLD 根因

全量基础回放中，有 22 个母源共 **11,163 拍**只出现左臂 HOLD，其余三组有有效名义输出。

| 原生拒绝原因 | 拍数 | 细节 |
|---|---:|---|
| Marvin IK 内部报告最终解越界 | 6,686 | 原生返回未提供具体超限轴 |
| 原生 5° 关节余量保护 | 4,439 | J7 2,342 拍，J6 1,422 拍，J4 675 拍 |
| HOLD 未附明确拒绝原因 | 38 | 保留未归因 |

相同原腕位置和朝向的 3° SDK 解支扫描找到 **2,241 拍满足 5° 余量及模型耦合的静态解**。另有 958 拍找到了仅满足硬限位与耦合的解，7,964 拍在有限扫描中未找到满足硬限位与耦合的完整位姿解。一个无完整位姿解的代表区间抽查五个时刻，五个时刻均找到同一位置的见证，保留原朝向的有限搜索均无合格解。

配对 MuJoCo 窗口 B 采用 `capture:a34b6b9544d8f84e440282be` 的 51.00–52.48 秒。两路从同一前置实际状态起跑，右臂与双手下发保持一致。左臂原生 HOLD 跟上 31/75 拍，换解后跟上 75/75 拍，新增 44 拍。左腕位置误差 P95 从 10.52 mm 降到 4.13 mm。其他有静态替代解的窗口仍可触发共用手部指令步幅保护。 [母源与失败轴统计](../evidence/left_ik_recovery_20261130/left-hold/left-hold-by-root.csv) · [逐拍审计](../evidence/left_ik_recovery_20261130/left-hold/left-hold-tick-ledger.csv.gz) · [五段并排实测视频](../evidence/left_ik_recovery_20261130/left-hold/left-arm-hold-compare.mp4) · [配对实测回执](../evidence/left_ik_recovery_20261130/left-hold/left-hold-summary.json)

## 离线换解回放

离线入口只在原生左臂 HOLD、右臂与双手均有效，且该拍属于冻结的同位姿合法解集合时启用替代解。每拍保留原 TCP 目标，优先选择距离上一条合法命令最近的分支。无法一步到位时按既有步幅限速接近。若前一拍没有可接续的安全状态，该拍留在失败账本。换解拍沿用实际回放状态，其他拍命令照旧。

2,241 个可尝试拍位于 19 个母源的 58 个连续片段。回放包含这些片段上的 15,234 个原始时钟拍。实际恢复要求 10 个子步全部完成，且左腕位置误差 ≤10 mm、朝向误差 ≤5°。换解后的邻接正常拍一并计入比较。

| 指标 | Train | Validation | 合计 |
|---|---:|---:|---:|
| 本轮可尝试换解拍 | 1,496 | 745 | 2,241 |
| 可尝试拍中完成全部物理子步 | 437 | 214 | 651 |
| 可尝试拍中实际跟踪恢复 | 374 | 149 | 523 |
| 重跑后全量物理完成拍 | 68,998 | 24,749 | 93,747 |
| 重跑后全量候选可用拍 | 68,935 | 24,684 | 93,619 |
| 原五帧候选中连续可用 | 63,057 | 23,300 | 86,357 |

全量物理完成率从 **79.85%** 升到 **80.39%**，净增 631 拍。全量候选可用率升到 **80.28%**，净增 503 拍。523 个恢复拍之外，4 个邻接正常拍恢复，24 个邻接正常拍在接回原生命令时触发步幅保护。五帧原候选覆盖为 86,357/110,796（77.94%）。

| 1,718 个未恢复的换解拍主因 | 拍数 |
|---|---:|
| 缺少连续安全起点 | 1,579 |
| 完成全部子步但未达到腕跟踪门槛 | 128 |
| 右臂或手部命令步幅超限 | 9 |
| 替代命令的静态净空检查失败 | 1 |
| MuJoCo 实际关节约束触发 | 1 |

1,579 个缺少连续起点的拍中，940 拍的中断可追溯到前面一个未获换解资格的左臂 HOLD。128 个完成物理子步但未跟上的拍中，106 拍仍在限速接近替代解。原生有效区间外的中断和失败留在原时轴及统计分母。

## 全量候选未入选拍

| 主因 | 拍数 |
|---|---:|
| 名义 54 DoF 指令不齐 | 13,190 |
| 任一腕目标超出臂展 | 3,027 |
| 输入无效 | 2,081 |
| 实际关节或耦合约束 | 1,614 |
| 单拍命令步幅保护 | 1,604 |
| START 未就绪 | 1,208 |
| 换解后腕跟踪未达门槛 | 128 |
| 手部微调无合格解 | 102 |
| 腕臂展证据缺失 | 29 |
| MuJoCo 接触保护 | 10 |
| MuJoCo 速度保护 | 1 |
| **合计** | **22,994** |

[覆盖与失败汇总](../evidence/left_ik_recovery_20261130/recovery/recovery-summary.json) · [按母源统计](../evidence/left_ik_recovery_20261130/recovery/root-recovery-coverage.csv) · [2,241 拍结果](../evidence/left_ik_recovery_20261130/recovery/eligible-outcomes.csv) · [独立复算回执](../evidence/left_ik_recovery_20261130/recovery/independent-recount.json) · [候选索引清单](../evidence/left_ik_recovery_20261130/recovery/candidate-overlay-manifest.json)

## 复现与证据

运行基线为 `8c27cbba39c13c87f7ffeeefa42005f606aa91fc`。主入口源码 SHA-256 为 `7ddee547b5adc1ba9af38a41a8e8bac217349813527ebbbd6596db494c1e35a9`。候选索引清单 SHA-256 为 `7e1e66f49cc959aa354ee28dff1fe51afb144ebcdcb5bb464bdf252290687e3b`。

Ubuntu 运行目录保留签名 SDK 与模型、原始参考、全量子步输出及所有未运行和失败拍。候选清单对 19 个受影响母源引用已复算的物理记录，另外 13 个母源引用原归档，物理状态和候选索引按原拍身份连接。Git 归档实际运行源码、回执、逐拍决策与代表性视频。[SHA-256 清单](../evidence/left_ik_recovery_20261130/evidence.sha256) · [离线换解入口](../../../scripts/s0_5_campaign_teleop/screen_rmb_left_ik_recovery.py) · [诊断与复核源码](../../../scripts/s0_5_campaign_teleop/diagnostic_left_ik_20261130/)

在 Ubuntu 已有签名运行目录旁选一个新的输出目录。先由同位姿见证重建片段计划，再执行离线回放和只读复算。

```bash
RUNS=/home/ubuntu/dexgym_data/s0-5/campaign/S05-V1-20261127-490770e/runs
SOURCE="$RUNS/START-ORIGINAL-MARGIN5-REACH-20261129-01"
HOLD="$SOURCE/left-arm-hold-audit-01"
ASSETS="$RUNS/SDK-HAND-DYNAMIC-1MM-20261129-01"
PROBE="$ASSETS/validation28-ik-branch-01"
OUT="$RUNS/LEFT-HOLD-IK-RECOVERY-REPRODUCTION"
PY=/home/ubuntu/miniconda3/envs/manus_wuji_real/bin/python
SCRIPTS="$PWD/scripts/s0_5_campaign_teleop"
EVIDENCE_CODE="$SCRIPTS/diagnostic_left_ik_20261130"
export PYTHONPATH="$PWD/source:$SCRIPTS:$EVIDENCE_CODE:$SOURCE:$HOLD:$PROBE"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=

"$PY" "$EVIDENCE_CODE/plan_recovery.py" "$HOLD" "$SOURCE" "$OUT"
cp "$SCRIPTS/screen_rmb_left_ik_recovery.py" "$OUT/screen_rmb_left_ik_recovery.py"
"$PY" -u "$OUT/screen_rmb_left_ik_recovery.py" \
  --cohort "$SOURCE/cohort-manifest.json" --assets "$ASSETS/dexgym" \
  --probe "$PROBE" --witness "$HOLD" --out "$OUT" --workers 8
PYTHONPATH="$OUT:$PYTHONPATH" "$PY" "$EVIDENCE_CODE/recount_recovery.py" "$OUT" "$SOURCE"
```
