# S0-5 动态亚毫米接触诊断

在 [SDK 后手指微调候选](SDK_HAND_ZERO_PROJECTION_COHORT.md)上复用原始 32 个母源、308 个分区和 116,613 个计划拍。项目用户指定 MuJoCo 采样回放遇到小于 1 mm 的重叠时继续执行。本轮结果为 `DIAGNOSTIC_ONLY`。

## 判定

名义参考的静态门仍按 0 mm。实际执行的 500 Hz 子步允许带符号几何间隙大于 −1 mm。原始接触点深度照常归档，MuJoCo 照常计算接触力。若接触点报告的穿透达到 1 mm，独立调用同对外形的有符号距离查询，且整机采样几何检查仍需通过；距离达到 −1 mm 或查询无效时停止。两个先前超过 1 mm 的接触点读数在同对外形查询中约为 −0.0025 mm，分别复核为可继续。关节、步幅、速度、执行器条件和反馈检查保留。该规则的授权范围为隔离仿真和已采样子步。

## 结果

| 指标 | 原 0 mm 动态门 | 本轮 1 mm 动态门 |
|---|---:|---:|
| Train 完整执行，86,338 拍 | 57,326 | 68,258 |
| Validation 完整执行，30,275 拍 | 20,829 | 24,327 |
| 全部完整执行，116,613 拍 | 78,155 | 92,585 |
| 全部完整执行率 | 67.02% | 79.40% |
| 接触停机拍 | 14,960 | 9 |
| 原始五帧候选与成功历史的交集 | 68,131 | 85,277 |

旧运行中触发停止的 14,960 个子步，在原始姿态上复算都低于本轮截止线。重新积分后，其中 **14,472 拍**完成十个子步，**284 拍**因关节或耦合条件停止，**197 拍**因命令步幅停止，**7 拍**在演化出的新状态再次触发接触停机。全量 1 mm 回放共有 **9 拍**触发接触停机。已完整执行拍的下发命令与输入的微调候选逐值一致，保留原始拍号。

第 5 根完整执行从 **4,021 / 4,844** 增至 **4,377 / 4,844**。原来 362 个接触停止拍中，356 拍完整执行，其余 6 拍来自步幅或关节限制。包含两处旧读数差异的 Train 18 完整执行从 **2,207 / 3,904** 增至 **3,000 / 3,904**，该母源新回放的接触停机为 0。

## 证据与复现

使用基线提交 `7d8fe59b84aa4c6000d81b6716decd5e85deebb7` 的签名候选参考。Ubuntu 证据目录为 `/home/ubuntu/dexgym_data/s0-5/campaign/S05-V1-20261127-490770e/runs/SDK-HAND-DYNAMIC-1MM-20261129-01`。两根实测先导复验、三项已有因果测试和动态截止线正负控均通过。全量逐拍复核匹配源参考、旧回放和新回放 SHA，核对已完成拍的十个实测子步、实际几何间隙及下发命令。

首次回放摘要对“原接触停机拍转为完整执行”重复累计了同一计数。发布实现已修正，表中数字来自原始逐拍状态的独立复算。已保存的 MuJoCo 回放证据和原始回执保留原样。

```bash
RUN=/home/ubuntu/dexgym_data/s0-5/campaign/S05-V1-20261127-490770e/runs/SDK-HAND-DYNAMIC-1MM-20261129-01
PARENT=/home/ubuntu/dexgym_data/s0-5/campaign/S05-V1-20261127-490770e/runs/SDK-HAND-ZERO-20261129-01
PY=/home/ubuntu/miniconda3/envs/manus_wuji_real/bin/python
cd "$RUN/dexgym"
export PYTHONPATH="$PWD/source:$PWD/scripts/s0_5_campaign_teleop"
"$PY" scripts/s0_5_campaign_teleop/screen_rmb_submillimeter.py \
  --cohort "$PARENT/full/cohort-manifest.json" \
  --model "$PWD/source/dexgym/assets/marvin_wuji/hand2_2/generated/dual_arm_marvin.xml" \
  --model-receipt "$PWD/docs/s0-5/campaign/evidence/dcr009-stage-two/model_frame_receipt.json" \
  --workers 10 --out "$RUN/reproduction"
```

[逐拍复算汇总](../evidence/sdk_hand_dynamic_1mm_20261129/verified-1mm-summary.json) ·
[复算脚本及证据哈希](../evidence/sdk_hand_dynamic_1mm_20261129/evidence.sha256) ·
[采样回放入口](../../../scripts/s0_5_campaign_teleop/screen_rmb_submillimeter.py)
