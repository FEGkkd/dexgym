# Cube1 V1-E.2

[实验结果与验收](02_results_and_acceptance.md) · [载荷和 Oracle 复算](01_wrench_oracle.md) · [产物及 SHA-256](evidence/artifact_index.json)

物理与任务沿用 V1-D 的 Cube1、Wuji 双手、1g、50 Hz 控制、500 Hz 求解和 R0 奖励。历史教师 1,572,864,000 条 PPO 转移和历史 WM 1,402,112 条物理控制成本各自记账。本轮保留历史状态监督，旧记录中的载荷通过未标注掩码进入训练。

## 方法

DynaMimic 在一个控制周期内预测多段支持链接触载荷，使用已知刚体动力学推进，再基于真实轨迹及载荷拟合模型。Cube1 的载荷以世界坐标表示，力矩以实际惯性质心为原点。网络预测左右手各自的合力和合力矩。已知重力、质量和惯量直接进入物体积分。解析双腕和学习型手指保留现有接口。双手的聚合载荷可由多点、多法向接触组成，因此使用实测载荷与无接触正则。 [DynaMimic §3](https://arxiv.org/html/2611.32944v1#S3)

每次控制保存 10 个实际子步的载荷、12 个接触区域、状态、时钟和有效掩码。Oracle 只在第一帧读真实状态，向后连续积分。未来实测载荷用于 Oracle 和监督。策略想象只调用从当前状态和实发控制预测的载荷。

| 模型 | 物体状态更新 | 载荷监督 |
|---|---|---|
| A | 92D Delta 和解析双腕 | 状态及成对状态 |
| B | 92D Delta 和解析双腕 | 双手分段载荷、状态及配对响应 |
| C0 | 预测载荷和刚体积分 | 双手分段载荷、冲量、状态及配对响应 |
| C1 | C0 和有上限的残差载荷 | C0 加残差正则 |

本次固定独立训练参考区间。开发集决定 Oracle 的载荷分辨率和模型选择。正式资格只使用锁定的模型和分开的物理来源。Level 1 按 20 ms 或 40 ms 的预测、真实动作响应、回报用途及指令梯度放行小批量策略学习。Level 2 另外保留完整四步资格和独立 Native 策略验证。

## 复现

以下命令在同一 DexGym 工作树运行。环境使用仓库现有的 Ubuntu `host.sh` 入口。使用 `<run>` 下的实际 `campaign_manifest.json` 查找测量时采用的版本、种子和参数。原始证据不包含 SSH 凭据。

```bash
MOD=dexgym.tasks.direct.bimanual_hoi_s0.supermimic.physics_informed
RUN=/path/to/v1e2_run
PREV=/path/to/v1e1_run
HISTORICAL_REPLAY=/path/to/v1e_initial_replay.pt
SEED_WM=models/bimanual_hoi_s0/cube1_v1e1_seed49_contact_wm.pt

bash scripts/supermimic/host.sh -m "$MOD.collect" oracle --device cuda:0 \
  --split development --manifest "$RUN/split.json" --prior-split "$PREV/contact_manifest.json" \
  --num-envs 32 --controls 64 --rounds 6 --debug --output "$RUN/oracle_development_warp"
bash scripts/supermimic/host.sh -m "$MOD.collect" oracle --device cpu \
  --split development --manifest "$RUN/split.json" --num-envs 12 --controls 54 --rounds 5 \
  --debug --output "$RUN/oracle_development_native"
bash scripts/supermimic/host.sh -m "$MOD.collect" continuous --split train \
  --manifest "$RUN/split.json" --num-envs 64 --controls 1024 --output "$RUN/d0_train"
bash scripts/supermimic/host.sh -m "$MOD.collect" paired --split train \
  --manifest "$RUN/split.json" --snapshot-receipt "$PREV/workspace_118.json" \
  --num-envs 64 --budget 34304 --output "$RUN/d0_train_pairs"
bash scripts/supermimic/host.sh -m "$MOD.collect" continuous --split development \
  --manifest "$RUN/split.json" --num-envs 32 --controls 384 --output "$RUN/d0_development"
bash scripts/supermimic/host.sh -m "$MOD.collect" paired --split development \
  --manifest "$RUN/split.json" --snapshot-receipt "$PREV/workspace_118.json" \
  --num-envs 48 --budget 19200 --output "$RUN/d0_development_pairs"

for VARIANT in a b c0 c1; do
  bash scripts/supermimic/host.sh -m "$MOD.train" --variant "$VARIANT" --updates 1000 \
    --checkpoint "$SEED_WM" --replay "$HISTORICAL_REPLAY" \
    --manifest "$RUN/split.json" --oracle "$RUN/oracle_development_warp/oracle.json" \
    --train-rollout "$RUN/d0_train/wrench_replay.pt" --train-pairs "$RUN/d0_train_pairs" \
    --development-rollout "$RUN/d0_development/wrench_replay.pt" \
    --development-pairs "$RUN/d0_development_pairs" --output "$RUN/fit1000_$VARIANT"
done
```

用 `train --resume ... --start-update ...` 继续指定候选。用 `qualify` 对锁定模型执行独立预测、动作响应和真实回报方向测试。用 `policy` 消费候选及匹配的资格回执。Level 0 时，`policy` 可对来自当前策略的真实轨迹预热 Critic。默认的 Actor 优化不使用 Critic bootstrap，恢复前需有单独的实际价值校准。

```bash
bash scripts/supermimic/host.sh -m "$MOD.collect" continuous --split train \
  --manifest "$RUN/split.json" --num-envs 128 --controls 1024 --episode-offset 700 \
  --proportions 0.35 0.30 0.30 0.05 \
  --focus-from "$RUN/d0_train/wrench_replay.pt" --output "$RUN/d1_targeted_train"
bash scripts/supermimic/host.sh -m "$MOD.collect" paired --split train \
  --manifest "$RUN/split.json" --snapshot-receipt "$PREV/workspace_118.json" \
  --num-envs 64 --budget 65536 --episode-offset 700 --output "$RUN/d1_targeted_train_pairs"
bash scripts/supermimic/host.sh -m "$MOD.collect" paired --split qualification \
  --manifest "$RUN/split.json" --snapshot-receipt "$PREV/workspace_118.json" \
  --num-envs 48 --budget 57600 --episode-offset 512 --output "$RUN/final_qualification_pairs"

FINAL_WM="$RUN/fit1500_b_focus/wm_00750.pt"
QUAL_ARGS=(--checkpoint "$SEED_WM" --candidate "$FINAL_WM" --replay "$HISTORICAL_REPLAY"
  --manifest "$RUN/split.json" --oracle "$RUN/oracle_development_warp/oracle.json"
  --protocol "$RUN/readiness_protocol.json" --development-pairs "$RUN/d0_development_pairs"
  --qualification-pairs "$RUN/final_qualification_pairs")
bash scripts/supermimic/host.sh -m "$MOD.qualify" "${QUAL_ARGS[@]}" \
  --formal --output "$RUN/final_readiness"
bash scripts/supermimic/host.sh -m "$MOD.policy" "${QUAL_ARGS[@]}" \
  --readiness "$RUN/final_readiness/readiness.json" \
  --train-rollout "$RUN/d1_targeted_train/wrench_replay.pt" \
  --train-pairs "$RUN/d0_train_pairs" "$RUN/d1_targeted_train_pairs" \
  --snapshot-receipt "$PREV/workspace_118.json" --run-native-at-level-zero \
  --output "$RUN/policy_final"
```

独立复算脚本 `independent_oracle_review.py` 可以从原始载荷复核符号、子步时序、逐区域归约、动量和递归误差。
