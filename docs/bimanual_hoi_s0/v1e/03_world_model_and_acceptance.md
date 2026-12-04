# Cube1 V1-E 物理证据与验收

**PARTIAL · MODEL_BASED_PIPELINE_EXECUTED**

Cube1 的真实 Warp Replay、共享 SuperMimic 的 WM 更新、1/4/8 步独立资格、真实动作响应、Native 复核和 RTX 5090 执行对照均已运行。当前阻塞是同一预测步长上的物体动力学和动作梯度。全部候选的正式 Actor 和 Critic 更新均为 0。

## 任务与采样

物理环境沿用 V1-D 的双 Wuji、69.73 g Cube1、500 Hz 求解和 50 Hz 控制。策略观察 757D，动作 52D。R0 奖励为 65% 物体、35% 手部，保留原有正则。观察和奖励使用参考轨迹，动力学模型只接收当前物理状态、64D 实际下发指令、前一腕部指令和固定物理参数。模型不接收目标物体位姿、参考游标或未来物理状态。

初始采集 499,712 条真实控制转移和 4,997,120 个求解子步。按 lane 和 episode 分训练、开发、资格集。匹配动作补采三轮分别执行 126,720、337,920 和 337,920 条真实控制转移，每次都使用与资格起点隔离的训练起点。最后候选的累计训练口径为 **1,302,272 条真实控制转移、13,022,720 个求解子步、4,060 次普通 Replay 更新、13,455,360 个监督位置和 92,160 次配对样本抽取**。资格探针、Native 回放和性能基准单列。样本抽取可重复，配对样本数不等于独立物理状态数。 [物理覆盖](evidence/seed49/hybrid_500k_seed49/coverage_initial.json) · [最后候选采样与时间](evidence/seed49/four_step_64_seed49/summary.json)

初始真实转移中，PPO、扰动 PPO、结构化和零残差分别约占 55.0%、38.9%、4.0%、2.1%。结构化和零残差的控制区间偏少，因为对应 episode 更早终止。数据保留了 1,370 次实际任务失败和 11,311 次超过 10 mm 的困难穿透。未观测到数值或求解溢出，也没有部分物理区间。 [分区及实际执行动作覆盖](evidence/seed49/hybrid_500k_seed49/coverage_initial.json)

混合模型使用同一个 134D 状态接口和解析双腕，网络学习 92D 手指、物体增量。真实 Warp 对照的腕位置 P95 约为 0.0016 mm。全状态和混合结构化模型使用同一几何，基于 10 个半隐式子步推导 0.55 的新速度权重。旋转按世界角速度在 SO(3) 左乘后再叠加学习残差。模型目标归一化与物理误差归一化分开。

## 独立预测与梯度

每格为物体位置 P95（mm）／姿态 P95（°）／机器人关键点 P95（mm）。固定要求依次为 2／2／2、5／5／4、10／10／8。有限差分以 Warp 重复运行的噪声为底线，覆盖 52 轴及 8 种多轴动作方向。方向一致率至少 80%、余弦中位数至少 0.7，并要求各被测物体响应有足够样本。

| 候选 | 1 步 | 4 步 | 8 步 |
| --- | --- | --- | --- |
| 1024 宽普通增量 | 3.27／3.86／7.60 | 5.76／7.99／8.27 | 6.19／9.67／7.89 |
| 1024 宽结构化增量 | 2.95／3.68／7.50 | 6.10／8.29／7.68 | 6.77／10.003／7.75 |
| 1024 宽混合结构化 | 3.07／3.62／5.70 | 5.95／8.15／7.04 | 6.76／10.031／6.88 |
| 1280 宽混合增量和关键点损失 | 2.65／3.29／4.11 | 4.29／6.46／5.32 | 5.28／7.63／5.75 |
| 24 个训练起点成对监督 | 2.89／3.68／4.33 | 5.10／7.15／6.44 | 5.70／9.71／6.65 |
| 64 个训练起点旋转定向监督 | 2.80／3.34／4.49 | 4.83／6.90／5.77 | 5.70／7.93／6.07 |
| 4 步定向训练，交付的 WM | 2.34／2.99／3.35 | 4.11／6.45／4.89 | 4.98／7.67／5.07 |

同数据、同宽度的结构化对照改善手指和关键点的部分误差，普通增量在 8 步物体姿态更准确，是该容量对照中唯一同时满足三项 8 步预测指标的模型。1280 宽的混合增量经过更长训练和额外监督，该结果同时包含训练预算和目标的变化。

[WM 训练及独立误差曲线](evidence/seed49/v1e_world_model_curves.png)

24 起点补采的 8 步平移方向通过，83.8%（31/37），余弦 0.780。同期旋转 55.8%（29/52），余弦 0.185。4 步定向候选的旋转方向通过，82.8%（24/29），余弦 0.808，同一候选的 4 步物体平移只有 13 个强响应，方向 76.9%（10/13），同时姿态和手部关键点预测超限。4 步定向候选的 8 步预测通过，但平移和旋转梯度方向为 72.2%（26/36）和 61.5%（32/52）。因此可用的预测能力和局部响应改善不足以支持 BPTT 的物理资格。静止组在固定资格采样中分母为 0。运行涵盖同一任务的新物理片段，对跨轨迹和跨物体泛化不下结论。 [独立分类和误差](evidence/seed49/four_step_64_seed49/initial_qualification.json) · [24 起点动作响应](evidence/seed49/paired_v2_24_seed49/initial_qualification.json) · [独立复算](evidence/seed49/review_four.json)

## 实际策略、复用与效率

PPO6000 和迁移后的 Actor 在 1g 的 Native MuJoCo 中均完成 640/640 个控制区间、12.8 秒。位置／姿态 RMSE 为 13.77 mm／8.54°，P95 为 24.18 mm／16.12°。窗口达标率为 1 秒 4/6、3 秒 5/6。独立复算得到左手 6,200/6,400、右手 2,190/6,400、双手 2,136/6,400 个受力子步。最大手物穿透 13.87 mm，自碰撞 3.92 mm，双手交叉穿透 0 mm。整段确定性回放中，限幅后动作饱和 48.50%，原始均值超界 70.53%。V1-D 的训练末期 51.48% 使用不同分母。相同策略迁移让物体约多转 55.6%、偏单手承力和饱和等问题继续保留。 [同步视频](evidence/seed49/v1e_video/reference_ppo6000_warm_start.mp4) · [Native 原始轨迹](evidence/seed49/four_step_64_seed49/warm_start/native_full_actor.npz) · [PPO6000 历史报告](../v1d/11_cube1_formal_run_06000.md)

WM checkpoint 重新加载后，128 个 WM 探针逐位相同。位置奖励尺度从 30 mm 改为 24 mm，固定策略的 50 步 Native 物理轨迹逐位一致，实际奖励最大变化 0.01444。这证明物理模型可跨该奖励配置加载。E6 所要求的改奖励后短预算策略训练等待 E3 通过。本轮也没有测得 10–30 分钟范围内的真实策略改进。 [奖励复用证据](evidence/seed49/four_step_64_seed49/reward_reuse.json)

最后一轮实际墙钟 164.05 秒（0.0456 个单卡分配小时，非利用率积分），峰值 PyTorch 显存约 5.85 GB。其训练谱系上累计采集 301.13 秒、WM 训练 265.97 秒。累计谱系耗时与单轮墙钟分开，独立 Native 回放和资格探针不计入学习采样。PPO warm-start 额外继承 1,572,864,000 条教师训练转移。正式 Actor 样本为 0，因此没有对从头训练或实际策略学习宣布效率收益。 [分项记录](evidence/seed49/four_step_64_seed49/summary.json) · [性能消融](02_execution.md)

## 阶段状态

| 阶段 | 状态 | 实际证据 |
| --- | --- | --- |
| E0 | PARTIAL | WM 图和掩码归一化实际运行，完整 Learner 加速矩阵未通过 |
| E1 | PASS | Native 基线和真实 Warp 观察、动作、命令、运动学验证 |
| E2 | PASS，覆盖局限见上文 | 真实采集，训练与评估隔离，成对动作及其响应有原始证据 |
| E3 | FAIL | 1、4、8 步中没有同时满足预测和梯度门槛的步长 |
| E4 | BLOCKED BY E3 | 正式 Actor、Critic 和在线收集为零 |
| E5 | PARTIAL | 独立基线和迁移策略完整回放，缺少训练后策略 |
| E6 | PARTIAL | 物理模型复用和奖励重算通过，缺少经资格许可的改奖励策略训练 |

当前首要限制是接触状态下的旋转响应和短步观测空间预测，现有数据还显示右手持续作用不足及腕指饱和。完成 E3 前，无法把 SuperMimic 相对 PPO 的真实进展归因到算法或者 MDP。后续优先采集同一初态下左右手和腕产生的可测转矩，再在开发集比较接触状态特征。S0 的平滑、接触和双手协同奖励宜在有独立合格模型的配置下逐项测试。

## 可复现性

含运行配置、种子、代码树、reference、teacher 与场景哈希的文件位于每个候选的 `manifest.json`。早期运行来自基线 worktree 加字节保真的部署 ZIP，保留对应 ZIP；性能复测和最后两个候选来自干净的提交 `049c4fa`、`c95ea3e` 与 `e558c72`。初始 Replay 由实际 Warp 数据重建，发布目录保存训练脚本和复算原始轨迹，完整 Replay 保存在 Ubuntu 实验目录。权重发布为可直接下载的单个 checkpoint。 [首轮证据](evidence/seed49/hybrid_500k_seed49/manifest.json) · [最后版本清单](evidence/seed49/four_step_64_seed49/manifest.json) · [最终学习 checkpoint](../../../models/bimanual_hoi_s0/cube1_v1e_seed49_world_model.pt)

```bash
MODULE=dexgym.tasks.direct.bimanual_hoi_s0.supermimic
bash scripts/supermimic/host.sh -m "$MODULE.train" \
  --output artifacts/v1e/initial --num-envs 512 --physical-budget 500000 \
  --codec hybrid --wm-iterations 300 --wm-width 1280 --wm-batch 768

# Use the phase manifests to match the prescribed replay and intermediate checkpoint.
bash scripts/supermimic/host.sh -m "$MODULE.train" \
  --output artifacts/v1e/four_step --resume "$ANGULAR_WM" --replay "$INITIAL_REPLAY" \
  --codec hybrid --physical-budget 0 --wm-iterations 350 --wm-window 4 --wm-batch 384 \
  --kinematic-loss-weight .35 --paired-fit-batches 220 --paired-anchors 64 \
  --exclude-probe-frames "$ANGULAR_QUALIFICATION" --paired-rotation-weight .65 \
  --paired-angular-response-weight .1 --paired-replay-period 2 \
  --paired-horizon-weights .15 .70 .15 --execution-backend cuda_graph --online-budget 500000
```

随机种子使用 49。复算独立证据使用本目录的 `independent_review.py`，渲染使用 `render_warm_start.py`。

最后一次回归共 **83 通过**，覆盖 Cube1 V1-E、V1-D、S0-5 共享适配与 Replay。 [回归输出](evidence/seed49/regression_final_exact.log) · [文件 SHA-256](evidence/seed49/sha256.json)

其余实测阶段可用下列命令重建。默认每组 512 个世界，`ACTUAL` 是上一段命令的实验输出目录。复跑早期模型时使用相应归档的部署 ZIP，以保留当时的源码。

```bash
MODULE=dexgym.tasks.direct.bimanual_hoi_s0.supermimic
RUN=artifacts/v1e
REPLAY="$RUN/initial/initial_replay.pt"
for CODEC in full structured hybrid-structured; do
  bash scripts/supermimic/host.sh -m "$MODULE.train" \
    --output "$RUN/ablation_$CODEC" --codec "$CODEC" \
    --replay "$REPLAY" --replay-source-manifest "$RUN/initial/manifest.json" \
    --physical-budget 0 --wm-width 1024 --wm-iterations 300 --wm-batch 384 --kinematic-loss-weight .2
done

bash scripts/supermimic/host.sh -m "$MODULE.train" \
  --output "$RUN/landmarks" --resume "$RUN/initial/model_wm.pt" --replay "$REPLAY" \
  --physical-budget 0 --codec hybrid --wm-iterations 600 --wm-batch 384 --kinematic-loss-weight .2

bash scripts/supermimic/host.sh -m "$MODULE.train" \
  --output "$RUN/pairs" --resume "$RUN/landmarks/model_wm.pt" --replay "$REPLAY" \
  --physical-budget 0 --codec hybrid --wm-iterations 0 --wm-batch 384 --kinematic-loss-weight .2 \
  --paired-fit-batches 200 --paired-anchors 24 --exclude-probe-frames "$RUN/landmarks/initial_qualification.json"

bash scripts/supermimic/host.sh -m "$MODULE.train" \
  --output "$RUN/angular" --resume "$RUN/pairs/model_wm.pt" --replay "$REPLAY" \
  --physical-budget 0 --codec hybrid --wm-iterations 0 --wm-batch 384 --kinematic-loss-weight .2 \
  --paired-fit-batches 300 --paired-anchors 64 --exclude-probe-frames "$RUN/pairs/initial_qualification.json" \
  --paired-rotation-weight .7 --paired-angular-response-weight .15 --paired-replay-period 2

bash scripts/supermimic/host.sh -m "$MODULE.benchmark" \
  --output "$RUN/benchmark" --checkpoint "$RUN/landmarks/model_wm.pt" --replay "$REPLAY" \
  --steps 10 --collect-steps 24 --profile
bash scripts/supermimic/host.sh -m "$MODULE.benchmark" \
  --output "$RUN/benchmark_compile" --checkpoint "$RUN/landmarks/model_wm.pt" --replay "$REPLAY" \
  --steps 10 --collect-steps 0 --modes eager compile
bash scripts/supermimic/host.sh docs/bimanual_hoi_s0/v1e/independent_review.py \
  --actor-checkpoint "$ACTUAL/model_wm.pt" --qualification-artifacts "$ACTUAL" \
  --campaign-artifacts "$ACTUAL" --physical-evaluation "$ACTUAL/warm_start"
```
