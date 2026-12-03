# V1-D 策略独立评估

完整评估从经 D2 物理验收的参考帧 0 开始，使用正常重力、50 Hz 控制、每拍 10 个 2 ms 物理子步。评估入口独立加载训练 Checkpoint 和冻结 Reference，并从求解器读取实际姿态、速度和接触。每条物理轨迹只在开始时 Reset，终止后保留失败原因和实际覆盖长度。

```bash
V1D=artifacts/bimanual_hoi_s0/v1d
scripts/supermimic/host.sh -m dexgym.tasks.direct.bimanual_hoi_s0.ppo_evaluate \
  --qualification "$V1D/d2_final/rsi_qualification.json" \
  --checkpoint "$V1D/d6_pose_seed49_p2_a/latest.pt" \
  --device cpu --start 0 --horizon 1232 --gravity 1 --suite \
  --output "$V1D/d7_evaluation"
MUJOCO_GL=egl scripts/supermimic/host.sh -m dexgym.tasks.direct.bimanual_hoi_s0.ppo_render \
  --evaluation "$V1D/d7_evaluation" --output "$V1D/d7_evaluation/videos"
```

可将 `--device cpu` 改为 `--device cuda:0` 以使用通过相应后端验收的初态。课程评估可设置 `--horizon 50`、`150` 或 `400`，并选择该窗口长度对应的合法起点。只有 1232 个控制区间的正常重力运行参与完整动作门槛判定。

课程晋级复验可用 `--horizon 50 --fixed-starts 0 50 300 600 900 1100` 代替 `--suite`。`curriculum_evaluation.json` 记录尝试和跳过的初态、同一批合法初态上零残差和确定性 PPO 的实际完成与成功数、匹配区间误差差值及数值状态。成功指标同时要求完成目标窗口、跟踪误差达标、无掉落及无数值异常。80% 完成率是单项门槛，仍需结合误差和物理诊断决定晋级。

- E0 展示运动学 Reference 与人体骨架。E1 运行零残差物理控制。E2 使用训练后的确定性动作。实际区域接触、法向力和穿透深度均作为诊断指标记录。
- `--suite` 额外运行两种动作头依赖性诊断，并对经过 Native MuJoCo 接触检测的物体初始平移和初始旋转各执行一组零残差与 PPO 对照。扰动在 Reset 中写入，原目标轨迹保持冻结。
- 短轨迹误差统计记录观测分母。`full_time_metrics` 只在指定区间全部完成且跟踪误差有限时生成。零残差与 PPO 的差值使用双方都观测到的同一批参考帧，覆盖差另列。
- 视频每个计划控制区间输出一帧。提前终止时，未观测区间标注 `Unobserved interval` 并显示最后可渲染状态。视频的计划时间轴和实际物理覆盖数分别记录。
- `policy_tracking_gate` 表示单条 E2 回放的指标门槛。V1-D 整体资格还需要 D1 至 D6 的验收记录和独立审核。
