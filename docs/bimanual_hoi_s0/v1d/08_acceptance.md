# V1-D 首版验收

**PARTIAL · LOCAL_TRACKING_LEARNED**

当前首版使用 757 维观测和 52 维手指及双腕残差。参考接触目标、有效掩码和接触奖励已移除。当前手面几何距离保留在状态中。奖励为 65% 物体跟踪与 35% 双手跟踪，扣除动作变化、动作加速度、腕残差及手指越界正则。MuJoCo 的实际接触、法向力和穿透用于回放诊断，异常穿透和求解失败仍触发终止。[MDP 契约](mdp_spec.md)

训练使用固定的 1,233 状态、50 Hz 遥控器 Reference 和 165 块碰撞场景。源代码提交为 `4ce6699c236ebfce57a1002b7c950f8f5c658e42`。新旧 checkpoint 使用不同的契约。[Reference 和合法初态](evidence/d2/README.md)

| 阶段 | 实际结果 |
| --- | --- |
| D1–D4 | 物理资产、固定轨迹、MDP 和 CUDA 环境验收通过。新版任务通过 46 个测试和独立负控。 |
| D5 | 真实 PPO 完成 32 次更新，恢复后额外完成 4 次。Native 独立检查执行了 50/50 个控制区间。 |
| D6 | 两个独立训练种子共执行 300 次正式更新和 2,457,600 个控制 transition。种子 49 完成 P1 和 P2，种子 113 完成等预算 P1 复验。 |
| D7 | 当前最长有效覆盖为 Native 137/1,232 和 CUDA Warp 130/1,232。完整运动跟踪验收为 FAIL。 |

主种子 P1 的 1 秒窗口完成 5/6 个，2/6 个满足跟踪门槛。第二个种子完成 5/6 个，3/6 个满足跟踪门槛。P2 的 3 秒窗口完成 0/6 个，匹配区间里平均位置和姿态 RMSE 仍分别改善了 12.87 mm 和 1.42°。8 秒固定窗口评估完成 0/6 个，课程停在 3 秒。选用种子 49 第 200 次更新的 checkpoint 作为当前评估基线。

在正常重力下从第 0 帧起跑，Native 零残差执行 23 步，选定策略执行 137 步后因持续姿态误差终止。已执行部分的位置 RMSE 为 12.22 mm，姿态 RMSE 为 67.60°。独立复验使用真实求解器完整观察了 12,320 次子步，记录到第 137 步首次失败和第 178 步物体掉落。期间无 Reset 或求解器外的物体状态写入。

- [新版 CUDA 和 PPO 烟测证据](evidence/pose_tracking_757/README.md)
- [主种子 P1](evidence/pose_tracking_p1/README.md)
- [主种子 P2、checkpoint 与视频](evidence/pose_tracking_p2/README.md)
- [第二个种子的独立评估](evidence/pose_tracking_seed113/d6_pose_seed113_p1_b_eval/curriculum_evaluation.json)
- [最终独立审核及原始轨迹复算](evidence/pose_tracking_p2/d7_pose_seed49_p2_a_independent/P2_INDEPENDENT_VERDICT.md)
- [结构化实验与验收记录](curriculum_history.json)
