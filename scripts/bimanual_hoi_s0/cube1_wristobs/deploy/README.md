# new 1 位姿策略上实物

策略直接读实时方块定位的位姿，不用点云，也没有蒸馏。R3 和 cube1 的入口、代码路径没有变。

## 操作步骤（现场，由操作员做）
1. 关掉正在运行的平台，在 Ubuntu 本机终端运行 `python3 ~/teleop_ws/tools/sim2real/pose_local.py --console`。它先做离线检查，再启动配对平台，定位程序没开的话会一起打开。
2. 网页显示「位姿策略 · 新 1」后：连接 → 准备第 0 帧 → 合拢 → 把方块放进双手里 → 开始策略 → 停止。每一步都要在网页确认。
3. 「开始策略」亮起的条件：定位话题只有一个来源、位姿不超过 200 ms、方块离起点 40 mm 和 40° 以内、关节反馈正常。超过 10 mm 或 15° 只提示。

只预检、不启动：`python3 ~/teleop_ws/tools/sim2real/pose_local.py`。平台以这个模式开着时，只读看实时输入：`bash ~/dexgym/tools/pose_policy/shadow.sh 6`。双手使能或保持 Home 时，不要另外启动任何 ROS 节点或 `ros2 topic` 命令：2026-12-23 19:22 新节点加入后 2 秒，双手驱动因控制循环停顿超过 0.1 秒掉线。

## 数据流
`/m6d_robot/object_pose`（相机系方块位姿，时间戳是拍照时刻）和四路关节反馈 → `pose_drive.py`（独立进程，CPU）→ 用拍照时刻的手臂角度换到两个手腕坐标系 → 1199 维观测 → 网络 → 双腕位姿和 40 个手指角 → 控制进程 `session.py` 沿用 R3 的限幅、超时和停止规则 → 独占控制端。

- 新位姿没到就重复上一个；断了 600 ms 以上策略原地保持，2 秒内恢复会接着走，更久要点「停止」。
- 单独跳变的一两个位姿会丢掉；方块有 8 种等价朝向，开始前选离目标最近的一种，过程中不换，除非定位自己翻面。
- 手眼标定启动时读一次，换了标定要重启平台。
- 每次运行的输入、观测、动作、指令存在 `~/.local/state/dex-sim2real/pose_runs/<时间>/`。

## 换策略
`export_bundle.py ACTOR.pt OUT.npz` 导出，`install.sh OUT.npz` 装到 `~/dexgym/tools/pose_policy/policies/`，再改 `pose_input.json` 里的 `policy`，重启平台生效。

## 关节限速和平滑参考（2026-12-23）
第一次实物运行在 2.9 秒停下：左臂指令领先实测关节 5.03°，上限是 5°。上限没有放宽，改了三处：
- 策略换成 `new1_b_15000_s3.npz`：15000 轮的网络，参考手腕用 3 帧高斯平滑（`swap_net.py`、`smooth_ref.py --wrist 3`）。
- 位姿模式用单独的控制程序 `~/teleop_ws/build/sim2real_pose/whole_body_teleop_node`，关节上限 48.6°/s（速度比 30）。它只接受 35 和 30，其他检查和 5° 不变。源码改动在 `platform/controller_30.patch`，在共享源码的副本上编译，没有改共享源码。R3 仍用 `sim2real_exclusive`。
- `pair_controller.py` 只在 `DEX_POSE_POLICY=1` 时选这个程序；`force_stop.py` 和 `s2r.py` 也认得它（`platform/stop_tools.patch`）。

运行中离参考位置超过 150 mm 的定位结果会丢掉（认错东西）。用实测手臂滞后在仿真里测了 27 次，25 次跑完，全部不超过 5°，最大 4.9°。

## 检查
| 程序 | 作用 |
|---|---|
| `check_sim.py` | 部署代码只用关节反馈和延迟位姿飞 sim2sim，每拍和训练代码对数（训练机上跑） |
| `test_drive.sh 87 ok stop_pose second` | 推理进程对模拟话题，私有 ROS 域 |
| `e2e.sh 89` | 控制进程 + 推理进程 + 模拟机器人走完整流程，私有 ROS 域，不碰实物 |
| `platform/test_pose_frame0.py` | 新模式跑一遍 R3 的全部会话测试，另加自己的几项 |

`platform/` 里是装进 `~/teleop_ws/tools/sim2real` 的文件和对原文件、网页前端的改动补丁。
