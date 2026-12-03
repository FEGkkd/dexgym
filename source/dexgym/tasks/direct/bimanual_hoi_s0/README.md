# Bimanual HOI S0 · V1-A

**PASS · SIMULATION_PHYSICS_VALIDATED**

本任务为两只浮动 Wuji Hand 2.2 和动态 Cube1 提供物理仿真。任务以远端 `s0-5` 的 `8b3fa54cb28603426a7e33dcd9cc4ad1eec1de37` 为基线，使用分支 `feat/bimanual-hoi-s0`。代码位于独立工作树。在 Python 中通过物理接口运行。

## 遥控器任务设计和训练 reference

**后续 Bimanual HOI S0 遥控器任务设计和训练统一使用这一版 `reference.npz`。** 它包含完整的 1,233 帧、50 Hz 遥控器与双手轨迹，已包含片尾 23.712 秒附近的手物穿透修正。任务设计与训练配置使用该文件中的双手关节、腕部位姿和遥控器位姿轨迹。[指定的 reference](../../../../../data/hoi/processed/remote_control_0820_take01/reference.npz) · [数据说明与验收结果](../../../../../data/hoi/processed/remote_control_0820_take01/README.md)

V1-D 首版策略使用 757 维观测、52 维手指与双腕残差，以及物体和双手运动跟踪奖励。参考接触标签用于历史数据检查，MuJoCo 仍求解并记录实时碰撞。训练契约见 [V1-D MDP](../../../../../docs/bimanual_hoi_s0/v1d/mdp_spec.md)。

## 物理契约

- 世界坐标采用 SI 单位，重力为 `[0, 0, -9.81] m/s²`。默认场景将两只手置于独立的自由腕根下，地面可选。
- 手指位置命令按左 20 轴、右 20 轴排列。每侧按 SDK 指序和关节顺序绑定到实际执行器。手指用弧度和弧度每秒，腕部和物体的位姿相对于世界坐标系。
- 原始 `cube1.stl` 的 SHA-256 为 `c37d677080ff64356d33d25db0428af9eba0234a11b79af968b1299ef0a6f6c7`。几何缩放为 mm 到 m，半尺寸为 `[0.025, 0.025, 0.050] m`。Cube1 以几何中心为局部原点，Z 轴为长轴，质量采用切片软件估计的 `0.06973 kg`。质心和主惯量采用均匀长方体近似。名义参数和来源由资产 JSON 管理。
- 两腕的命令是外部 SE(3) 位姿。每次 50 Hz 控制更新执行 10 次 2 ms 物理子步。位置沿直线插值，朝向沿最短弧插值。外部位姿及 MuJoCo 自由关节四元数的顺序由接口显式声明。
- 物理求解器读取每个子步的腕根位姿和一致的速度。每个自由腕根配置 30 kg 平移虚拟惯量与 30 kg·m² 转动虚拟惯量，以限制反作用导致的子步偏差。手掌和手指的来源资产参数按原模型导入。腕根在求解结束时的物理跟踪误差由验证记录。
- Cube1 使用自由关节和原生接触求解。控制过程中只下发手指与腕部命令。物体状态写入属于显式 Reset，独立测试具可施加已知外力用于惯量核验。

### Cube1 打印参数来源

[`cube1_physics.json`](assets/cube1_physics.json) 记录了实物的打印截图来源。Bambu Lab H2D 使用左侧 0.4 mm 喷嘴和 PLA，打印板为 PEI。切片器预估 1 小时 13 分钟，耗材 69.73 g。STL 外形体积为 250 cm³，以耗材估计作名义质量可推算出外形平均密度 278.92 kg/m³。

当前动力学使用 0.06973 kg、几何中心质心和均匀长方体惯量。截图没有给出成品净重、壁厚或填充参数，质心和惯量仍按均布假设记录，摩擦和接触柔度仍采用工程候选值。

## 文件

- `assets/` 负责从现有 Hand 2.2 来源构建双手场景，并保存原始 STL、物理参数和来源。
- `physics/` 提供 Native 与 Warp 后端和共享的状态、控制和运动学契约。
- `validation/` 和 `validate.py` 提供确定性物理试验与报告入口。

## 实验约定

正式验证采用 `validation/criteria.py` 内预登记的阈值。跨后端对照使用同一份 MJCF、相同初态和相同外部命令。复杂接触以实际碰撞对、穿透、动力学方向和短窗口误差衡量。报告保留失败和缺失的数值项。

仿真资产使用切片估计质量、均匀惯量和现有手部驱动参数。实物质量、质心、惯量、摩擦及左右手驱动辨识均待测。V1-A 的结论限于仿真物理。

## 复现

从任务分支的仓库根目录执行。Ubuntu 复用基线的 `scripts/supermimic/host.sh` 运行时。

```bash
mkdir -p artifacts/bimanual_hoi_s0
out=$(mktemp -d artifacts/bimanual_hoi_s0/v1a_reproduction.XXXXXX)
bash scripts/supermimic/host.sh -m dexgym.tasks.direct.bimanual_hoi_s0.assets.build_assets \
  --output "$out/assets"
DEXGYM_MARVIN_MJCF="$PWD/source/dexgym/assets/marvin_wuji/hand2_2/generated/dual_arm_marvin.xml" \
  bash scripts/supermimic/host.sh --pytest tests/bimanual_hoi_s0 \
  tests/assets/test_hand22_composition.py tests/assets/test_marvin_contract.py \
  tests/assets/test_marvin_no_hand_contacts.py tests/s0_5/v1_task -q -rs
MUJOCO_GL=egl CUDA_VISIBLE_DEVICES=0 bash scripts/supermimic/host.sh \
  -m dexgym.tasks.direct.bimanual_hoi_s0.validate \
  --backend both --num-envs 64 --render --output "$out/physical"
```

`assets/bimanual_hoi_s0.xml` 可单独加载，`joint_manifest.json` 记录生成资产哈希、编译后的 40 轴映射、左右腕 Body ID、十指尖 Site ID 和 Cube1 Body/Geom ID。验证器支持 `--backend cpu` 和 `--backend warp` 单独复跑。完整对照由 `--backend both` 生成。未执行的后端会在报告中标为 `BLOCKED`。

## Python 接口和单位

```python
from dexgym.tasks.direct.bimanual_hoi_s0.assets import load_model
from dexgym.tasks.direct.bimanual_hoi_s0.physics import NativePhysics

sim = NativePhysics(load_model(), num_envs=1)
initial = sim.read_state()
sim.set_wrist_targets(initial.wrist_pose)
sim.set_finger_targets(initial.finger_q)
state = sim.step_control(capture_substeps=True)
contacts = sim.read_contacts()
```

- `WarpPhysics` 接受相同模型及命令，使用实际 CUDA 批量求解。`reset(env_ids, initial_state)` 重置指定世界及该世界的命令历史。腕部和物体位姿的外部格式为世界系 XYZ 米和 XYZW，角速度输出在世界系。MuJoCo 自由关节的内部格式为 XYZ/WXYZ、世界系线速度和本体系角速度。
- `state` 提供 40 轴实测位置、速度和力矩，以及双腕、十指尖、Cube1、请求值、执行值和时间计数。`sim.last_substeps` 保留可选的逐子步实际状态。
- `contacts.substeps` 保存十次实际求解时的碰撞对。`contacts.end` 由积分后的末态重算。碰撞对保留具名 Body 和 Geom、位置、法向、距离、摩擦系数和求解器提供的正向及切向力。力字段在后端缺少读数时以 `None` 返回。
- Cube1 几何滑动摩擦名义值为 0.6。手部碰撞几何优先级为 1，Cube1 为 0，实际手物配对的两个滑动系数均为 0.7。`condim=3` 激活法向与两个滑动方向。扭转和滚动系数留在配置中，对当前接触维数没有贡献。
- 默认场景的 Cube1 在空中自由运动。可选地面由 `load_model(ground=True)` 单独启用，仅在掉落测试中使用。

## 验收结果

Ubuntu 正式验证使用 Python 3.12.11、MuJoCo 3.12.0、MuJoCo Warp 3.12.0 和 Warp 1.17.0。CUDA 设备为 NVIDIA GeForce RTX 5090。共享运行时同时包含 Isaac Lab 3.0.0 和 Newton 1.6.1。物理后端直接使用同源 MJCF。

验收使用确定性夹具，资产 FK 样本种子为 `1201`。冻结阈值文件 `validation/criteria.py` 的 SHA-256 为 `39b5454fe8955c7fcfed32bc3dd1a6f5fc6e66dbe01baffdca15bd5313bc7856`。

| 检查 | 条件和实测 | 预登记阈值 | 结果 | 证据 |
| --- | --- | --- | --- | --- |
| A01 原始 STL 与几何 | 原始 STL 哈希匹配，8 顶点、12 面，封闭且凸。CUDA 尺寸误差 1.49×10⁻⁹ m，CPU 视觉与碰撞角点误差 9.13×10⁻¹⁰ m | 1 µm，源哈希严格一致 | PASS | `asset_validation.json` |
| A02 编译质量、质心、惯量 | CPU 质量 0.06973 kg、质心为零、主惯量 [7.26354×10⁻⁵, 7.26354×10⁻⁵, 2.90542×10⁻⁵] kg·m²。CUDA 实测质量约 0.0697299987 kg，质心误差为零 | 质量、惯量相对误差 ≤10⁻⁴，质心误差 ≤1 µm | PASS | `asset_validation.json` |
| A03 自由落体、惯量 | 两端 100 ms 位移对连续理论的差约 0.981 mm，符合 2 ms 离散积分。独立已知力矩验证通过 | ≤2 mm、≤0.02 m/s、力矩试验相对速度误差 ≤3.5% | PASS | `asset_validation.json` |
| A04 手部资产 | 两侧共 40 个手指关节和位置驱动。54 个复用网格与来源一致。GPU 从实际模型读回物理属性，8 组姿态验证指尖 FK | FK ≤0.1 mm，手指数及关节、驱动属性一致 | PASS | `asset_validation.json` |
| A05 40 轴 | 两端 40/40 正反响应，限位和力矩超量均为零 | 响应 ≥0.001 rad，另一侧关节误差 ≤10⁻⁴ rad，力矩超量 ≤10⁻⁴ N·m | PASS | `joint_control_validation.json` |
| A06 静止腕 | 1 s 手指运动，双端腕根最大位置误差 0.896 µm，最大角误差 5.47×10⁻⁷° | ≤0.1 mm、≤0.1°、≤0.01 m/s、≤0.1 rad/s | PASS | `wrist_motion_validation.json` |
| A07 动态腕 | 单腕移动和旋转、双腕同向和反向、停止和反转。双端最大位置误差 0.895 µm，最大姿态误差 1.79×10⁻⁶°，最大线速度误差 0.000442 m/s | 每拍 10×2 ms，≤0.1 mm、≤0.1°、≤0.015 m/s、≤0.15 rad/s | PASS | `wrist_motion_validation.json` |
| A08 接触分类 | 分离负控、左右掌和指、两手互碰、手内自碰撞、双手接触同一物体。可选地面两端各记录 136 个接触点，法向为 +Z | 法向单位误差 ≤10⁻⁴、峰值穿透 ≤10 mm | PASS | `contact_validation.json` |
| A09 运动传递 | 每只手都完成正、反向推动、旋转及切向接触。CUDA 正反推动均约 0.342 m/s，分离对照水平速度为零 | 推动 ≥0.015 m/s、旋转 ≥0.005 m/s、切向 ≥0.002 m/s、分离 ≤10⁻⁴ m/s | PASS | `contact_validation.json` |
| A10 双手共同受力和释放 | 21 个 CPU 子步及 29 个 GPU 子步左右手均有求解出的正法向力。释放后重力速度误差最大 1.03×10⁻⁶ m/s | 至少一个双侧实际受力子步，释放误差 ≤0.02 m/s、穿透 ≤10 mm | PASS | `contact_validation.json` |
| A11 后端一致性 | 相同资产与命令下，单手及双手短接触窗口中，最大物体位置差 0.649 mm，最大姿态差 1.246° | 物体 ≤2 mm、≤2°，腕 ≤0.1 mm、≤0.1° | PASS | `backend_parity.json` |
| A12 独立 Reset 和批量仿真 | 两端验证 1、8、64 个世界。GPU 64 个世界各 500 控制周期、5,000 子步。未选世界的最大状态改变量为 0。约 11,589 世界物理步/秒，采样进程显存 698 MiB | 状态隔离 ≤10⁻⁸、重置误差 ≤2×10⁻⁶，GPU 至少 500 控制周期 | PASS | `vectorized_smoke.json` |

本次改动及相关回归共 37 个 pytest 用例通过。自动负控检出 9/9。独立复验另外执行原生 CPU 夹具、12 个错误注入和实际 CUDA 的四个方向推动试验。

演示使用 50 张实际 MuJoCo 运行帧，覆盖腕部平移与旋转、单手推动、双手共同接触及释放、自由落体。视频以 6 fps 放慢播放，画面标注对应仿真时间。正式报告、逐子步轨迹、图片和视频位于工作树的 `artifacts/bimanual_hoi_s0/v1a_20261201/formal_r4/`。

### 求解器复验与局限

初版 1000 单位腕根虚拟惯量在独立 CUDA 推动试验中出现约 3.36×10⁻⁴ m/s 的力与动量残差。诊断显示碰撞对汇总力与 Warp 的 `qfrc_constraint` 在抽查中相差不超过 5.3×10⁻⁸ N，剩余差异来自求解器加速度。将腕根虚拟惯量调整为 30 后，独立 CUDA 四向推动复验的最大残差为 1.77×10⁻⁴ m/s，通过 2×10⁻⁴ m/s 容差。CPU、GPU 和短时接触对照采用原阈值复跑。

在指端、切向和双手等更复杂的 CUDA 接触中，额外逐子步力与动量诊断仍测到约 1.35×10⁻³ m/s 的峰值残差。补充实测中，碰撞对汇总力与 `qfrc_constraint` 的最大差为 3.33×10⁻⁶ N。GPU 的 MULTICCD 对胶囊与网格配对只生成一个接触点。双手施力夹具的最大穿透约为 8.38 mm。报告的短时一致性适用于上述数值条件。

持物和旋转性能仍需在后续阶段单独验证。真实打印件物理属性和双手驱动仍需实测。后续轨迹适配应使用逐子步求解后的腕部和物体反馈，并保留接触状态与时间戳。
