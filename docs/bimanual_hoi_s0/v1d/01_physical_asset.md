# D1 遥控器物理资产

V1-D 使用 `remote_control-a40d7079b9ab`。物理场景与参考轨迹几何验证使用同一份 MJCF 和 STL，场景 SHA256 为 `a80c4a4d1bd92133a0c665c60124476bad9f14d5d184e63c9ff933cbf52bdece`。加载器校验场景与全部 220 份网格文件，再从原始场景编译 MuJoCo 模型。遥控器的一份显示网格和 165 个凸碰撞网格属于同一刚体。物体尺度采用 BiHOI 原始坐标系和米制单位。[网格与场景清单](../../../source/dexgym/tasks/direct/bimanual_hoi_s0/assets/remote_control/asset_manifest.json)

名义质量为 0.0179408524288 kg。质量、质心与惯量使用封闭网格和假设密度 500 kg/m³ 估计。滑动摩擦 0.6、扭转摩擦 0.005、滚动摩擦 0.0001 使用源资产假设。完整惯量和来源见原始资产元数据。[名义属性来源](../../../source/dexgym/tasks/direct/bimanual_hoi_s0/assets/remote_control/nominal_asset.json)

`load_object_asset("remote_control-a40d7079b9ab").load_model()` 供 Native 和 Warp 使用。`Layout.object_*`、`InitialState.object_pose`、`InitialState.object_twist` 和 `PhysicsState.object_*` 提供通用接口。沿用左、右两腕和 40 个手指通道，控制周期 20 ms、物理步长 2 ms。双方手按拇指、食指、中指、无名指、小指、掌部编码。每个区域在同一时间窗口按逻辑或汇聚实际受力接触，避免给多凸块重复计分。显式重置设置物体状态，之后的物体运动来自正常重力和接触求解。

## Native 初检

Windows MuJoCo 3.12.0 完成 15 个测试，包括 11 个 legacy Cube1 回归。物体局部 AABB 对原始资产最大偏差为 1.33×10⁻⁷ m。50 步自由落体末速度为 −0.981 m/s。隔离力夹具对物体施加 0.02 N，100 ms 后物体水平速度为 0.111477 m/s。参考第 25 帧的双手接触夹具在 10 个真实物理步内观测到 206 个对象碰撞约束，覆盖 10 个物体凸块，左右手各有两个受力区域。

## 复现

```bash
bash scripts/supermimic/host.sh --pytest -q tests/bimanual_hoi_s0
bash scripts/supermimic/host.sh -m dexgym.tasks.direct.bimanual_hoi_s0.validation.remote_control \
  --backend both --output artifacts/bimanual_hoi_s0/v1d/d1_physics
MUJOCO_GL=egl bash scripts/supermimic/host.sh -m dexgym.tasks.direct.bimanual_hoi_s0.validation.remote_control_render \
  --backend both --output artifacts/bimanual_hoi_s0/v1d/d1_physics/visuals
```

`d1_physics.json` 记录实测后端状态、场景哈希、参考哈希、阈值和全部夹具结果。`asset_validation.json` 保存编译后质量、质心、惯量和坐标误差。`backend_parity.json` 比较同一接触夹具的 Native 和 CUDA Warp 末状态。渲染入口保存实际积分状态的短视频以及凸块可视化。夹具结果用于 D1 仿真校验，完整运动跟踪另在策略评估中测量。

## Ubuntu 交叉验收

Native 和 RTX 5090 上的 CUDA Warp 均通过实际物理夹具。接触夹具末态物体位置差为 0.0167 mm，姿态差约 0 rad。Ubuntu 的任务回归共通过 33 项。报告由从冻结基线检出的独立工作树执行，已加载阶段代码和哈希一致的原始资产。[实测报告](evidence/d1/d1_physics.json) · [后端对照](evidence/d1/backend_parity.json)

初次全轨迹 RSI 扫描定位到遥控器宽阶段接触容量达到 132。遥控器验证后端改用每世界 512 个候选接触与 1024 个约束行，并重新通过 D1 两个后端的夹具。该设置保留 Cube1 原有容量与遥控器全部 165 块碰撞几何。
