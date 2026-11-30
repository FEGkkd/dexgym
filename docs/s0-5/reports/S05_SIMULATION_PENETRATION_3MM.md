# S0-5 MuJoCo 仿真 3 mm 穿透容差

用户授权在 MuJoCo 仿真中放行穿透深度不超过 3 mm 的姿态。新配置通过 `--max-penetration-mm 3` 启用，适用于指令目标和 500 Hz 实际积分后的采样状态。等于 3 mm 放行，超过 3 mm 的指令进入原有拒绝路径。实际子步采到超限后停止对应环境的区间。非有限数据仍拒绝。关节硬限位、J6/J7 耦合、速度和力矩检查延续原约束。MuJoCo 接触力和碰撞几何全程启用；该配置属于采样仿真。

## 同一 Validation 回放

在 Ubuntu RTX 5090 上重放第 1000 轮检查点对应的相同 4,988 个计划拍。B54 用初始化 Actor，其正式 Actor 参数更新计数为零。每组沿用同组数据、起点、模型和 Servo。

| 配置 | 策略 | 完整可评分拍 | 指令拒绝拍 | 硬停 | 实际最大穿透 |
|---|---|---:|---:|---:|---:|
| 原指令 0 mm、积分态 <1 mm | B0 | 4,988 | 0 | 0 | 0.932 mm |
| 原指令 0 mm、积分态 <1 mm | B54 | 4,140 | 848 | 0 | 0.507 mm |
| 3 mm | B0 | 4,988 | 0 | 0 | 0.944 mm |
| 3 mm | B54 | 4,988 | 0 | 0 | 0.944 mm |

最大穿透取实际积分状态的有符号几何值。原生边界对照验证了 2.9 mm 和 3.0 mm 放行、3.1 mm 和非有限值拒绝。[配对回放与边界证据](../campaign/evidence/v1-penetration-3mm/paired-validation.json) · [执行命令](../campaign/evidence/v1-penetration-3mm/run-comparison.sh)

## C0 验证

在第 1,101 轮 World Model 检查点上，复用相同 256 个 Train 留出起点。真实闭环中发生 HOLD 的起点由 87 降至 0。想象分支在两组均调用各自对应的仿真准入规则时，八步乐观回报偏差 P95 从 0.1302 降到 0.0178，达到 0.1000 的门槛。在旧想象逻辑上单独测试新仿真配置也得到 0.0178。

固定目标复测仍观察到指尖静止预测漂移 P95 为 4.066 mm，门槛为 2 mm。3 mm 配置解决了这组测例的手部准入阻塞。World Model 静态资格仍待通过，正式 Actor 与 Critic 的更新计数延续为零。[旧闭环](../campaign/evidence/v1-penetration-3mm/watchdog-baseline.json) · [3 mm 闭环](../campaign/evidence/v1-penetration-3mm/watchdog-bounded.json) · [旧想象逻辑下的 3 mm 闭环](../campaign/evidence/v1-penetration-3mm/watchdog-bounded-original-imagination.json) · [静态复测](../campaign/evidence/v1-penetration-3mm/c0-static-3mm.json)

## CUDA 预检

同一配置通过 CPU/Warp 配对复核及 64、256、1,024、2,048、4,096 个实际并行环境的预检。4,096 环境预检执行了 16,384 个控制拍和 163,840 个物理子步。独立学习探针采集了 49,152 个实际转移，执行了 1 次 World Model、1 次 Actor 和 12 次 Critic 优化器更新，重载检查点后 Actor 输出完全一致。诊断探针使用独立输出目录，正式训练仍停在第 1,101 轮。[预检回执](../campaign/evidence/v1-penetration-3mm/preflight-3mm/receipt.json) · [CPU/Warp 对照](../campaign/evidence/v1-penetration-3mm/preflight-3mm/paired-cpu-warp.json) · [学习探针](../campaign/evidence/v1-penetration-3mm/preflight-3mm/optimizer-probe/optimizer_probe.json) · [预检命令](../campaign/evidence/v1-penetration-3mm/run-preflight.sh)
