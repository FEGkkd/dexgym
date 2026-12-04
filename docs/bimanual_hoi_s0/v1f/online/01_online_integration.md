# 在线动力学和控制

在线入口以共享 SuperMimic 的 Actor、Critic、Failure Head、优化器及 CUDA Graph 为基础，使用 D0 的 object-centric 特征、真实下发 64D 命令和解析双腕。动力学预测输入来自当前物理状态和真实命令，参考游标及目标只用于控制和奖励。离线 D0 初始化和历史 Replay 均无加载入口。

Replay 保留当前状态、pre-reset 末态、实际下发命令、控制上下文、奖励、任务记忆及物理有效掩码。任一采样窗口的同一行保持原物理 lane、Episode ID 和连续参考游标；末尾掩码保留真实终止样本。真实数值失败、缺失物理间隔和下发与实际执行不一致进入独立计数。Actor Normalizer 用有效真实观察继续更新；D0 的输入和输出 Normalizer 由真实预填充拟合一次。

每轮先采集真实轨迹，再更新 D0 与真实标签训练的 Failure Head。H16 想象用当前策略重建 757D observation、控制器、R0 奖励和终止；Actor 反向传播只更新 Actor。Critic 同时使用想象和近期真实末态构造的 TD(λ) 目标。新 Actor 从小幅 tanh 残差输出开始，采集探索独立于确定性评价。

CUDA Graph 只封装算子及梯度，优化器执行保留在显式计数路径。恢复保存课程统计、每个环境的 Warp 积分状态和求解器 warm start、控制历史与时钟、RNG、全部网络及优化器、独立压缩的精确 Replay。正式检查点在保留恢复所需 Replay 的同时记录 SHA-256。
