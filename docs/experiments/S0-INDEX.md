# S0 实验索引

更新于 2026-12-17

当前任务是让双手从握持开始，按原速完成 A13 方块的起转、换指和重握。三组实验都采用 **单阶段 SuperMimic 直接训练**。每组从零训练一个控制策略，目标来自离线人手 RGB 视频和重定向的双手参考，执行反馈来自机器人前方单相机 RGB 和本体状态。

| 想了解的内容 | 入口 |
| --- | --- |
| 下一步实验、训练与架构对照（2026-12-17） | [下一步方案](../../tools/s0_rgb_qz_20261216/NEXT_STEPS_20261217.md) |
| 单策略 R23 160×160、腕历史修复和成对监督 | [4096 环境从头训练与配对评估](s0_rgb_direct_20261216/relation_r23_160/simple_1217/README.md) |
| 双手为什么偏离参考、两路视觉能否纠偏 | [腕残差、固定回放和扰动对照](s0_rgb_direct_20261216/dual_latent/feedback_audit/README.md) |
| 4096 环境训练、Wuji 网格、Tag 与逐拍跟踪 | [双路 DINO 训练记录](s0_rgb_direct_20261216/dual_latent/README.md) |
| 每一拍给策略什么、网络学什么、如何验收 | [单阶段训练方案](s0_rgb_direct_20261216/README.md) |
| 人端目标与机器人反馈分别形成表征（设计稿） | [架构图](s0_rgb_direct_20261216/figures/s0-dual-latent-policy.png) · [设计说明](s0_rgb_direct_20261216/figures/s0-dual-latent-policy.md) · [Mermaid 源码](s0_rgb_direct_20261216/figures/s0-dual-latent-policy.mmd) |
| 已知轨迹回放中，两路视觉各有什么作用 | [双路实验方案](s0_rgb_direct_20261216/dual_latent/PLAN.md) · [离线复核与对照建议](s0_rgb_direct_20261216/dual_latent/PLAN.md#known-replay) |
| 6.8 秒的目标动作 | [A13 片段视频](s0_rgb_direct_20261216/extended/a13-6s8.mp4) |
| 三组 4090 任务、运行配置、保存和恢复 | [训练记录](s0_rgb_direct_20261216/extended/README.md#training) |
| 选择这三组视觉网络的依据 | [完整片段的 18 组特征对照](s0_rgb_direct_20261216/extended/README.md#diagnostics) |

方案变更统一维护在[单阶段训练方案](s0_rgb_direct_20261216/README.md)。训练和评估结果追加到[实验记录](s0_rgb_direct_20261216/extended/README.md)，分别注明特征小测、仿真闭环和实机测试的条件。
