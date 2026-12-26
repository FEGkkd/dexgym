# HOI Replay 存储清理记录（2026-12-15）

本次清理释放 102.16 GiB。开始删除前系统盘可用 8.94 GiB，清理后复查约 111 GiB。释放量按文件分配的磁盘块统计，期间其他进程仍有写入。

| 范围 | 移除文件数 | 释放 GiB |
| --- | ---: | ---: |
| Cube1 两组已结束实验的中间 Replay | 8 | 69.66 |
| 遥控器历史预热 Replay、测速中间 Replay 和一份解压缓存 | 8 | 32.50 |

保留了模型、Actor、评估、日志、视频、标定、原始采集与参考轨迹。清理前排除了指向其他位置的符号链接、多重硬链接、Git 跟踪文件和已打开的文件。测速解压缓存与保留的压缩包解压内容逐字节一致。

清理后复查了 12 个保留的 Replay 的文件大小和路径，部署 Actor 与导出控制器的 SHA-256 和原导出记录相符。此次未重新加载完整训练状态。删除中间 Replay 后，仍可使用对应模型做推理或评估，无法直接恢复那些中间轮次原有的采样缓冲区。

两份逐文件清单在训练机的实验产物目录，分别为 `artifacts/cube1_v3/cleanup_20261215_replay.json`（单轨迹工作树）和 `artifacts/bimanual_hoi_s0/cleanup_20261215_archive.json`（主工作树）。它们记录保留与移除的路径及文件信息，不包含用于恢复 Replay 的数据。

## 第二次清理（15 时 46 分，UTC+8）

本次按清单只移除了 13 个单链接的旧 Replay，共释放 64.36 GiB。磁盘可用空间由 97.65 GiB 增至 162.01 GiB，使用率从 95% 降至 91%。这次的数字与上一次分开计算。

| 实验 | 已删除的 Replay | 释放 GiB | 依据 |
|---|---|---:|---|
| 遥控器 V1-G 修复前的尝试 | E1 3000、E2A 3500、E2B 6000、E2C 5000 | 15.95 | 仅限各自 attempts 下的 guard 目录，保留修复后的 E2B 和 E2C |
| 遥控器 V1-G 修复后仍停训的分支 | E1 3000、E2A 5500 | 7.99 | 均有失败记录，保留明确指定的 1000、4000 回滚点 |
| 遥控器冻结配置续训 | 45000 | 3.98 | Native 从 987 拍退至 134 拍，保留 40000 及其他主要对照 |
| Cube1 早期实验 | R12 6000、R13b 7500、R14 8000、R15c2 8000、R17 15000、R18 13509 | 36.43 | 前五项为已被取代的末轮，R18 使用有 J1 惩罚错误的旧实现 |

保留 R16 双倍慢速、R20 和 R21 相机基线、R22 及之后的部署实验、其他轨迹和未完成的相对位姿实验。各项数值独立四舍五入。移除的 Replay 无法由清单还原。对应模型仍在，可做评估，但旧版 latest_checkpoint.json 只表示当时保存的状态，不能凭该文件判断原位续训是否可用。

删除前核对了 13 个模型的 SHA-256 和实验记录，并排除 Git 跟踪、共享硬链接、指向候选文件的压缩包符号链接及可见在用文件。删除后复查 DexGym 保留的 119 条压缩 Replay 路径（81 个不同文件）及核查范围中的 3194 条 .pt 路径，设备号、inode、大小和修改时间均未变。未重新加载训练状态。

训练机明细在主工作树的 `artifacts/bimanual_hoi_s0/`，文件前缀为 `cleanup_20261215_old_replay`，后缀分别为 `.plan.json`、`.retained.json` 和 `.changes.jsonl`。

## 固定手筛选与早期 Wholebody 中间模型清理（16 时 01 分，UTC+8）

本次共移除 112 个文件，按实际分配块计释放 29.70 GiB。系统盘可用空间从 161.99 GiB 增至 191.69 GiB，使用率从 91% 降至 89%。

| 范围 | 文件数 | 释放 GiB |
|---|---:|---:|
| 固定手筛选旧版 results 和 verified 的 train、validation、test 数据包 | 24 | 20.68 |
| Wholebody 旧版中间模型，分别为 wholebody_s0 29 个、wholebody_s0-1 57 个、wholebody-s04 2 个 | 88 | 9.02 |

- 对 S02、S03 的 6° 和 8° 版本按数据划分、父片段及帧区间核查。final 覆盖旧版保留的全部源帧区间。各版本筛选边界和包内容有差异，旧版数据包现已不可直接加载。保留筛选清单、逐帧验证结果、参考分片和整个 final。清理前后 final 的 12 份数据包 SHA-256 均与清单相符，S02 和 S03 默认入口仍指向 final 的 8° 版本。
- 已知限制是清理前 S02 两档清单合计有 12,191 条外部引用的路径不存在，涉及 4,680 个去重路径。它们位于此次清理范围之外。数据包校验不证明外部源文件可用。
- 178 个候选中保留了选模记录涉及的 7 个模型、额外契约涉及的 5 个模型，以及 78 个未确认的模型。删除范围只含数字编号的中间学习器文件，保留首尾轮次、model_final.pt 和独立 Actor。对应的中间学习器状态无法直接恢复。
- 复核删除清单无残留，18,969 个保留路径的设备号、inode、大小、修改时间、链接数和已分配块数均未改变。未启动训练或实机程序。

逐文件清单在 Ubuntu 主工作树 `artifacts/bimanual_hoi_s0/` 下，前缀为 `cleanup_20261215_wholebody`，后缀分别为 `.banks.json`、`.models.json`、`.preflight.json`、`.removed.jsonl`。清单仅用于审计。

## 2026 年 12 月 17 日 · A13 和 Cube1 历史 Replay

14 时 09 分只清除确认的两批压缩 Replay。实际释放 121.74 GiB，系统盘可用空间从 14.93 GiB 增至 136.67 GiB。容量按已分配块统计，训练机仍有其他写入。

| 位置 | 移除的轮次 | 份数 | 保留的完整恢复点 |
|---|---|---:|---|
| smoke_teacher02 | 500、560 | 2 | 仅留模型及记录 |
| teacher04_smoke | 5530 | 1 | 仅留模型及记录 |
| teacher01 | 500、1500、2000 | 3 | 1000、2280 |
| teacher02 | 500 至 4500，每 500 轮 | 9 | 5000、5500、6000 |
| R30 correction | 15000、16000 | 2 | 15500、16500 |
| R31 palm error | 15000、15500、16000 | 3 | 16500 |

第一批 15 份释放 78.33 GiB，第二批 5 份释放 43.41 GiB。Teacher03 和 Teacher04 的 6000、8500 恢复点各自保留。R27 第 15500 轮部署控制器的 SHA-256 前 16 位仍为 `42a907a8ebf07182`。

清理前检查了文件身份、链接数、Git 跟踪状态和可见进程占用。清理后核对了 20 个目标均已移除，124 个保留文件的路径和元数据不变，含 55 个独立 Actor 和 13 份 Replay。未试跑这些历史恢复点。已删除轮次仍可加载模型评估，无法精确恢复原采样缓冲区。两组冒烟测试的历史 latest_checkpoint.json 也不再结对提供 Replay。

在跑的 O1 训练位于另一目录。O179 结束日志为 `DONE R1 4000 3900 33030144`，4000 轮学习器和 Replay 的解压数据流 SHA-256 均与各自清单一致。队列已启动 O179 的评估和 R179 训练。清理未向训练进程发送任何信号，也未写入这些实验目录。

Ubuntu 主工作树 `artifacts/bimanual_hoi_s0/` 下的 `cleanup_20261217_stage1_r30_r31.plan.json` 和 `cleanup_20261217_stage1_r30_r31.removed.jsonl` 分别记录清单和逐文件执行结果。

## 2026 年 12 月 17 日 · 第三批 Wholebody 和遥控器历史训练

14 时 40 分（UTC+8）按用户确认的清单删除 292 个文件。按磁盘分配块统计释放 43.097 GiB，可用空间由 135.78 GiB 增至 178.87 GiB，使用率从 93% 降至 90%。

| 训练目录或分支 | 已清理 | 文件数 | 释放 GiB |
|---|---|---:|---:|
| Wholebody S0-1 的 `thumb_15h_2026-11-16` | smoke 测试的完整学习器 | 150 | 18.027 |
| Wholebody S0-2 的 `hand4_r5m5_30k_X80dlQjh` | smoke 测试的完整学习器 | 92 | 11.193 |
| 以上两组的正式训练 | 与编号模型张量一致的 `model_final.pt` 副本 | 48 | 5.908 |
| 遥控器 V1-G next_steps E2C | 6000 轮 Replay | 1 | 3.987 |
| 遥控器 V1-G round3 E3A | 6000 轮 Replay | 1 | 3.982 |

48 对正式模型逐对核对了张量条目、大小、CRC 和张量数据流 SHA-256。序列化元数据仅保存耗时 `wall_seconds` 不同。保留了对应的编号文件，旧脚本显式加载这些 `model_final.pt` 时需改用编号路径。短测保留独立 Actor 及测试结果，已删除的学习器不能再原样续训。E2C 和 E3A 的 6000 轮模型、Actor、日志和评估均在，历史清单中的 Replay 路径已失效，无法精确恢复原采样缓冲区。E1 1000、E2A 4000、E2B 6000、E3B 599 的模型和大容量 Replay 均保留。

删除前排查了 Git 跟踪、可见进程占用、链接和文件身份。删除后复查四个目录下其余 91,549 个文件条目的路径和元数据，含 896 个 Actor 文件条目，均与清理前一致。没有重新加载历史实验训练状态。R179 同一训练进程从 1725 轮推进至 1775 轮，期间记录了 1750 轮保存。未操作其训练目录或进程。

Ubuntu 主工作树的 `artifacts/bimanual_hoi_s0/cleanup_20261217_stage3.plan.json` 记录删除范围、保留清单与重复模型的对应关系，`cleanup_20261217_stage3.removed.jsonl` 记录实际移除项。清单 SHA-256 为 `4e613f94c06007bcfeabc967084acb5a4c4795a9fa13eeb42622dde20d354559`。

## 2026 年 12 月 17 日晚 · 三批历史文件清理

22 时 27 分至 22 时 31 分，按用户确认范围直接移除 2,541 个旧文件，释放 76.691 GiB。另有 453 份文件经 Zstandard 无损压缩，净释放 8.975 GiB。按文件分配块共释放 **85.666 GiB**（91,983,499,264 字节）。复核时系统盘可用 142.51 GiB。GT8 期间独立写入了 30000 轮检查点，其训练与自动保留脚本引起的空间变化不计入此数字。

| 范围 | 处理情况 | 净释放 GiB |
|---|---|---:|
| 旧 SDK 和控制器 | 只清理 6 个旧 build 中的单链接文件，保留安装、备份和 active-build | 3.091 |
| 12 月 8 至 10 日临时性能测试 | 清除 11 份旧 Replay 和 2 份原始 Trace | 8.069 |
| stage1_realrgb/cache | 清除 original.u8 和 prefix.f16，保留索引、模型、录制与结果 | 8.113 |
| Wholebody S0-1 / S0-2 | 清除 25 和 82 个中间学习器，保留各组首末、筛选出的引用点及独立 Actor | 13.126 |
| 相对位姿实验 | 只移除 relobs_a2 的 16500、20000，relobs_b2 的 15500、20000，relobs_scratch 的 12500 轮 Replay | 44.293 |
| V1-E.3 | 无损压缩 57 个训练分片，保留模型、开发集、资格集、预测及验收记录 | 1.197 |
| teleop_ws/.validation | 无损压缩 323 个 CSV、72 个 JSONL 和 1 个 NPZ。另 160 个文件未省足 10% 空间，原样保留 | 7.779 |

删除前检查文件路径、链接、Git 跟踪状态及可见进程占用。复核 85,655 个保留条目的路径及元数据，包括 R27 15500 的模型、Actor 与 Replay。三个 relobs 目录共享的 7000 轮 Replay 硬链接仍在。五个已清理轮次的模型和 Actor 仍能用于评估，原 Replay 无法精确恢复，旧 latest_checkpoint.json 里的这些 Replay 路径已失效。旧 Wholebody 中间点仅保留 Actor，不能从那些被清理的学习器原样续训。没有做加载续训测试。

### 数据恢复

RGB 缓存生成入口为 `docs/experiments/s0_rgb_direct_20261216/ab_1217/stage1_realrgb/original.py`。清理前检查了 42 段对应的 6,270 帧源文件、前置数据和视觉权重路径。本次未重新生成缓存。

V1-E.4 复核仍会读取 V1-E.3 的 d0_train 与 d1_extra。压缩件在原文件旁加 `.zst` 后缀，已验证解压数据流的 SHA-256 与原文件相同，训练分片还与采集清单比对。需要按原路径读取时，先确保空间充足，再用 `zstd -dk -- 文件路径.zst` 还原相应文件，保留压缩件。验证记录同样处理。按组还原示例为

```bash
cd ~/dexgym/artifacts/bimanual_hoi_s0/v1e3_seed49
zstd -dk -- d0_train/shard_*.pt.zst d1_extra/shard_*.pt.zst
```

逐文件记录在 Ubuntu 的 `~/dexgym/artifacts/bimanual_hoi_s0/cleanup_20261217_evening/`。其中 `delete.plan.json` 和 `deleted.jsonl` 记录清除范围与执行结果，`archive.plan.json` 和 `archive.done.jsonl` 记录压缩选择、原路径和校验值，`summary.json` 记录分类统计与清单哈希。没有修改训练进程或 GT8、R179 的文件。R179 与 old_cross 在清理前已处于 T 状态。

## 2026 年 12 月 17 日 23 时 · 日志无损归档与系统盘读错

本轮已暂停，等待健康的备份盘。23:13 至 23:18 以低优先级单线程执行 Zstandard 压缩。完成的 886 份日志原占 13.059 GiB，净释放 9.694 GiB。每份在移除原文件前均已核对解压流大小及 SHA-256，事后按清单复核了归档元数据。已抽取一份日志在临时目录实际还原并验证内容和修改时间。

| 类别 | 已归档 | 保留原件 | 未归档 GiB |
|---|---:|---:|---:|
| DexGym 旧训练日志 | 77 | 0 | 0 |
| Wholebody 历史评估日志 | 710 | 0 | 0 |
| ROS 旧日志 | 99 | 36 | 0.895 |
| 旧遥操作 MCAP | 0 | 15 | 81.182 |
| 数据库历史备份 | 0 | 9 | 28.428 |

23:18:35 读取 `~/.local/state/dex-runtime/startup-services/runs/viewer/20261028T121932-ea1b615c/console.log` 时返回 EIO，内核记录 NVMe critical medium error。该文件的原件保留，旁边 13 字节的 `.zst.partial-20261217` 是未完成片段，不能用于恢复。自本次开机以来至检查时，日志有 521 条此类读错，涉及 152 个不同报告起始扇区地址。UDisks 读取的 SMART 累计 media_errors 为 84674，计数不等于损坏文件数。未对盘做全盘测试或修复。未改动 GT8、R179 或其他训练进程。

按用户决定保留未归档的全部 60 份原件，合计 110.504 GiB。只复核了这些文件的路径和元数据，未确认它们均可完整读取。正式数据库元数据未变。当前压缩包仍在同一块系统盘上，缺少异盘备份。优先在健康介质上保护重要数据，再考虑剩余归档，不自动续跑。

归档清单在 Ubuntu 的 `~/dexgym/artifacts/bimanual_hoi_s0/archive_20261217_logs_mcap_db/`。其中 `plan.json` 为原计划，`events.jsonl` 的 archived 事件记录已完成文件与原始内容 SHA-256。该事件文件 SHA-256 为 `6fe40a4bd4b2e12e2b58ae95f91132a2caa28070a4715bf3f9a5baf72ac69ed1`。同目录的 `restore.py` 默认只预览，支持 `--group dexgym`、`--group wholebody` 或 `--group ros`。加 `--restore` 会在原路径还原且不覆盖已有文件，当前暂停期间不执行。迁移时请将清单和旁存的 `.zst` 文件一并备份。

## 2026-12-20 渲染缓存和 GT 中间训练状态

本次按清单删除 43 个文件，合计释放 13.292 GiB（按已分配块统计）。系统盘普通用户可用空间由 50.02 GiB 增至 63.31 GiB，使用率由 98% 降至 97%。

| 范围 | 删除数量 | 释放空间（GiB） | 保留内容 |
| --- | ---: | ---: | --- |
| 四组 12 月 18 日的渲染缓存 `*.render.npy` 和 `*.full.npy` | 16 | 6.030 | 对应 15 份不同的 NPZ，视频和图表。两份缓存共用一个结果文件 |
| GT 中间训练状态 `checkpoint_NNNNN.pt` | 27 | 7.262 | 同轮 27 个 Actor、各组首末检查点、最新恢复点和现存 Replay |

缓存来自 `tools/` 下的 `s0_gt12_d435_1218`、`s0_24zed1218`、`s0_camfk1218` 和 `s0_zedreal1218`。重新渲染时需要重建相应缓存。

删除的训练轮次如下，范围均按 1000 轮间隔列举。GT0 为 16500，GT2 为 20500，GT6 为 22500–28500，GT8 为 28500–34500，GT9 为 28500–30500，GT10 为 32500–34500，GT11 为 32500–36500。这些轮次都没有配套 Replay。保留的 Actor 可供推理，无法据此还原已删除轮次的完整优化器状态。GT2 另有 `recovery_21060.pt`，已保留。

删除前复核运行进程、可见文件占用、Git 跟踪、恢复记录和文件身份。删除后核对 43 项均已移除，185 项受保护文件的元数据不变，正在执行的评估进程仍在运行。未停止训练，未读遍大文件做内容校验。此前因介质读错暂停归档的 60 份原件未动。

逐项清单和删除记录位于 Ubuntu 的 `~/dexgym/artifacts/bimanual_hoi_s0/`，文件为 `cleanup_20261220_gt_render.plan.json` 和 `cleanup_20261220_gt_render.removed.jsonl`。清单 SHA-256 为 `4d4d33a564f31dc24066fc2502b40d7335f7a6e4cd6985cc1c4ba222ef829434`，删除记录 SHA-256 为 `bb24b0302185bd9ad4a64ea5c12bf36a61022206b8393c63af0d3fa9264eff14`。

## 2026-12-20 14:06 历史 Cube1 中间训练状态清理

系统盘普通用户可用空间在本批操作前为 49.11 GiB，操作后为 81.63 GiB，使用率由 98% 降至 96%。本批按分配块计释放 34,915,598,336 字节（32.518 GiB），不含当天凌晨清理的 13.292 GiB。

| 实验 | 删除的中间学习器 | 释放 GiB |
| --- | ---: | ---: |
| relobs_a2、relobs_b2、relobs_scratch | 57 | 15.183 |
| Clip2 A 和 B | 10 | 2.690 |
| Teacher02 至 Teacher04 | 18 | 4.686 |
| GT12、GT13、GT14、GT16、GT17 | 37 | 9.959 |

仅处理没有配套 Replay、另有同轮独立 Actor 的旧版 `checkpoint_NNNNN.pt`。排除了各组首末、最近恢复点、已知的恢复来源和选用点。relobs、Clip2 和 Teacher 额外保留了按现有回放完整性和跟踪误差筛出的优先轮次。GT 保留了已有独立评估目录对应的检查点。保留 R29 全组、R27 第 15500 轮、GT16 第 53000 轮、所有 Replay、实验结果和原始数据。被清理轮次仍可使用 Actor 做推理，无法从已删学习器恢复其完整训练状态。

操作前核对了路径、链接、Git 跟踪、可见进程占用与选模记录。操作后确认 122 个目标路径均已移除，690 个保留文件的元数据均未变。未做大文件全盘读取、内容哈希或恢复训练测试。正在训练的 `m2_local2` 和它依赖的 `m2_local/checkpoint_84000.pt` 均在清理范围外，清理后训练日志已推进到 84620 轮。系统盘之前发生过介质读错，原定等待异盘备份的 60 份原件保持原状。

Ubuntu 清单位于 `~/dexgym/artifacts/bimanual_hoi_s0/`。计划文件 `cleanup_20261220_cube_mid.plan.json` 的 SHA-256 为 `d460c8c63af03785d7eb9c7de3897c452fed3dae5b4a31c82e61d5ef2db26ebb`，删除记录 `cleanup_20261220_cube_mid.removed.jsonl` 的 SHA-256 为 `ee2258f22d89401987cc873c66f8c5bde2343524b9c495872cbcdce629436b87`。

## 2026-12-20 14:35 训练测速、视觉实验、测试文件和 Conda 缓存

仅执行已确认的前四项。清理前普通用户可用 72.18 GiB，完成后可用 84.06 GiB，实际净增约 11.88 GiB，使用率仍为 96%。原估算为 11.83 GiB，Conda 报的是包文件大小，文件系统还计入分配块、目录等开销。净增量也受并行训练写入影响。

| 范围 | 处理项 | 估计或按分配块统计的 GiB |
| --- | --- | ---: |
| 12 月 9 日加速实验 | 23 份无同轮 Replay 的测速学习器，保留对应 Actor 和测试记录 | 5.901 |
| 旧视觉实验 | DINO 和 simple 的 950 轮、BC 的 1800 轮 Replay，保留当轮模型及最新 1000、1000、1900 轮恢复点 | 2.051 |
| Smoke 及集成测试 | 两组第 40 轮的 4 个测试文件，另有 53 个临时 NPZ 和 PKL，保留 45 轮及正式实验数据 | 1.102 |
| Conda | 仅用 `conda clean --packages` 移除预演确认的 164 个未使用包，10 个登记环境未发现指向候选包的直接软链接 | 2.772 |

83 个目标文件已移除，Conda 清理返回成功且与预演一致。复核 2966 个保留文件及其余 244 个包目录元数据未变。R16 和 R20 至 R23 的五份历史 Replay 未动。被删学习器或 Replay 对应的旧状态无法原样续训。当前 M2 训练未暂停，日志从检查时的 86972 推进至 87311 轮。没有重载模型验证。

系统盘在 14:34:40 至 14:35:10 期间记录 26 条介质读取错误，涉及 15 个不同请求起始扇区地址。首条早于本批文件删除。现有内核日志无法确定涉及哪些文件。文件元数据检查无法验证内容的完整性，避免全盘扫描，优先将重要成果备份到健康介质。待异盘备份的 60 份原件未动。

Ubuntu 明细位于 `~/dexgym/artifacts/bimanual_hoi_s0/`，共同前缀为 `cleanup_20261220_speed_tests`。以下为对应 SHA-256。

- `.plan.json` `bff2c4bc33447f3770672d232d7be80012ef6758a367f874c58cff0ac47f09cf`
- `.removed.jsonl` `26def892fff67dcc5b39d9c8f89ec045d85ae5414a6dd12636f2287fcbd0c47a`
- `.conda.json` `ebc674d4c4c67725de6248dbac8e672954506dbe2d5b19855d5c6df07fcc204f`

## 2026-12-20 14:42 历史 A/B 测速和 Cube1 Replay 清理

按确认清单删除 9 个路径，对应 7 份 Replay，按磁盘已分配块去重后释放 45,955,813,376 字节（42.800 GiB）。操作前后系统盘普通用户可用空间由 83.78 GiB 增至 126.58 GiB，使用率由 96% 降至 93%。

| 实验 | 删除的 Replay 轮次 | 去重释放 GiB |
| --- | --- | ---: |
| 12 月 9 日 WM 加速 A/B 对照 | A、B 各 24000，包含 paired_h8 中各自的硬链接 | 7.968 |
| R16 arm_x2 | 12000 | 6.208 |
| R20 camera_ft、R21 camera_scratch | 16000、6000 | 14.313 |
| R22 v3abd_scratch、R23 v3abd_smooth | 8000、12000 | 14.311 |

保留同轮训练模型、Actor、日志、评估和实验结果。上述 9 个目录的原始 `latest_checkpoint.json` 保持原样，其 Replay 条目指向已移除文件。使用保留模型进行推理和评估时请直接指定模型或 Actor，以上轮次不能再用本地原 Replay 精确续训。未处理 R27、GT16、当前 M2 训练和其他 Replay。

删除前核对过文件身份、所有硬链接、Git 跟踪和可见进程占用。删除后确认目标路径无残留，843 个保留文件的元数据无变化，M2 训练日志从 87805 推进到 87943 轮。未做大文件内容校验或恢复训练测试。

Ubuntu 逐项记录位于 `~/dexgym/artifacts/bimanual_hoi_s0/`，文件前缀为 `cleanup_20261220_cube_replay_4280`。

- `.plan.json` SHA-256 为 `4d908c066dd3989cac45f9f10697eb665cf6cf725df6289b104e12e374357fab`
- `.removed.jsonl` SHA-256 为 `f43ce5799cb4ff369d3acf9578351dfee0459277e094750e7a9869f1e7ae11fc`

## 2026-12-20 14:51 R28、旧视觉训练分片和集成测试清理

本批按确认清单移除 330 个单链接文件，按文件分配块统计共释放 23,551,614,976 字节（21.934 GiB）。操作前后系统盘普通用户可用空间由 126.57 GiB 增至 148.50 GiB，使用率由 93% 降至 92%。

| 范围 | 文件数 | 释放 GiB | 保留内容 |
| --- | ---: | ---: | --- |
| R28 第 17500 轮 Replay | 1 | 8.706 | 17500 轮模型和 Actor、选模记录中最优的 16500 轮模型、Actor 和 Replay |
| S1-A_s2000 的训练分片与快照 | 150 | 6.860 | r00 至 r03 的模型与 Student、评估和日志 |
| S1-D_s1000 的训练分片与快照 | 176 | 6.092 | r00 至 r04 的模型与 Student、评估和日志 |
| itest_data/rounds 中 r00、r01、r02 的测试学习器 | 3 | 0.276 | 对应 Student、测试指标及初始化文件 |

R28 原始 `latest_checkpoint.json` 中第 17500 轮的 Replay 路径已失效。需完整恢复时，选用第 16500 轮。两组旧视觉实验如需原流程续训，需先重新采集或恢复训练分片和快照。未清理 S1-D_s1000_r3 与 S1-D_s1000_r8 的共享分片、其他实验的正式训练数据、RSL-RL、GPU 缓存和 M2 训练目录。

清理前核对文件身份、链接、Git 跟踪状态及可见进程占用。清理后确认 330 个目标路径无残留，1825 个保留文件元数据未变。训练进程持续运行，M2 日志从 88593 推进至 88731 轮。考虑系统盘已有介质读错记录，未对大文件执行内容校验或实际恢复测试。

Ubuntu 逐文件记录位于 `~/dexgym/artifacts/bimanual_hoi_s0/`，文件前缀为 `cleanup_20261220_r28_s1_test`。

- `.plan.json` SHA-256 为 `47cd4056f56738c1463efecba4d3feae4024dcf783b529fb8ad15e468c8c59fc`
- `.removed.jsonl` SHA-256 为 `62300bd81666f36dd2a6485bb295236e38ef5037c0ba2b205f9ed2fc82ac3204`

## 2026-12-20 15:00 · R26、Clip2 和 R27 的 4 份旧 Replay

- 仅清除 `r26_contact` 9500、10000，`clip2_b` 10000 和 `r27_pose` 16000 的 `checkpoint_*.replay.pt.zst`，实际占用合计 37,372,485,632 字节（34.81 GiB）。操作前后根分区可用空间从 148.22 增至 183.03 GiB，使用率降至 90%。
- 上述轮次的模型、Actor 和实验记录保留，无法使用已清除的 Replay 精确续训。保留 R26 11500、12000，Clip2 9500，R27 13000、15500 的模型、Actor 和 Replay。Clip2 与 R27 原有 `latest_checkpoint.json` 仍指向 10000 与 16000，精确恢复时需显式选择保留轮次。
- 删除前核对路径、文件身份、链接数、Git 跟踪状态以及可见的同用户进程占用，未发现冲突，有 6 个进程的部分信息受限。清理后核查 3,835 个保留文件，元数据无变化，未加载大文件。M2 `m2_local2` 进程 450380 持续运行，日志从 89355 推进至 89555。14:57:49 至 15:00:16 未查到新增的内核介质或文件系统报错，原有磁盘风险仍在。
- Ubuntu 清单与操作日志位于 `artifacts/bimanual_hoi_s0/cleanup_20261220_r26_clip2_r27.{plan.json,removed.jsonl}`。清单 SHA-256 为 `a934e0229c705b103ef5ec6a63d71f559c500685ccc21b29f030750f8226834f`，操作日志 SHA-256 为 `faa7c8fd0d931754c61fec247001d6f33cca85d25b74d7917aacf5ec012c13ab`。

## 2026-12-20 15:12 · 余量复查与候选清单（未删除）

根分区使用率 90%，普通用户可用约 182.9 GiB。M2 训练进程 450380 的日志从 90112 推进到 90666，未暂停或修改训练。以下均为待确认的占用估计。

| 候选范围 | GiB | 影响 |
| --- | ---: | --- |
| 旧临时工作目录内四组 Wholebody 测试构建产物、独立编译缓存、GT16 三个 aborted 目录的 gpu_jobs.pkl | 2.60 | 仅考虑目标文件、静态库、测试二进制、临时缓存和中断任务文件。保留源码、日志和完成轮次，后续按需重建 |
| 12 月 8 至 10 日 shell10、smoke 系列的 10 份临时学习器 | 2.29 | 各有独立 Actor，均无同轮 Replay。清除将失去这些短测试的训练状态 |
| Teacher02 5500 轮 Replay | 6.11 | Native 完成 515/1698，5000 和 6000 轮均完成 1698/1698，保留两处完整恢复文件 |
| R29 相对位姿实验 12000 轮 Replay | 8.68 | Native 完成 463/934。保留 14500 轮（R30、R31 的共同来源）与 16000 轮（612/934） |

候选合计约 19.68 GiB。两个 Replay 对应的训练模型和 Actor 均在，若移除 Replay 会失去这两轮的精确续训能力。按已分配块核算，候选均为单硬链接。可见同用户进程未发现直接引用，7 个进程有信息受限。未做大文件哈希或加载验证。若后续执行需重新检查占用和恢复依赖。

排除 M2、GT16 正式模型和训练分片、原始录制、数据库备份和已有保留点。GT16 的 S1 训练分片与快照约 16.79 GiB，其中 r00 被三组固定手实验各以 38 条软链接引用。uv 缓存约 5.95 GiB 有第二个硬链接，不计作释放量。

15:09:16 到 15:10:41，系统盘再次报告 13 条 critical medium error（READ），涉及 7 个不同起始扇区地址。无法据此确定文件归属，已停止扩大扫描。建议先异盘备份并验证关键恢复文件。

## 2026-12-20 17:34 · 已清理上次核准的四项

按分配块统计，共移除 11,795 个单链接文件，合计 21,134,712,832 字节（19.68 GiB）。操作前后普通用户可用空间从 180.90 增至 200.58 GiB，根分区使用率从 90% 降至 89%。

| 范围 | 文件数 | GiB | 保留内容 |
| --- | ---: | ---: | --- |
| 329 个构建产物、11451 个独立编译缓存文件、3 个中止任务的 gpu_jobs.pkl | 11783 | 2.60 | 源码、测试日志、完成的训练数据及全部 401 个 GT16 S1 分片和快照 |
| 早期 shell10 和 smoke 测试学习器 | 10 | 2.29 | 同轮的 10 个独立 Actor 和实验记录 |
| Teacher02 第 5500 轮 Replay | 1 | 6.11 | 同轮模型、Actor、评估和 5000、6000 轮恢复点 |
| R29 第 12000 轮 Replay | 1 | 8.68 | 同轮模型、Actor、评估和 14500、16000 轮恢复点 |

移除 Replay 的两轮无法再从原本地 Replay 精确续训。两个 latest_checkpoint.json 仍对应保留的 6000、16000 轮。短测试学习器的优化器状态已移除。

删除前重新核对各类文件数和分配块、路径与文件身份、模型与 Actor、可见同用户进程占用及训练启动参数。未发现占用，6 个系统或桌面进程的部分信息受限。删除后确认目标路径均不存在，10,434 个保留文件的元数据无变化。M2 的 m2_local2 进程 665607 持续运行，日志从 103020 推进到 103213。17:32:39 至 17:34:37 内核日志未发现新增介质或文件系统错误。历史读错风险仍在，未进行大文件内容校验或实际恢复测试。

Ubuntu 清单和逐文件日志存放于 `~/dexgym/artifacts/bimanual_hoi_s0/`，文件前缀为 `cleanup_20261220_build_smoke_t2_r29`。

- `.plan.json` SHA-256 为 `6e6f09852014d2f469eb9f6f7d3f5996b3df544b161f7f10f21730df241f78c9`
- `.removed.jsonl` SHA-256 为 `8a49113df246e58315e7ace24a119ad1db1134840bf098f76f9b3b9012068479`

## 2026-12-20 17:44 · 恢复点轮换后复查（未删除）

根分区普通用户可用约 200.58 GiB，使用率 89%。M2 进程 665607 从 103696 轮推进至 104107 轮。在 104000 轮保存期间，可用空间短暂降至约 191.41 GiB，随后恢复。m2_local2 的 latest_checkpoint.json 已指向 104000，目录仅一份 9.17 GiB Replay。该目录、m2_local 和 GT 系列都排除在候选范围外。17:35:43 至 17:44:43 内核日志没有新增匹配的介质或文件系统错误，仍需优先异盘备份。

| 可选项目 | 文件数 | GiB | 保留范围及代价 |
| --- | ---: | ---: | --- |
| 用户 npm 下载缓存 `~/.npm/_cacache` | 1532 | 0.471 | 最近写入 10 月 20 日，清理后离线安装可能缺包 |
| V1-G 五组 1 至 2 轮测试的第一轮学习器和配套 Replay | 10 | 0.596 | 保留各轮 Actor、指标和第 2 轮完整恢复文件 |
| 早期视觉测试的旧恢复文件 | 7 | 0.275 | 保留各组最新完整恢复文件、Actor 和指标，排除 A13 工作目录 |
| R29 相对位姿实验的低完成度中间学习器 | 12 | 3.196 | 均无配套 Replay，保留独立 Actor、评估、已标记选用的模型和现存恢复点 |

前三项合计约 1.34 GiB。含 R29 合计 4,872,970,240 字节（4.54 GiB）。清除学习器会丢失对应轮次的优化器和训练状态。

- V1-G 范围为 `v1g_next_steps_seed49` 下的 qualification_smoke_e2c、qualification_smoke_gravity_v2 以及 `v1g_round3_seed49` 下的 smoke_e3a、smoke_e3b_series、smoke_e3c_v2。只列 checkpoint_00001.pt 和 checkpoint_00001.replay.pt.zst。
- 视觉测试位于 `tools/s0_rgb_qz_20261216/`。只列 simple_r23_1217/checks/mini 第 4 轮、relation_dino_v1/checks/verify 第 2 轮的 learner.pt 和 replay.pt，以及 checks 下 d1、r1、g1 第 2 轮的 replay.pt。另有进程工作目录在 full_a13_1217，未发现指向上述测试目录的进程。
- R29 按首帧完成不足 400/934 拍、排除首轮、三份 rank.json 的 retain 记录和 retained 标记筛选，仅列 1000、1500、2000、3000、4000、4500、5000、6000、8500、9000、11500、14000 轮。12000 轮模型仍保留，原 Replay 已在前一批移除。14500 和 16000 轮模型及 Replay 不动。

另有 stage1_dino_hi/geometry 的 13 份灰度裁剪缓存约 3.51 GiB。生成脚本和索引仍在，仅抽查每段首张源图路径，尚未验证全部帧可重建。临时发布库的 46 份 NPZ 约 0.64 GiB，清单与正式库相同且同名文件大小一致，未核对内容哈希。两项都暂留。旧 V3 的 rgb.u8 约 4.70 GiB，其直接依赖 cache/original.u8 已缺失，也暂留。

按已分配块统计，四项候选均是单链接普通文件，未见候选被同用户可见进程打开或映射。7 个进程部分信息受限。若执行需复核文件身份、占用和恢复依赖。本轮仅更新记录。

## 2026-12-20 17:53 · 已清理上次核准的四项

按分配块统计，仅移除上节列出的 1,561 份单链接文件，共 4,872,970,240 字节（4.54 GiB）。清理前后普通用户可用空间由 200.57 GiB 增至 205.11 GiB，根分区使用率仍为 89%。

| 范围 | 移除文件数 | GiB | 保留内容 |
| --- | ---: | ---: | --- |
| npm 下载缓存 | 1532 | 0.471 | 已安装软件和项目文件。缓存缺失时需联网重新下载依赖 |
| V1-G 五组短测试 | 10 | 0.596 | 各轮独立 Actor、第二轮恢复文件和实验记录 |
| 早期视觉实验 | 7 | 0.275 | 各组最新恢复点、Actor、日志和评估。未动 A13 |
| R29 中间学习器 | 12 | 3.196 | 全部独立 Actor、评估、选模记录指定的模型及第 14500、16000 轮 Replay |

已移除学习器的优化器状态、对应测试 Replay 无法原样恢复。未处理 DINO 灰度缓存、旧 RGB 缓存、发布库副本、GT16 共享分片或 M2、Stage 2 任务目录。

删除前核对文件身份、链接、占用、实验目录 Git 跟踪和恢复依赖。未发现可见进程占用目标文件，执行时有 7 个进程的部分信息受限。删除后确认目标路径全部移除，7,633 份保留文件的元数据均未改变，包括 47 份 Actor。M2 进程 665607 未中断，日志从 104800 推进至 104983。17:51:58 至 17:53:51 没有新增匹配的内核磁盘错误，历史介质风险仍在，未做大文件内容校验或加载恢复测试。

Ubuntu 逐项记录位于 `~/dexgym/artifacts/bimanual_hoi_s0/`，文件前缀为 `cleanup_20261220_npm_v1g_vision_r29`。

- `.plan.json` SHA-256 为 `8137854dd8c4df5913452930933a024097bff0d7b1883568a339dd6424fb155d`
- `.removed.jsonl` SHA-256 为 `48e1065149c4a84bbe98b8c14a655256017f8371f488bae06666bff270d56282`

## 2026-12-20 18:01 · 小型清理候选和视觉源帧核对（未删除）

当前可用约 204.82 GiB，使用率 89%。M2 日志从 105210 推进至 105654，已观察到 105443 轮恢复文件，未干预训练。17:55:00 至 18:01:13 没有新增匹配的介质或文件系统报错。只检查文件元数据、目录依赖和必要索引，未通读大文件或做磁盘压力测试。

| 范围 | 文件数 | GiB | 清理后影响 |
| --- | ---: | ---: | --- |
| `~/teleop_ws/build` 下 CMakeFiles 目录内的单链接 .o 文件 | 576 | 0.609 | 下次构建时重编译，源码目录均存在 |
| `~/Downloads` 内的 Miniconda3-latest-Linux-x86_64.sh、google-chrome-stable_current_amd64.deb、sogoupinyin_4.2.1.145_amd64.deb | 3 | 0.414 | 已安装程序保留，重装时需要重新取得安装包 |
| `/var/crash/_opt_google_chrome_chrome.1000.crash` | 1 | 0.151 | 失去这次 Chrome 崩溃转储 |
| `~/teleop_ws/log/build_2026-*` 中 12 月前写入的单链接 .log 文件 | 4733 | 0.139 | 失去旧构建过程日志，保留 12 月和最新构建记录 |

合计 5,313 份候选，按分配块统计为 1,409,781,760 字节（1.31 GiB）。可见同用户进程未发现打开或映射目标文件，8 个进程的部分信息受限。未发现指向候选的安装链接。排除全部 .a 文件，其中 5 个仍被安装目录引用。保留驱动、Wuji 和 MuJoCo 安装包、原始数据、系统日志、训练目录及全部实验成果。GRAB 下载包与 data/raw/grab 的编号不同，不能当作重复件。Docker 仅报告 20.48 kB 可回收构建缓存。

另有 8.21 GiB 图像缓存待验证，不计入上述清单。13 个 DINO 灰度缓存占 3.51 GiB，按 geometry/data.py 复算需 5,886 张源图。V3 的 rgb.u8 占 4.70 GiB，8,384 行对应 6,896 张不同源图，前 6,270 行的片段、源帧和时间索引与 cache/index.npz 对应。两组合并去重后共 10,609 个源图路径，均存在且非空。未校验图片解码及重建内容，V3 原脚本仍依赖已清除的 original.u8。保留两组缓存，优先在健康介质备份后再验证。

## 2026-12-20 18:09 · 旧构建文件与已验证可重建的视觉缓存

清理上节四项与两组视觉缓存，共 5,327 个文件，分配块合计 10,225,328,128 字节（9.52 GiB）。根分区普通用户可用空间从 204.80 增至 214.32 GiB，使用率从 89% 降至 88%。

| 项目 | 文件数 | 释放 GiB |
| --- | ---: | ---: |
| teleop_ws 的 CMake 编译中间文件、旧构建日志、三份安装包及 Chrome 崩溃转储 | 5313 | 1.313 |
| DINO 灰度缓存 | 13 | 3.509 |
| V3 RGB 缓存 | 1 | 4.701 |

未动原始图像、索引、安装目录、静态库、训练目录或评估结果。下次重新编译需重建 .o 文件，重装三款软件可能需要重新下载。旧构建日志和该次崩溃转储已移除。

18:06:48 至 18:09:09 使用单线程低优先级进程，从 10,609 个不同源图路径重建 14 份缓存。RGB 使用 v3/input.npz 的 8,384 行索引，前 6,270 行与 cache/index.npz 交叉核对，无需 original.u8。逐块比较 8,861,868,672 字节，含灰度文件的空白帧和 NPY 文件头，全部相同。保留源录制、索引和下方脚本即可重新生成，依赖 NumPy 1.26.4 和 OpenCV 4.11.0。

删除前核对文件身份、链接与可见进程占用，6 个进程的部分信息受限。删除后确认目标均已移除，复核 9,354 个保留文件的元数据无变化，其中包括 137 个 .pt 文件。M2 进程 665607 持续运行，日志从 105971 推进至 106436。18:04:25 至 18:09:52 未发现新增内核介质或文件系统错误。仍建议对原始数据和模型进行异盘备份。

Ubuntu 存档前缀为 `~/dexgym/artifacts/bimanual_hoi_s0/cleanup_20261220_build_visual_cache`。重建至新目录的命令如下。

```bash
cd ~/dexgym
prefix=artifacts/bimanual_hoi_s0/cleanup_20261220_build_visual_cache
ionice -c3 nice -n 19 ~/hoi_ws/hoi_mocap/envs/anyhand/bin/python -B "$prefix.restore.py" --out "$prefix.rebuilt"
```

输出的 HNN.npy 属于 stage1_dino_hi/geometry，rgb.u8 属于 stage1_realrgb/v3。原路径位于 docs/experiments/s0_rgb_direct_20261216/ab_1217。仅使用旧版读取器时需要把缓存放回对应位置。

| 审计文件后缀 | SHA-256 |
| --- | --- |
| .plan.json | `f2e3a8118fe9d93a752effbd484abeb030b0679c8a551c8c7b4cfdd2d6e8b14d` |
| .verify.jsonl | `aa54dbc88862614efc571efa235c727eb32c5edec0fe44388fa25f4661e07196` |
| .removed.jsonl | `4bd7c217eaa3e7a0f88f4204c235722cbd401dfa384bcd467b690ef79d85f571` |
| .restore.py | `38b8d9f2d2c187938966b08bddfed29a741b3680baa935c8dfda73edb95c77b5` |

<details>
<summary>14 份缓存的 SHA-256 校验清单</summary>

```text
6f576d061a5852cd0a06bc050299981d6ac8ec69805c0b95b1c40865efb150a7  H13.npy
aff063746b24dbb86d79fb722f070746110766e33c3f4b9a53b45131e18c8bae  H14.npy
0bfaf50bcec6a92df2064d36a2b4989784f36d0ded6584a499eec4a6952cb4ea  H15.npy
fdb544fbaa617caabc09a987e667b2b25c0fd93a7a6d9589eaf063c35f9d253a  H16.npy
cec8ff013946d055bdc467afc90804799d360750c44d272bbbab90427292fd9b  H17.npy
ccf38240e7d3890316a8226907be5e26d957234c9abcc4932ef4a4b2a4c66422  H28.npy
579c7b7482f824124af6dac40ea19901d0858b29a3bf4ab55b5432819d170cb9  H29.npy
319cad56fc97e5e6ab24951d57eaecfa4fef46e7f5d08ca53a703f8e09143695  H30.npy
3598bdc2379ef0d683ce724776436a8958274374bcef0416244d5d5cb343d65b  H31.npy
d9eed456d0e9a9a0e0b724ee0b2655effdbe871ff89183db029a2fac09f44c67  H32.npy
b33b56e2918fadecfa882047e9b28e28ad528b8997dfb05473aa5f3b11f6a436  H33.npy
94ba94828b2e789326545b087513ddfa0f7c8f109ca0575bfc0bbceb6b819ba3  H39.npy
be8c1a6c0a04e5a1ed82ddc059cf950e4876374b0fbe66576d2938f9a8e39ff7  H40.npy
b037d2310df7e072b84f369b7daba72f65c72351cc234986b754b57de4691f59  rgb.u8
```

</details>

<details>
<summary>核验与重建脚本存档</summary>

```python
"""Verify or reconstruct only the derived Dec 17 DINO and RGB image caches."""
import argparse
import csv
import hashlib
import io
import json
import os
import time
from pathlib import Path

for var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[var] = "1"
import cv2
import numpy as np

cv2.setNumThreads(1)
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--out", type=Path, help="New, empty output directory. Omit for byte comparison.")
parser.add_argument("--only", choices=["gray", "rgb", "both"], default="both")
args = parser.parse_args()
root = Path.home() / "dexgym/docs/experiments/s0_rgb_direct_20261216/ab_1217"
ws = Path.home() / "hoi_ws"
db = ws / "hoi_mocap/outputs/cube_trajectory_db_20261209"
clips = json.loads((db / "manifest.json").read_text())["clips"]
v3 = root / "stage1_realrgb/v3"
geo = root / "stage1_dino_hi/geometry"
if args.out:
    args.out.mkdir(exist_ok=False)
records = {}
sources = {}

def source(i, k):
    take = clips[i - 1]["take"].split("_")[-1]
    if take not in records:
        folder, = (ws / "recordings").glob("*-" + take)
        with (folder / "frames.csv").open() as stream:
            records[take] = [folder / r["rgb_path"] for r in csv.DictReader(stream)]
    if not 0 <= k < len(records[take]):
        raise ValueError("Invalid source index")
    path = records[take][k]
    s = path.stat()
    sig = (s.st_ino, s.st_mtime_ns, s.st_size)
    if sources.setdefault(path, sig) != sig:
        raise ValueError("Source changed during verification")
    return path

def image(path, mode):
    data = path.read_bytes()
    frame = cv2.imdecode(np.frombuffer(data, np.uint8), mode)
    if frame is None or frame.shape[:2] != (1080, 1920):
        raise ValueError(f"Failed to decode {path}")
    return frame[:800, 680:1480]

def gray_rows(i):
    with np.load(root / f"stage1_hve/cache/A{i:02}.npz", allow_pickle=False) as d:
        tick = d["tick"]
        idx = d["source"][:, -1]
    # The original open_memmap left unassigned frames zeroed at cut boundaries.
    shape = (int(idx[-1] - idx[0] + 1), 800, 800)
    header = io.BytesIO()
    np.lib.format.write_array_header_1_0(header, dict(descr="|u1", fortran_order=False, shape=shape))
    yield header.getvalue()
    used = set()
    for j, k in enumerate(idx):
        start = k if j == 0 or tick[j] != tick[j - 1] + 5 else idx[j - 1] + 1
        used.update(range(int(start), int(k) + 1))
    blank = bytes(800 * 800)
    for k in range(int(idx[0]), int(idx[-1]) + 1):
        if k in used:
            yield image(source(i, k), cv2.IMREAD_GRAYSCALE).tobytes()
        else:
            yield blank

def rgb_rows():
    # v3/input.npz includes every row, so no dependency on original.u8 or DINO inference.
    with np.load(v3 / "input.npz", allow_pickle=False) as d:
        idx, ids, ticks = d["src"], d["i"], d["tick"]
    with np.load(v3.parent / "cache/index.npz", allow_pickle=False) as old:
        for name, arr in (("src", idx), ("i", ids), ("tick", ticks)):
            np.testing.assert_array_equal(arr[:6270], old[name])
    if not (len(idx) == len(ids) == 8384 and ids.min() == 1 and ids.max() == len(clips)):
        raise ValueError("Unexpected segment index")
    for i, k in zip(ids, idx):
        crop = image(source(int(i), int(k)), cv2.IMREAD_COLOR)
        small = cv2.resize(crop, (448, 448), interpolation=cv2.INTER_AREA)
        yield cv2.cvtColor(small, cv2.COLOR_BGR2RGB).tobytes()

def process(path, chunks):
    dest = args.out / path.name if args.out else path
    digest = hashlib.sha256()
    length = 0
    with dest.open("xb" if args.out else "rb") as stream:
        for j, chunk in enumerate(chunks):
            if args.out:
                stream.write(chunk)
            elif stream.read(len(chunk)) != chunk:
                raise ValueError(f"{path.name} mismatch at chunk {j}")
            digest.update(chunk)
            length += len(chunk)
            if j % 32 == 0:
                time.sleep(0.04)
            if j > 0 and j % 1200 == 0:
                print(json.dumps(dict(progress=path.name, chunks=j)), flush=True)
        if not args.out and stream.read(1):
            raise ValueError(f"Extra data in {path.name}")
    print(json.dumps(dict(file=path.name, bytes=length, sha256=digest.hexdigest(),
                          mode="rebuild" if args.out else "verified")), flush=True)

if args.only != "rgb":
    for i in [13, 14, 15, 16, 17, 28, 29, 30, 31, 32, 33, 39, 40]:
        process(geo / f"H{i:02}.npy", gray_rows(i))
if args.only != "gray":
    process(v3 / "rgb.u8", rgb_rows())
for path, sig in sources.items():
    s = path.stat()
    if (s.st_ino, s.st_mtime_ns, s.st_size) != sig:
        raise ValueError("Source metadata changed")
print(json.dumps(dict(distinct_frames=len(sources), numpy=np.__version__, opencv=cv2.__version__)))
```

</details>

## 2026-12-20 18:18 · 临时轨迹、旧工作树与盘况复查（未删除）

18:12–18:18（UTC+8），根分区可用 214.32 → 214.19 GiB，占用率 88%。m2_local2（PID 665607）从 106694 推进至 107320，未暂停训练。18:18:27，nvme0n1 在同一扇区 1906814632 再报两条 critical medium error（READ）。此前的介质故障仍需处理，已停止扩展扫描。无法据此定位损坏文件。建议优先将最新恢复点、Actor、唯一原始数据和实验成果备份到独立健康设备，验证可恢复后再做大清理。同盘的另一份文件不能防止整盘失效。

### 经 SHA-256 复核的临时副本

每组 23 段，左右两套文件树中的人手和机器人 NPZ 均逐文件校验，双方及正式清单三者摘要一致，临时文件为独立单链接普通文件。仅列举 NPZ，排除其他内容。正式库位于 ~/hoi_ws/hoi_mocap/outputs/。

| 临时目录 | 保留的正式库 | 数量 | 分配字节 |
| --- | --- | ---: | ---: |
| /tmp/hoi_reference_publish.kT08BI/library | reference_trajectory_library | 46 | 686841856 |
| /tmp/claude-1000/s/261790750665/scratchpad/trimtest | reference_trajectory_library_v3_20261209_inhand | 46 | 676929536 |

两组合计 1.27 GiB。未见当前可检查的同用户进程占用，有 6 个进程部分信息不可读。若后续清理，应再次校验文件、使用情况与独立备份。另一个 /tmp/hoi-cube-publish.OFE1vcjD/run1 与 final 的 903 个普通文件中仅 641 个核实相同，排除整个目录，不计入建议。

### 可评估退役的历史检出目录

按单链接已跟踪文件实际分配块估算，不含 Git 公共对象库和缓存。下列工作树在本次检查中没有已跟踪改动、已暂存改动或缓存以外的未跟踪文件，未发现可见进程直接使用。仅凭 Git 索引中相同的对象 ID 和磁盘同尺寸文件判断其他检出位置存在对应版本，未对大模型做全盘复读。

- ~/dexgym_worktrees/wholebody_s0_precision_2026-11-13 约 0.15 GiB，81a28ac9 在分支 codex/wholebody-s0-tip-precision 上，保留分支及提交。
- 下表五份在 ~/dexgym/worktrees/ 下，合计 9.08 GiB。HEAD 均为游离状态，未找到包含相应提交的本地分支、标签或远端跟踪引用。对照主树和 5 份保留工作树，约 1.18 MiB 已跟踪内容未找到同 Git 对象和同尺寸副本。须先各自保留提交引用、验证独立备份与恢复能力，再评估是否用 Git 退役工作树。不能直接按目录删除。

| 历史工作树 | HEAD | 分配字节 |
| --- | --- | ---: |
| bimanual-hoi-depth-perf.bXBaXn | 31fb7345e8eb16b979a955cbf22b334c61c3053a | 1953832960 |
| bimanual-hoi-v1f | 3a3aac0fbde44c12a915fa0a67b2715e1ba5dc65 | 1903947776 |
| bimanual-hoi-v1g-round3-e3a | fa84143db95b99d13826bf6ed3782e9d9273cb37 | 1963126784 |
| bimanual-hoi-v1g-round3-series | d9969704fbfa04e1ebca2b4aa9e31ccadac46da1 | 1963192320 |
| cube1-gemv-bf16-20261210 | 078d48113932f9e30717900472f92c03fdffc305 | 1963634688 |

本轮候选上限约 10.50 GiB，实际清理 0。排除仍被进程使用的 v1g-campaign.xP3ll6、有本地改动的 v1f-reward-check 和 v1g-round3、全部训练恢复点和正式实验结果、待独立备份的原始录制及数据库。未改动训练或任何工作树的检出状态。

## 2026-12-22 01:35 · 清理旧双视角缓存并复核剩余候选

Ubuntu 根分区初检仅余 2.54 GiB，运行内存可用 115 GiB。没有清空系统页缓存、交换区或干预计算进程。上次登记的两个 /tmp 临时轨迹目录本次已不存在，未计为本次收益。00:25:57 内核再次记录 nvme0n1 扇区 1911321464 的介质读错误。01:20 至 01:35 在所查内核记录中没有发现新介质读错，仍需将唯一原件及重要恢复点备份到独立健康介质。

### 已完成

仅删除 ~/hoi_ws/hoi_mocap/outputs/heldout_test_20261220/v3_work/ 下 26a53b51、c0493151、e5e39315、e831278c 各一份 views_cache.pkl。释放 7,188,951,040 字节，约 6.70 GiB。删除前后根分区可用空间由 2.28 增至 8.97 GiB，01:35 复查为 8.72 GiB。

run_v3_clip.sh 与 refine_hoi_images.py 表明缓存可由双视角图像、索引、标定和分割结果重建。核对四组共 15,346 帧路径与 8 段结果，持有对应 .views.lock 并复核路径、文件身份、硬链接数及可见进程占用。初次检查发现 single_rgbd_20261222 实验引用 392e6e8f，删除前即停止，随后只清理其余四组，确认该组缓存未变。未改动录制、模型、Actor、Replay、轨迹、评估报告及视频。

### 后续复核，仅列候选

在 ~/hoi_ws/hoi_mocap/outputs/view_ablation_20261221/ 复核如下文件。可检查的同用户进程无直接引用，5 个进程部分信息不可读。所查实验目录未发现指向这些文件的软链接。按单链接文件的实际分配块统计。

| 文件 | 数量 | GiB | 重建条件 |
| --- | ---: | ---: | --- |
| takes/A_rgb、A_moge2、A_moge3 下 v3mono 系列的 primary_view_cache.pkl | 6 | 6.89 | refine_mono_images.py 可从已留存的 RGB、深度、掩码和 fused/motion.npz 重建。最终轨迹与报告另存 |
| runs 下 moge1、moge2、moge3、moge2_s50、moge3_s50 的六位帧号 .npy | 4785 | 18.49 | MoGe 网络推理产生的伪深度。保留 summary.json、尺度、生成脚本、权重及已生成的深度 PNG。按各组日志单帧中位耗时估算约 15 分钟推理，未计加载和排队 |

合计 25.38 GiB。核对输入路径、尺寸、帧数和输出存在性，未全量读取像素或跑重建测试，无法保证故障盘所有源数据都可读。清理前仍须复核占用。

上节 12 月 20 日登记的 Wholebody 检出目录及 5 个游离 HEAD 工作树仍在，共 9.23 GiB，未发现未提交变动或缓存外的额外文件。后五个提交仍无引用保护，优先保留并独立备份。两类候选累计 34.61 GiB，均未删除。排除仍在使用的 single_rgbd_20261222、392e6e8f 双视角缓存、重要权重和恢复点，不将 uv 缓存中已有硬链接的依赖计入可释放量。

## 2026-12-22 01:45 · HaWoR 解码帧与视角对比缓存复核（只检查）

01:39 根分区可用 8.40 GiB。检查期间 view_ablation_20261221/README_cleanup.txt 记录了另一次清理，移除 runs/moge2、runs/moge3 和 uv 缓存。两组共 3,150 张预测深度图已不在本次候选内。01:45:53 可用 18.74 GiB，仍在产生新数据。本次没有移除任何文件，没有停止任务。

以下路径相对 ~/hoi_ws/hoi_mocap/outputs/，按单链接文件的实际分配块核算。三项合计 19.94 GiB，先核对占用和独立备份，再考虑清理。

| 建议顺序 | 范围 | 数量 | 分配字节 |
| --- | --- | ---: | ---: |
| 1 | view_ablation_20261221/takes 下 A_rgb、A_moge2、A_moge3 的 v3mono 系列 primary_view_cache.pkl | 6 | 7393394688 |
| 2 | heldout_test_20261220/takes/010e9514 和 mono_trial/takes/{9a9f7fdb,d87060c7} 各自的 hawor/do_as_i_do/test3_rgb/extracted_images/ 数字编号 PNG | 5022 | 7232159744 |
| 3 | view_ablation_20261221/runs/{moge1,moge2_s50,moge3_s50} 的逐帧 .npy，保留所有摘要、尺度、权重、输入、报告及下游轨迹 | 1635 | 6784020480 |

HaWoR 调用 detect_track_video.py 从 input/test3_rgb.mp4 解码。8 个目录共 14,211 张图，各目录编号从 0 连续至视频帧数减一。ffprobe 帧数全部吻合，每段视频首帧与 0000.png 解码为 RGB24 后 SHA-256 一致，hands_raw.npz、all_hand_meshes.npz 及视频保留。仅抽查首帧，未证明视频全段可读。该脚本只要发现一张 PNG 就跳过解码，需要按完整序列处理。

另 5 组 HaWoR 目录（26a53b51、c0493151、e5e39315、e831278c、392e6e8f）共 9,189 张、12.35 GiB，被单相机或视角对比实验以软链接引用，暂缓处理。未发现可见进程直接打开候选文件，有 6 个进程的部分信息不可读。旧工作树 9.23 GiB 的状态与 12 月 20 日记录一致，5 个游离提交仍缺保留引用，不列入优先项。保留两个 M2 最新恢复点 86000、174000 和全部模型、Actor、录制、实验结果。01:37:48 至 01:45:53 查询未见新增介质读错，历史故障风险仍在。

## 2026-12-22 02:05 · 已清理核准的三组缓存

仅执行上一节前三项。按单链接文件已分配块统计，6,663 个文件释放 21,409,574,912 字节（19.94 GiB）。根分区普通用户可用空间在操作前后从 13.78 增至 33.72 GiB。清理前后的可用字节差与清单完全一致。

| 类型 | 文件数 | 分配字节 |
| --- | ---: | ---: |
| A_rgb、A_moge2、A_moge3 的 primary_view_cache.pkl | 6 | 7393394688 |
| 010e9514、9a9f7fdb、d87060c7 的 HaWoR 解码 PNG | 5022 | 7232159744 |
| moge1、moge2_s50、moge3_s50 的中间深度 NPY | 1635 | 6784020480 |

使用空闲 I/O 优先级和低优先级单线程 CPU 完整解码三段源视频，分别通过 1609、2292、1121 帧。保留输入视频、手部估计、权重、轨迹、评估报告及深度摘要。清理前两次检查可见进程与文件身份，8 个同用户进程部分信息不可见。操作后逐项复查目标残留为零，49 个保留文件元数据未变，包括 M2 的 86000 与 174000 各自的模型、Actor、Replay。5 组共享解码帧共 9189 张全部保留。未操作训练目录、Git 工作树检出或活动任务。清理后 A_r1 在两次查看时从 1266 推进至 1272，B_r1 从 1239 推进至 1245。

Ubuntu 逐文件记录在 `artifacts/bimanual_hoi_s0/cleanup_20261222_0205_caches.jsonl.gz`，SHA-256 为 `e4915b90b885f145c89bfe58cdbc090865070844001668fdcbebfb3957f2da08`。清单仅供审计。检查期间未见新增介质读错，历史硬盘故障风险依旧存在。

## 2026-12-22 02:19 · Cube1 新片段历史 Replay 复查（未删除）

根分区可用约 33.48 GiB。检查目录为 ~/dexgym/worktrees/cube1-newclip/artifacts/cube1_newclip/runs/。下列五项合计 38,533,144,576 字节，按实际分配块估算可释放 35.89 GiB。仅列出 .replay.pt.zst，不含同名完整模型、Actor、评估记录及其他文件。

| 优先级 | 相对文件名 | 分配字节 | 依据 |
| --- | --- | ---: | --- |
| 1 | a_mid/checkpoint_03500.replay.pt.zst | 9744257024 | 物理评估完成 5/66，7000 轮完成 65/66 |
| 1 | a_mid2/checkpoint_02750.replay.pt.zst | 9516486656 | 物理评估完成 3/66，8250 轮完成 63/66 |
| 2 | a_adapt/checkpoint_00250.replay.pt.zst | 5096333312 | 世界模型预热结束 |
| 2 | a_mid2/checkpoint_00250.replay.pt.zst | 5095600128 | 世界模型预热结束 |
| 2 | a_mid/checkpoint_00500.replay.pt.zst | 9080467456 | 世界模型预热结束 |

第一批 17.94 GiB，第二批 17.95 GiB。完成数取自 evals 下各版本 summary.json 的 total.complete 与 total.cases，仅表示当时的执行完成情况。删除 Replay 会失去从该轮原样恢复训练的能力，若仍要从预热结束时做分支对照，应保留第二批。五项均为独立普通文件，模型与 Actor 均在。所查实验目录、项目训练脚本及用户服务目录无指向这五份文件的软链接，可见进程未打开它们，7 个同用户进程部分信息不可查。仅核对元数据及记录，未重读大文件或尝试恢复。

13 份 Replay 中建议保留其余 8 份。五个运行的最新恢复点为 a_easy 1000、a_full 1218、a_mid 7000、a_mid2 8250、a_adapt 3763，合计 43.83 GiB。另保留曾用于续训的 a_full 1000、a_mid2 5500、a_adapt 2500，合计 26.64 GiB。本轮不计入其他实验共享的 5 组 HaWoR 解码帧（12.35 GiB）。

A_r1 和 B_r1 的参数与运行清单显示从零启动，使用轻量保存，未引用上述五个候选。两项训练仍在运行。02:07:47 至 02:19:08 未见新增介质读错误，历史故障风险仍在。执行清理前重新核对运行状态及恢复指针。

## 2026-12-22 02:24 · 已清理指定的 5 份 Cube1 历史 Replay

在 ~/dexgym/worktrees/cube1-newclip/artifacts/cube1_newclip/runs/ 中仅移除上一节列出的 5 份 .replay.pt.zst。涉及 a_mid 的 3500、500，a_mid2 的 2750、250，以及 a_adapt 的 250。合计释放 38,533,144,576 字节（35.89 GiB）。操作前后根分区可用空间从 33.04 GiB 增至 68.93 GiB，净增 38,533,124,096 字节。上述五轮的模型与 Actor 均保留，可继续评估，无法直接从这些轮次精确续训。

执行前复查文件身份、链接、可见进程、Git 跟踪、最新恢复指针和续训记录。7 个同用户进程的部分信息无法访问。清理后确认 5 个目标路径均不存在，121 个保留文件的元数据与清理前一致，包括 15 份模型、15 份 Actor、8 份 Replay 及 51 个评估文件。8 份 Replay 覆盖五组训练的最新恢复点及三个实际续训起点。未做大文件全量读取或恢复测试。A_r1 和 B_r1 的日志在两次检查中分别从 2103、2076 推进到 2158、2130，原有训练进程未暂停。该时段查询没有新增介质读错，仍建议独立备份关键恢复点。

Ubuntu 主工作树中的核对记录为 `artifacts/bimanual_hoi_s0/cleanup_20261222_0224_cube1_newclip_replay.jsonl`，SHA-256 为 `1bb46719a7d35a4bd2bf9023ae096eb52a6629d96b1e3bf8dd462f183020e7b2`，仅含操作与文件元数据。

## 2026-12-22 02:42 · 9 月至 12 月初旧文件复查（仅检查）

截至 02:42:49（UTC+8），根分区可用 72,060,395,520 字节，使用率 97%。A_r1 和 B_r1 日志分别推进至 3218、3191 轮。未删除、压缩、移动任何训练或历史文件，释放量为 0。02:34:14 起至上述时刻未查到新增的 NVMe 介质读错或 EXT4 错误，历史故障风险仍在。

以下按 st_blocks × 512 统计单链接普通文件。单目实验目录为 ~/hoi_ws/hoi_mocap/outputs/dual_mocap_9879f462/monocular_rgb_compare。检查可见的同用户进程未发现打开候选文件，7 个进程部分信息不可见，实际清理前需重新核对占用。

| 优先检查的旧文件 | 数量 | 分配字节 | 后续影响 |
| --- | ---: | ---: | --- |
| 9–10 月 15 个构建目录的 CMakeFiles 下 .o | 1384 | 784719872 | 对应 CMake 源码入口均在，下次编译需重建 |
| 12 月 3 日单目实验 build 下的 .o | 100 | 582098944 | 保留 .so、源码与运行环境 |
| 9 月 Downloads 下两份 Wuji 安装包及 NVM 的 Node 22.23.2 下载包 | 3 | 161886208 | HMI 1.5.1、Studio 2026.8.17 已安装，Node 对应目录在，重装需另取安装包 |
| 12 月 2 日 ~/.cache/mathlib 的 .ltar | 8690 | 460926976 | 之后可能重新下载或构建 |
| 12 月 3 日单目实验 wheels 的 .whl | 68 | 367677440 | 重装时需要重新取得对应版本，依赖离线安装时先保留 |

以上约 2.20 GiB。前两项合计 1.27 GiB。15 个旧构建目录分别是家目录下 wujihand2、openvr_manus_osc、head_driver、tianji_tele、librealsense、ros2_ws、manus_openvr_bridge、manus_wuji_real、tianji_tele/ros2_ws、real_tianji/ros2_ws、roboapi/ros2_ws、roboapi-verify/ros2_ws、workspace/pico_driver、workspace/head_retargeting_review_20261009、workspace/head_range_video_tools 的 build 子目录。

### 需要额外核实的旧数据

- 单目实验 weights/sam3d_transfer 的 92 份 model-*.bin 占 6,134,267,904 字节（5.71 GiB）。全部文件尺寸匹配 manifest.json。logs/sam3d_deduplicated_retry.log 中两次还原的 SHA-256 均与清单一致，ss_generator.ckpt 和 slat_generator.ckpt 现有尺寸分别为 6,690,136,964 和 4,906,537,684 字节。当前只查了历史校验记录与文件元数据，未大范围重读故障盘。清理前应确认完整权重仍可从健康副本恢复或通过当前校验，保留清单及完整模型。单独的 slat_encoder.ckpt.part 不计入。
- 单目实验 do_as_i_do/rgb_pointmaps 的 96 份 *_pointmap.npy 占 2,389,180,416 字节（2.23 GiB）。run_rgb_depth.py 提供生成流程，96 帧 1920×1080 输入、帧映射、MoGe 权重及相关源码仍在。未实际重算，需接受重算成本与可能的差异，保留内参和实验结果。
- ~/.ros/log 中 12 月以前的 12,471 份非空 .log 占 311,029,760 字节（0.29 GiB），删除将失去旧调试记录。以上三项与表格合计 10.42 GiB。
- 复核上文 6 份旧工作树，已跟踪文件约 9.23 GiB，未发现本地改动或缓存外未跟踪项。5 份游离提交仍没有包含它们的引用，先保留，退役前另做提交保护及独立备份。此项不含在 10.42 GiB 中。

继续保留旧训练的恢复点、Actor、训练和评测数据、双视角共享图像、原始录制及数据库备份。未把双硬链接 Snap 旧版本、系统故障日志及 DOPER 合成训练集计入建议。

## 2026-12-22 02:48 · 已清理前两批历史构建、安装缓存和视觉中间文件

02:48:30 至 02:48:35（UTC+8），仅处理 02:42 清单中的前两批。按实际分配块合计 22,904 个文件、11,191,787,520 字节（10.42 GiB）。根分区可用空间从 67.03 GiB 增至 77.44 GiB，使用率从 97% 降至 96%。同期任务也在写入，文件系统净增 11,184,324,608 字节。

| 已清理范围 | 文件数 | 分配字节 |
| --- | ---: | ---: |
| 上述 15 个 CMake 构建目录的 .o | 1384 | 784719872 |
| 单目实验 build 下的 .o | 100 | 582098944 |
| 两份已安装版本的 Wuji 安装包及 Node 下载包 | 3 | 161886208 |
| Mathlib 的 .ltar 缓存 | 8690 | 460926976 |
| 单目实验的 .whl 安装包 | 68 | 367677440 |
| 12 月以前非空 ROS 调试日志 | 12471 | 311029760 |
| MoGe 逐帧点图 | 96 | 2389180416 |
| SAM 3D 传输分块 | 92 | 6134267904 |

删除前检查目标路径、时间、单链接、文件类型、归属、实际占用及可见进程引用。7 个同用户进程的部分信息受限。清单与执行前元数据签名一致。首次日志检查将无匹配时的退出码 1 视为异常，在删除前停止。改为读取相同时间窗的内核日志并匹配错误后重新检查，再逐文件删除。02:45:41 至 02:48:45 未发现新增的 NVMe 介质读错或 EXT4 错误，既有故障风险仍在。

本次以低 I/O 优先级完整读取两份 SAM 3D 成品，共 11,596,674,648 字节。以下 SHA-256 均与 manifest.json 及历史还原日志一致。

- ss_generator.ckpt `225f40479e4cff4f39d6fa14c55be3abad1475bf55b61af3bec1e19ed2f6c146`
- slat_generator.ckpt `91529bde8e7daa12d09618a66c319e3a5a6398db6b23b958cedcb1c3f28faabb`

清理后确认清单内文件均已移除，117 份保留项元数据一致，包括模型、96 帧原视频、内参、重建结果及动态库。MoGe 点图未重算，后续复用需重新推理。旧 ROS 日志已移除，重装时可能需要重新下载安装包。未改动第三批工作树、训练目录、Actor、恢复点、实验结果或待异盘备份的原始数据。A_r1 从 3397 推进至 3583 轮，B_r1 从 3372 推进至 3559 轮，训练 PID 1394558 和 1395886 保持不变。

## 2026-12-22 02:55 · 旧环境缓存与工作树重复文件核对（仅检查）

02:55:12（UTC+8），根分区可用 83,147,759,616 字节（77.44 GiB），使用率 96%。A_r1 和 B_r1 从本次检查初期 3717、3693 轮推进至 3967、3944 轮。02:49:57 至此次测量未见新增匹配的介质读错或 EXT4 错误。保留现有 8 份 Cube1 历史 Replay（70.472 GiB），未删除、移动或压缩任何文件，未修改训练和工作树设置。

### 可重建缓存

| 范围 | 文件数 | 单链接文件占用字节 |
| --- | ---: | ---: |
| 9 个旧 Conda 环境、5 个 .venv 和 WiLoR 环境下的 Python 字节码 | 68,385 | 1,324,904,448 |
| 11 月无头 Chrome 及预对齐可视化的网页、代码、组件和图形缓存 | 1,773 | 207,400,960 |
| 11 月两份旧控制器构建中的 CMakeFiles 下 .o | 114 | 52,879,360 |

合计 70,272 份，按分配块约 1.48 GiB。仅统计有非空对应 .py 源文件的 __pycache__/*.pyc，排除多链接、缺源、12 月 15 日以来更新过相关缓存的环境和可见进程占用。环境为 ~/miniconda3/envs 下的 tianji、dexgym-isaaclab、allo_track、wuji、hilserl、hilserl_ros、manus_wuji_real、dex-data-platform、teleop，家目录中 mocap_ws、d435-depth-benchmark、h2o3d_bimanual_rl、manus_wuji_real、zed_camera 下的 .venv 和 hoi_ws/hoi_mocap/envs/wilor。未计入当前训练的 Isaac Sim、DexGym .venv、FoundationPose、AnyHand 或活跃的 GPU 缓存。

浏览器范围限 ~/.cache/google-chrome-headless 和 ~/.cache/dex-prealign-guide-20261102/visual/chrome-profile 内的指定缓存子目录，不含浏览器其余用户资料。构建目录为 ~/.cache 下 dex-flange-wrist-5i01dm 与 dex-start-precision-oThE3I 的 build，均确认对应 CMake 源码入口存在。清理前需再次核对，7 个同用户进程的部分信息不可读。清理后首次导入、编译或加载时会重新生成部分内容。

### Git 历史副本的可选处理

保留 ~/dexgym/worktrees/cube1-gt（99f68e50）为对照。检查 7 份旧工作树 docs/bimanual_hoi_s0 与 models/bimanual_hoi_s0 内每份至少 1 MiB 的单链接普通文件，要求同相对路径在双方 HEAD 与索引中的 Git 对象一致，git diff-files 未标出改动，文件大小相符且 inode 不同。排除路径中含 actor 或 replay 的文件。共 91 个不同相对路径、562 份冗余检出文件，文档或证据 4.22 GiB，模型文件 5.51 GiB。仅按 Git 和元数据估算，尚未逐文件复读校验故障盘。

- 上次列出的 5 份游离工作树中涉及 434 份，约 7.16 GiB，已计入原 6 份工作树 9.23 GiB 的退役方案，不能重复累加。5 个提交仍需单独保护。
- 新识别的 bimanual-hoi-v1e3（55cddd43）和 bimanual-hoi-v1e4（01e6dce2）涉及 128 份，合计 2,762,043,392 字节（2.57 GiB）。两处另有 38 和 58 个未跟踪的非缓存文件，包含本地实验清单、实测梯度和视频，应原位保留。
- 7 处合计约 9.73 GiB 是历史副本的空间上限。若后续决定处理，先验证保留副本、提交引用及恢复能力，优先只在旧工作树用可逆的稀疏检出排除逐个核准的重复路径。不得直接删除工作树、唯一模型或实验记录。对含未提交代码更改、近期任务或正在使用的工作树未提出清理建议。

## 2026-12-22 09:28 · 200 GiB 历史数据候选清单（只读盘点）

本次选出 401,405 份单链接普通文件，分配块合计 215,270,424,576 字节，即 **200.49 GiB**。全部为待审核候选，实际删除量为 0。09:28:11（UTC+8）根分区可用 79,520,313,344 字节（74.06 GiB），使用率 96%。仅见一块 NVMe，未挂载异盘备份。03:03:15 起到复查时未见新增匹配的内核介质读错或 EXT4 错误，既有介质故障风险仍需考虑。

Ubuntu 唯一有效清单为 `~/dexgym/artifacts/bimanual_hoi_s0/inventory_200g_20261222/review_only_200g_v2.tsv.gz`。SHA-256 为 `c95a2379fb722bba831cacac9260a6d79fdc5035833e27a691e7ddd6a27583ae`。草稿已单独存放，其中一份包含后续排除的正式训练集，另一份在路径保护检查处中止，均不得用于操作。明细只留在工作机。表格路径以 Ubuntu 家目录为基准。

| 组 | 内容 | 数量 | 分配字节 | GiB | 处理前提 |
|---|---|---:|---:|---:|---|
| A | 旧审计下载与构建、浏览器缓存 | 29,614 | 5,676,109,824 | 5.29 | 先确认不再需要离线安装和复核 |
| B | 旧视觉特征、仿真图像、像素及轨迹衍生缓存 | 473 | 50,511,781,888 | 47.04 | 核验源文件并抽样重建，无法复算的先归档 |
| C | 旧视觉训练分片、仿真快照和合成图 | 15,857 | 33,619,439,616 | 31.31 | 先异盘归档，保留索引和生成配置 |
| D | 11 月 Wholebody 派生数据和实验场景网格 | 53,671 | 32,823,554,048 | 30.57 | 先异盘归档，核对旧加载路径 |
| E | V1-E 系列离线动力学训练数据 | 64 | 13,227,921,408 | 12.32 | 先归档，旧 WM 训练和复核依赖它们 |
| F | 9 个闲置环境的独占文件 | 280,112 | 52,144,160,768 | 48.56 | 按环境确认退役，先备份并试恢复 |
| H | 3 份旧版或派生的 LeRobot 数据集 | 110 | 14,592,884,736 | 13.59 | 先异盘归档，保留原始录制和严格同步版 |
| I | 6 份旧 Git 工作树的已跟踪文件 | 21,376 | 9,912,528,896 | 9.23 | 保留游离提交、验证独立备份后再退役 |
| J | 两份旧工作树内重复检出的实验资料 | 128 | 2,762,043,392 | 2.57 | 逐项核验保留副本，保留全部独有文件 |

### 选取范围与恢复影响

- A1、A2 为 openwbi_ws/practice_ground_bundle/.runtime/original-zip-audit-ZauNpi 下的 uv-cache 和 download/*.deb。A3、A4 与 02:55 清单中的旧 CMake、无头浏览器缓存重合，已排除数据库。未加入活跃图形驱动、TorchInductor、Warp 或桌面浏览器缓存。
- B1–B3 来自 dexgym/docs/experiments/s0_rgb_direct_20261216/ab_1217 下的 stage1_dino_hi 和 stage1_notag 数据与对照输入。B4 是 hoi_ws/hoi_mocap/outputs/notag23_20261213T142344/pixels 下的 46 份 data.npy。按 inputs.py 和 pixel.py 核对 23 段、双相机共 38,830 行，RGB、Depth 文件非空，索引与标定路径存在。未在 GPU 重算。B5 是 s0_live_20261216/artifacts/experience 的 6 份 .npy，fusion/experience.py 从仍保留的 Teacher04 第 8500 轮 Replay 导出。B6–B8 包括灰度合成数据、human_crops 和 stage1_realrgb 的标签缓存。未验证全部上游依赖仍齐备。
- C1–C3 为 dexgym/tools 下的 s0_e2e_gt16_s1_1218/data、s0_fixed_1219/runs/S1-D_s1000_r8、s0_wide_gt14_1218 的分片或样本。C4 为 DOPER 合成训练 PNG，验证集保留。不能把训练分片当作普通缓存删除。
- D1–D4 分别取 dexgym/data/processed 下 wholebody_s0-1、wholebody_s0、wholebody-s04 的部分 NPZ 和 wholebody_s0-2/refinement 相关的 STL。排除 recordings 路径。E1 是历史 initial_replay 和两份 wrench_replay，E2 是训练分片，涉及 V1-E.3 到 E.4 的数据依赖。保留正式策略恢复 Replay、Actor 和模型。
- F1–F9 依次是 Conda 的 allo_track、wuji、manus_wuji_real，object_scanner_runtime 的 .bundlesdf 和 .bundlesdf-fast，hoi_mocap/envs/wilor，h2o3d_bimanual_rl/.venv、manus_wuji_real/.venv、d435-depth-benchmark/.pose-venv。仅按独占块估算，清单不能作为逐文件卸载指令。环境需连同软链接、共享依赖、工具链配置一并备份，在可用机器上验证再考虑整体退役。未将当前 Isaac Sim 和 FoundationPose 环境列入。
- H1、H3、H4 是 MANUS_STEAMVR_ws/data_process/datasets 下的 lerobot_bag_batter、lerobot_bag_batter_head_stereo_640、lerobot_whole_body。查阅 collection_summary、bag_batter_strict_summary、bag_batter_head_stereo_640_summary 报告，明确排除正式训练集 lerobot_bag_batter_strict。原始 MCAP 与数据库备份继续按原决定保留。
- I1–I6 为上文 6 份旧工作树，复查未见已跟踪改动及缓存之外的未跟踪文件。前 5 份仍没有包含 HEAD 的本地引用。J3、J4 为 bimanual-hoi-v1e3 和 v1e4 中与保留的 cube1-gt 对照的部分检出副本。仅有 Git 标识和文件元数据层面的核对，未重新散列全部副本。I 和 J 是空间估算，需在保护模型、Actor、实验数据与历史提交的前提下用 Git 管理，不能照清单直接移除文件。

### 核查结论

初查和 SSH 重连后复查均未见可见同用户进程正使用清单中的文件。复查逐条核对设备、inode、链接数、大小、修改时间、占用块并去重，401,405 条一致。仍有 4 个进程的部分信息受限，执行前需重查。未读取所有数据内容，也未证明全部可重建。A_r1、B_r1、B_r2、C_r1、D_r1、E_r1、F_r1 日志均到 5000 轮。排除整个 cube1-newclip、cube1-single-traj、cube1-gt 训练区以及上次保留的 8 份历史 Replay。此次未操作任何训练进程。

上述 200.49 GiB 与早先盘点有重叠，不可另加此前候选数字。优先复核 A 组。没有独立健康副本时，不建议为凑满目标而移除归档类数据。若后续迁移，需先核验源端可读性和目标端内容一致性，并验证恢复路径，保留所有失败项的原件。

## 2026-12-22 09:53 起｜A、B 两批清理与重建核对

按 09:28 清单的 A、B 两批执行，未扩大到其他组。候选表 `inventory_200g_20261222/review_only_200g_v2.tsv.gz` 的 SHA-256 为 `c95a2379fb722bba831cacac9260a6d79fdc5035833e27a691e7ddd6a27583ae`。按实际分配块统计，每个文件仅计一次。

|范围|文件数|GiB|核验|
|---|---:|---:|---|
|A1–A4|29,614|5.286|旧环境审计的 uv 缓存、两个 deb、旧构建对象和无头浏览器缓存。保留已解压的运行库。|
|B1–B3、B8|417|31.582|在内存临时目录按上游顺序重跑原脚本，图像、对照数据和标签逐文件 SHA-256 一致。|
|B4|46|10.339|23 段双相机共 38,830 帧，先逐文件抽 9 帧，再全量重建。data.npy 逐值及文件摘要一致，逐帧比对时间戳和帧号、核对标定。保留 RGB-D 原件和 cam.npz。|
|B5|6|3.960|保留 teacher04 第 8500 轮的原始 Replay。直接取存储张量时控制历史不符，按项目 OnlineReplay.load 解引用，恢复时间顺序并取 122 维记忆后，6 份数组类型、形状和全部数值一致。|
|B6|2|0.536|两套各 2,600 帧。CPU llvmpipe 可直接重现 synth.npz。higher.npz 存在像素差异，保存 22,275,568 字节的无损 XOR 差异。独立二次渲染，结合差异文件，两份最终 SHA-256 均与原件一致。|
|B7|2|0.626|从原始录制按 341、806 帧分别运行 prep_human.py、prep_full.py，裁剪图、增广参数、索引和文件摘要一致。|

总计 30,087 个文件，原占 56,187,891,712 字节（52.33 GiB）。其中 B 批 473 个文件全部通过重建核验后才移除。保护检查覆盖 18,761 个历史文件的设备、inode、大小、时间、链接数和分配块，不代表逐字节磁盘健康检查。删除前复核可见同用户进程、文件描述符和内存映射，部分受限进程不可见。仅清单内单链接普通文件逐个移除，未清空整目录。

Ubuntu 证据目录为 `~/dexgym/artifacts/bimanual_hoi_s0/inventory_200g_20261222/cleanup_ab_095427/`。保留 KEEP.md、rebuild.sh、重建脚本、逐项 TSV、校验表和 higher.npz.xor.zlib（SHA-256 `556afbaf89c29b3121e9eaf2ef192b97f03ace52698cc966d58c20ea1b70472e`）。在该目录运行 `bash rebuild.sh crops` 可将裁剪数据重建到独立的 /dev/shm 目录，已复跑。其余分组入口见 KEEP.md。恢复依赖原始录制、脚本和对应软件环境，差异文件须随上游备份。

10:13 复核，清单中的 30,087 条路径均已移除，保护清单 18,761 条元数据无变化。核对时可用空间由 73.07 升至 125.32 GiB，净增 52.25 GiB，与清单占用的差额包含保留的重建证据和同期其他磁盘写入。仅用低优先级 CPU 和独立内存临时目录校验，临时副本已清除。未暂停或更改训练。C_m1 / F_m1 日志由 675 / 547 推进到 1131 / 1003，两个任务均已写入第 1000 轮轻量 Actor 记录。原有 NVMe 介质读错仍需处理，09:53:32 至本次清理核验结束未查到新增 critical medium error、NVMe I/O 或 EXT4 错误。此盘不宜作为唯一备份。

## 2026-12-22 10:22 · A、B 清理后再次盘点

根分区 10:22:33 可用 134,538,100,736 字节（125.30 GiB），使用率 93%。本轮只盘点，未清理候选或更改训练。C_m1、F_m1 从 1252、1124 轮分别推进到 1548、1420 轮。仅见一块 NVMe，本轮内核日志未见新增匹配的介质或 EXT4 错误，历史读错风险仍在。

| 候选 | 文件数 | 分配字节 | GiB | 注意事项 |
|---|---:|---:|---:|---|
| K1 · WiLoR 下载残留 | 60 | 2,755,248,128 | 2.566 | 逐段与完整 wilor_final.ckpt 对应偏移字节比对一致。保留完整模型、配置与下载头文件。此项未验证模型推理。 |
| K2 · 旧环境 Python 字节码 | 68,537 | 1,327,276,032 | 1.236 | 仅限 02:55 记录中 15 个旧环境的 __pycache__，有非空源文件。按当前文件重算，后续首次导入会再生成。 |
| K3 · 10 月 Wuji SDK 验证构建 | 21 | 1,696,063,488 | 1.580 | 20 个 test_ 测试可执行文件和 libwhole_body_teleop_core.a。核对 CMake 目标记录、链接命令及所列源文件存在，未重新编译。保留安装目录、节点、库备份和测试结果。 |

三项去重共 68,618 个单链接普通文件，5,778,587,648 字节（5.38 GiB）。明细保存在 Ubuntu 的 `~/dexgym/artifacts/bimanual_hoi_s0/inventory_200g_20261222/review_1022/candidates.tsv.gz`，SHA-256 为 `9da532e87adf3cd229a2d24ec67298f2a4a9f7cff3042cad44c5557429ba27ba`。复核路径、文件元数据和可见同用户进程占用，未发现候选被使用，3 个进程的部分信息不可读。家目录大文件扫描未能读取 Documents/Kit/shared/screenshots。执行前需再次核对。

原 200 GiB 清单中，已移除的 A、B 未再次计入。其余 371,318 项仍与原清单元数据一致，共 148.16 GiB，含 K2 中约 0.98 GiB。旧环境、旧工作树和历史训练数据的归档要求不变。Chrome 的 Service Worker/CacheStorage 目录约 10.00 GiB，浏览器运行中，涉及离线站点数据，未列入上述清单。未选中训练 Replay、Actor、模型、恢复点、原始录制、数据库备份、历史结果或磁盘故障日志。

## 2026-12-22 13:00 · 已清理第一批 K1、K2、K3

13:00:33 至 13:00:52（UTC+8）仅处理上一节指定的清单。逐项检查路径、文件身份、单链接、非符号链接、归属和可见同用户进程占用。检查期间 3 个进程的部分信息受限，分别属于会话管理与 SSH。未终止进程或修改训练配置。

|范围|移除数|原分配字节|复核|
|---|---:|---:|---|
|K1|60|2,755,248,128|下载残留与保留的 WiLoR 权重按偏移再次逐字节比对通过，完整模型及下载头文件未动。|
|K2|68,537|1,327,276,032|每份 Python 字节码都有对应的非空源码，未删除环境或源码。|
|K3|21|1,696,063,488|旧构建中的 20 个测试程序和 1 个静态库，复核 CMake 来源、链接命令和安装目录引用。未动安装版及既有测试结果。|

清单原占 5,778,587,648 字节（5.38 GiB）。68,618 条目标路径均已移除，跳过 0 条。根分区可用空间由 121.82 增至 127.19 GiB，净增 5.37 GiB，同期仍有写入。1,662 项保护记录的元数据一致，含 138 份 Actor、8 份 Replay。C_m2 从 4968 推进到 4986 轮，F_m2 从 4861 推进到 4880 轮。未动其他批次。K2 与旧 F 组有重叠，后续需重新计量。12:43 曾发生 NVMe 介质读错，12:57 至清理后核验期间未查到新增匹配的错误。

工作机记录位于 `~/dexgym/artifacts/bimanual_hoi_s0/inventory_200g_20261222/review_1022/cleanup_1257/`，包含 verified_k1.tsv、preserve.json、removed.tsv、summary.json。removed.tsv 的 SHA-256 为 `9215519bc94f75e55f87f06ed4485ba6ce286147bc465184593937585af86985`。

## 2026-12-22 13:03 起 · 补查重复下载、旧日志及工作树

13:07:50 根分区可用约 126.61 GiB，使用率 93%。C_r1_s50、C_m1_s50 均在训练，未调整进程。本轮只盘点，候选移除量为零。家目录大文件统计仅含同一文件系统、单链接、超过 8 MiB 的普通文件，Kit/shared/screenshots 无权读取。部分同用户进程信息不可见。前次的 74 份 Replay 类大文件仍合计约 346.30 GiB，未新增此类大文件，不列为优先清理项。

|组|候选|数量|预计节省|条件|
|---|---|---:|---:|---|
|L1|Downloads 下 mano_v1_2.zip、OneDrive_1_9-3-2026.zip|2|0.320 GiB|与 dexgym/data/raw/mano、dexgym/data 对应原包逐字节比对相同，仅考虑下载目录里的重复副本。|
|L2|dexgym/artifacts/cube_reorient 的 11 月历史日志|16|1.705 GiB|有保留价值，考虑无损压缩。|
|L3|Isaac Sim Kit 12 月前的独立历史日志|30|0.729 GiB|只考虑关闭的旧日志，不碰当前日志、驱动或训练环境。|

合计约 2.75 GiB。日志用单线程低优先级流式 gzip 级别 1 在内存试压，只计算输出字节数并按每份 4 KiB 向上取整。没有落盘压缩或删除原件。考虑到 NVMe 既往介质读错，按用户原有要求，先保留唯一原件，等可靠异盘备份后再替换。届时重查占用、校验解压摘要及保留路径依赖。

另外，14 份旧 bimanual-hoi 工作树相对 cube1-gt 的 662 份文档和实验资料共约 6.65 GiB，其中 3.59 GiB 与先前的 I、J 盘点重合。仅核对对应路径的 Git 对象、索引、工作区差异及文件元数据，没有逐文件复读全部内容。排除 Actor 和 Replay。若以后需要，可逐工作树复核本地改动、独有提交及副本后，考虑可逆的稀疏检出。模型项另列，不建议删除。另有 280 份旧筛选 NPZ 在 results 和 verified 内容相同，保留两边实验路径。两个各约 1.31 GiB 的 26a53b51 单目缓存内容不同。Chrome 离线缓存约 10.00 GiB，浏览器在用，排除。

重查原 200 GiB 清单，未清项目中 319,550 条仍匹配，共约 147.18 GiB，含软件环境和训练数据，不能视为可立即释放的空间。只读明细留在 Ubuntu 的 `~/dexgym/artifacts/bimanual_hoi_s0/inventory_200g_20261222/review_1303/`，SHA256SUMS 的 SHA-256 为 `cb3832999ebbb37f8a7173f3ffa1f5c92a0f9089ca634aa8293e743a9f6aa518`。matches.tsv 与 logs.tsv 对应 L1–L3。work.tsv、screen.tsv 仅作复核。

## 2026-12-26 16:46 起 · 下载副本及闲置编译缓存

16:46:32 至 16:54:01（UTC+8），根分区可用空间由 5,260,333,056 字节（4.90 GiB）增至 13,528,973,312 字节（12.60 GiB），净增 7.70 GiB。df 整数显示仍为 100%。移除的单链接文件原占 8,282,599,424 字节（7.71 GiB），与同期可用空间变化分别计量。

|清理范围|数量|分配字节|核验|
|---|---:|---:|---|
|Downloads 下 mano_v1_2.zip、OneDrive_1_9-3-2026.zip|2|343,638,016|核对上次清单、身份、SHA-256、逐字节比较和占用，保留 dexgym/data/raw/mano 和 dexgym/data 中的完整副本。|
|dexgym_speedup/inductor 下 fxgraph、aotautograd|271|4,574,625,792|仅旧的图编译缓存，保留调优配置、生成的 Python 代码及 Warp 缓存。|
|dexgym_speedup/triton 下自动生成的缓存文件|138,676|3,364,335,616|限定缓存目录、散列子目录、产物后缀、文件归属及身份。后续首次运行可能重新编译。|

清理前确认加速实验脚本的缓存指向，检查可见同用户进程的参数、工作目录、文件描述符、映射及缓存环境引用。使用该实验原有的互斥锁，非阻塞取得后才移除缓存，期间复查。部分进程权限受限。4,010 项保护记录元数据无变化，覆盖两处训练目录的 Actor、模型、Replay、结果等及 Warp 缓存。未操作相机、定位或遥操作服务。16:01 发生过 NVMe 介质读错，本次检查至清理后未发现新增匹配错误，仍没有看到第二块备份盘。

### 暂留项目

- Metric6D 的 runs/rec_keep 中单链接文件约 51.86 GiB。当前 live.py 的轮转目录为 runs/rec，另约 2.78 GiB，未触碰。ir 目录的原始传感数据约 6.58 GiB。
- dexgym/artifacts 下 robot_video_20261224 和 robot_video_20261225 的 rec 合计 16.81 GiB，含视频源录制。连同 rec_keep 约 68.67 GiB，未验证有完整异盘副本。pen/live 另有约 6.14 GiB，先确认用途。没有将录制当作编译缓存。
- 46 份旧日志仍匹配上次记录的元数据，预计无损压缩可省 2.43 GiB。按先前要求，等有可靠备份再替换原件。Chrome 正在运行，约 10 GiB 的离线站点数据保留。家目录扫描未能读取 Documents/Kit/shared/screenshots。

Ubuntu 明细位于 `~/dexgym/artifacts/bimanual_hoi_s0/inventory_200g_20261222/review_20261226_1646/`。downloads.jsonl 的 SHA-256 为 `f48d62d8cd8f477557763763bcd246e41d5b9d86c51da7edc5ce054b7b7db030`，removed_cache.tsv.gz 的 SHA-256 为 `80adbc45e4cdd8bac1238c911c33d315103d781f2175f3650cb542d481097c7b`。summary.json 与 protected.json.gz 对应编译缓存阶段。

## 2026-12-26 17:12 · 清理部分方块定位夜间调试录制

按用户对方块定位旧调试录制的授权，仅删除 Metric6D 的 `runs/rec_keep` 中 667 份原始分片，原占 22,399,180,800 字节（20.86 GiB）。17:12:27 至 17:13:03（UTC+8）根分区可用空间从 13,517,627,392 增至 35,916,537,856 字节（12.59 → 33.45 GiB），df 仍为 99%。未确认另有这些分片的完整备份，已经删除的图像及深度数据无法依靠清单恢复。

- `metric6d_eval_20261223/code/live.py` 录制时间戳、帧号、彩色 JPEG、可选深度 PNG 和方块位姿，用于离线排查跟踪问题。活动轮转目录为 `runs/rec`，跟踪丢失时另存事件片段到 `runs/loss`。
- 删除范围按分片起始时间计，为 12 月 24 日 00:35:19 至 02:47:54 的子集。用 pickletools 检查记录结构，不执行反序列化。133,303 帧的 pose 均为 None。抽取各片段首尾及每隔 60 帧的 JPEG，合计 3,335 张。48×27 灰度缩略图均值最高 5.094/255，峰值 21/255，与片首相比平均绝对灰度变化至多 1.597。只抽查了画面，不能由此断定深度帧完全没有信息。
- 排除失跟及实机留样起点前后各 150 秒，按每 5 分钟开头 12 秒留样。保留 rec_keep 中 1,056 份（31.49 GiB，含四次实机实验的 16 份硬链接）、106 份 loss、robot、标定、IR、正常定位片段及 12 月 24、25 日 robot_video 的全部原片和成片。
- 检查可见进程、引用和各分片身份，有 3 个同用户进程受权限限制。第一批 120 份后，复查列表仍引用已删除路径，程序中止。核对删除清单与剩余文件身份后，仅续做其余 547 份。最终清单与 667 个不同删除记录匹配。保留的 1,056 个分片与另 4,702 项受保护文件的元数据无变化，后者涵盖两处训练产物、模型、Actor、恢复数据及定位、视频资产。相机、定位和遥操作进程持续运行。检查期间未观察到新增匹配的 NVMe 读错，历史介质错误尚未解决。

明细保存在 Ubuntu `~/dexgym/artifacts/bimanual_hoi_s0/inventory_200g_20261222/review_20261226_1711/`。selection.json 的 SHA-256 为 `7a57ea53a9e30f2a0102d546ccc7a495e7a53a1a3e1cd1e1acf1991cf8beb46b`。同目录保留 removed.txt、retained.json.gz、protected.json.gz 和 summary.json。

## 2026-12-26 17:17 起 · 剩余空间与可选清单（仅检查）

17:20:54（UTC+8）根分区可用 35,921,080,320 字节（33.45 GiB），df 为 99%。本次未移除用户文件。清单按分配字节计，不将已清理的夜间片段重复计入。

|项目|数量|GiB|处理影响|
|---|---:|---:|---|
|Metric6D 历史定位录制 rec_keep 的平稳片段|88|2.573|仍含有效位姿，精简会损失部分静置噪声分析素材。|
|12 月 24 日 robot_video 的平稳片段|13|0.384|17:18 至 17:25，避开 prep.py 选用的 16:47 场次。可能有其他复盘用途。|
|/var/crash 下的崩溃报告|5|0.598|会失去故障现场，其中 pytest 约 0.51 GiB。|
|12 月 1 日前结束写入的归档 journal|53|2.561|会失去部分 11 月排障历史。需再次检查归档边界，保留 12 月介质错误日志。|

检查定位目录 23 日 23:20 至 24 日 00:18 的 345 份文件及 24 日机器人视频目录 512 份文件。读取 PKL 记录结构与位姿矩阵，抽取每段首尾及每隔 60 帧的画面对比灰度缩略图。当前片和相邻两片均有完整位姿且至少 195 帧，每片抽帧平均绝对灰度变化不超过 0.5。相对片首的最大位姿变化分别限制为 8 mm / 5°、1 mm / 1°，并检查片间连续性，排除失跟和实机留样附近及每五分钟的代表段。两组均为原始数据，不保证可重建。可见进程未发现占用所选片段，3 个进程权限受限。

Chrome 正在运行，约 10 GiB 的站点离线缓存、定位服务使用的 robot 和轮转目录、旧训练保留的恢复点均不纳入建议清单。uv 缓存中约 0.599 GiB 为多链接文件。家目录大文件扫描未能读取 Documents/Kit/shared/screenshots。本轮未观察到新增匹配的介质错误。

Ubuntu 本机清单保存在 `~/dexgym/artifacts/bimanual_hoi_s0/inventory_200g_20261222/review_20261226_1717/`，包括 candidates.json、review.jsonl.gz、crash.json 和 journal.json。清理前需复核文件身份及占用。

## 2026-12-26 17:24 · 旧崩溃报告精简

依据 17:17 的清单，仅移除 /var/crash 下属于当前用户的 3 份 pytest、Python 3.12、ToDesk 历史崩溃报告，原占 614,895,616 字节（0.573 GiB）。可用空间从 35,917,606,912 增至 36,532,166,656 字节，约 34.02 GiB。复查时根分区使用率仍为 99%。

移除前核对文件路径、身份、所有者、单链接和同用户可见进程占用，3 个进程访问受限。ROS 2、RealSense 崩溃报告保留。未操作录制、模型、Actor、Replay 或实验结果。相机、定位和遥操作进程仍在运行。

系统日志核对发现部分 11 月启动的归档跨入 12 月。按 26 天边界筛出的 49 份旧归档约 2.37 GiB。自动审批认为本轮未明确授权以管理员权限永久清除诊断日志，拒绝了 journalctl 清理操作。复查 80 份归档文件元数据均保持不变，未计入释放量。明细保存在 Ubuntu 的 `~/dexgym/artifacts/bimanual_hoi_s0/inventory_200g_20261222/review_20261226_1723/`。

## 2026-12-26 17:30 起 · 旧视觉权重与副本复核（仅盘点）

根分区可用约 34.02 GiB，使用率 99%。本次未删除用户数据。只读复核上轮 88 份定位和 13 份视频候选的元数据，均未变更，仍按原始录制保护。

|相对路径与范围|分配空间 GiB|恢复条件|
|---|---:|---|
|view_ablation_20261221/third_party/mirohand/.hf_home 中 4 份 ONNX 缓存|0.483|与该项目 weights 下 4 个独立工作副本的完整 SHA-256 一致。若清理应仅处理这个仓库对应的缓存快照及其独占数据，不要留下失效软链。|
|同一 MiroHand 项目 weights/Wan2.2-Fun-5B-Control 的扩散模型和 VAE|11.942|保留 manifest.json、配置、下载脚本和任务权重。再次使用该主干需要恢复大文件。|
|dual_mocap_9879f462/monocular_rgb_compare/weights/st2/model.safetensors|4.314|旧 SpatialTrackerV2 前端使用。|
|同一单目实验 weights/moge/model.pt|1.171|旧 MoGe 深度实验使用。|

路径从 ~/hoi_ws/hoi_mocap/outputs 起算。前一项 518,524,928 字节，后三项 18,710,908,928 字节，合计约 17.91 GiB。使用固定版本检查来自 manifest.json、st2_hf.json、moge1_hf.json 的下载记录。默认代理连接失败，仅对验证进程取消代理后，4 个文件的远端大小、LFS 哈希与清单一致，远端前 65,536 字节与本地分别相同。未完整重下或试恢复。当前筛查未见可见同用户进程使用这两处实验目录，3 个进程权限受限。旧的运行和重建脚本仍可能需要这些文件。不可直接删除整个目录，尤其要保留其他流程引用的 HaWoR、SAM、录像与结果。

MiroHand 的 .uv_cache 单删只能释放约 0.02 GiB。与其 .venv 同时退役时按 inode 去重约 7.34 GiB，run_mirohand.sh 依赖该环境，暂不计入。家目录大文件扫描未能读取 Documents/Kit/shared/screenshots。未观察到新增匹配的磁盘介质错误。

本机清单位于 `~/dexgym/artifacts/bimanual_hoi_s0/inventory_200g_20261222/review_20261226_1730/review.json`，含版本地址、抽检结果与文件身份。SHA-256 为 `4fcf9244f22481c14797495fc3c6518777afffd27f22efb090a663fa5d3a8b1c`。

## 2026-12-26 17:40 · 清理第一批旧视觉权重和重复缓存

按用户确认的 17:30 清单删除 8 个单链接文件和 4 条仅指向上述缓存的快照软链接。文件原占 19,229,433,856 字节（17.91 GiB）。17:40:06 至 17:40:20（UTC+8）根分区可用空间从 36,525,998,080 增至 55,755,423,744 字节（34.02 → 51.93 GiB）。

- 删除 MiroHand 专属 .hf_home 的 4 个重复缓存对象及相应软链接。重新核验了完整 SHA-256，保留 weights 内 4 份独立工作副本和任务模型。
- 删除上一节列出的 Wan2.2 主干及 VAE、SpatialTrackerV2 前端和 MoGe 旧权重。删除前再次直连固定版本，分别取回前 65,536 字节与本地逐字节对照。未更改代理设置，未进行完整下载恢复。再次使用这些旧推理路径前需按固定版本和清单中的哈希恢复大文件。保留配置、下载脚本、环境及实验输出。
- 复核原清单的 SHA-256、路径、设备与 inode、大小、时间、归属及链接。两次检查可见进程未发现占用，3 个同用户进程权限受限。清理后复查 6,546 项受保护文件的元数据，包含 734 份 .pt 和 12 份 .zst，均未改变。相机、实时方块定位和遥操作进程的 PID 与启动时间未变。检查期间未见新增匹配的介质读错。未对其他批次、原始录制或系统日志做清理。

Ubuntu 记录保存在 `~/dexgym/artifacts/bimanual_hoi_s0/inventory_200g_20261222/cleanup_20261226_1738/`。before.json、removed.txt、summary.json 记录执行前后与删除范围，protected.json.gz 记录保护清单，sha256.json 与 range.json 保存副本摘要、下载地址及抽检信息。

## 2026-12-26 17:55 起 · 第二批空间与实时定位依赖复核（仅检查）

17:58:17 根分区可用约 51.93 GiB，使用率 98%。没有删除候选文件、停止进程或改变当前环境。

|范围|可释放 GiB|建议|
|---|---:|---|
|view_ablation_20261221/third_party/mirohand 下的 .venv 和 .uv_cache 一起退役|7.340|在不需要马上重跑旧视角对比实验时，可优先处理。保留代码、权重、MANO 资产、原片、结果与依赖版本。|
|Chrome Default 配置下 Service Worker/CacheStorage|10.001|浏览器仍在用该配置。离线数据用途未确认，暂留。|
|方块定位旧录制 88 份|2.573|全部 17,593 帧都有位姿。静置抖动分析有用，建议先备份。|
|机器人视频原始分片 13 份|0.384|全部 2,600 帧都有位姿，保留原片。|

MiroHand 两目录合计 50,500 个文件路径，去重后 27,560 个 inode，合计独占 7,881,744,384 字节。共享硬链接只计一次。仅清 .uv_cache 约 0.020 GiB，仅清 .venv 约 0.089 GiB。两次检查同用户可见进程的命令、工作目录、映射、环境和文件占用，未发现使用 MiroHand 的任务。3 个进程权限受限。实时定位使用 hoi_mocap/third_party/metric6d_eval/venv，未发现与待退役环境共享的文件或指向 MiroHand 的软链接。相机、定位及遥操作入口进程启动时间与检查前相同。

旧实验的 run_mirohand.sh 依赖 .venv。已记录 Python 3.11 环境中 74 个发行包版本。12,044 份带安装记录的 .py、.pyi、.sh、.pth 文件与 RECORD 摘要相符。decord 的 top_level.txt 长度与安装记录不一致。检查镜像索引可见 torch 2.7.1+cu128、torchvision 0.22.1+cu128、chumpy、decord 和 onnxruntime-gpu 对应发布项，未完整下载或试装。实际复建仍需准备首批已清理的对应模型依赖。未运行 setup_mirohand.sh 或启动 GPU 作业。

明细位于 Ubuntu `~/dexgym/artifacts/bimanual_hoi_s0/inventory_200g_20261222/review_20261226_1755_zgqg/`。mirohand-py311-freeze.txt 的 SHA-256 为 `3698caecd60db00b1526e82c86a67418f266146c8c06c7d301e0ed41f0b1d809`。镜像索引初次未解析 HTML 编码的加号，复查结果见 mirror_verified.json。

## 2026-12-26 18:05 · 退役 MiroHand 旧环境及专用缓存

按用户授权，仅删除 `~/hoi_ws/hoi_mocap/outputs/view_ablation_20261221/third_party/mirohand/` 下的 `.uv_cache` 和 `.venv`。50,500 个普通文件路径按硬链接去重后占 27,560 个 inode，共 7,881,744,384 字节（7.340 GiB）。另移除 78 条环境内软链接和 5,007 个空目录。仅移除链接本身，未跟随到外部解释器。18:05:15 至 18:05:47（UTC+8）可用空间从 55,762,419,712 增至 63,665,274,880 字节（59.29 GiB），根分区使用率降至 97%。同期净变化与普通文件分配量分别统计。

- 逐项复核 17:55 清单、文件身份、链接数及任务占用。未发现可见进程使用目标环境，3 个同用户进程受权限限制。以空闲优先级分批清理。删除记录与清单一致。保留 MiroHand 权重、源码、MANO 资产、实验结果、原始录制及训练恢复文件。
- 首次事后检查误从本次清理目录读取旧依赖清单，核验中断。按原路径独立复查，74 包版本清单摘要匹配，6,368 项保护文件元数据未变。相机、方块定位与遥操作进程的 PID 和启动时间一致，5 个 take6 测试进程在清理后仍运行。未对机器人发指令，未观测到新增匹配的介质错误。
- 恢复旧实验前需重建 Python 3.11 环境，版本清单位置见上节。未试装。清理记录位于 Ubuntu `~/dexgym/artifacts/bimanual_hoi_s0/inventory_200g_20261222/cleanup_20261226_1804/`，含 before.json、after.json、removed.txt.gz、structure.json.gz 和 protected.json.gz。

## 2026-12-26 18:13 起 · 临时编译缓存复核（仅检查）

18:15:49 根分区可用 63,124,729,856 字节（58.79 GiB），使用率 97%。本轮未清理用户文件，未改动进程、服务或训练配置。18:14:33 内核报告 3 条 NVMe 介质读取错误，均为 nvme0n1 的扇区 3525072120。未确定对应文件。随即停止扩大磁盘扫描和内容核验，仅用已采集的清单与系统状态收尾。建议优先把独有数据备份到健康的异盘。

|初筛对象|单链接非空文件数|分配字节|
|---|---:|---:|
|旧并行测速 local5090/tmp/torchinductor_ubuntu|23701|1192869888|
|同次测速 local5090/cache/warp|1124|189370368|
|同次测速 local5090/cache/cuda|53|33468416|
|临时 wp_pch_* 目录中 wp_ 开头的 .pch 文件|7|517111808|

前三项位于 `/tmp/s0_parallel500.9JXhJJTB/`，脚本 early.sh、local.sh、matched.sh 设有实验专用缓存路径。合计四项 24,885 个不同 inode，1,932,820,480 字节（约 1.80 GiB）。可见同用户进程的参数、环境、工作路径、文件描述符和映射中未发现占用，部分进程权限受限。使用前还需重查文件身份和占用。清理这些文件会让旧实验重跑时重新编译，影响冷启动计时。排除测速脚本、种子缓存、模型、Actor、恢复点、结果和采集文件。另有 21 个可见进程引用通用 `/tmp/torchinductor_ubuntu`，不应混同。相机、定位及遥操作进程复查时持续运行。

初筛范围包括家目录超过 512 KiB 的文件和可读临时目录，Documents/Kit/shared/screenshots 无权读取。Ubuntu 明细位于 `~/dexgym/artifacts/bimanual_hoi_s0/inventory_200g_20261222/review_20261226_1813_hUxb/`，按 inductor、warp、cuda、pch 分为四份 .json.gz 清单。

## 2026-12-26 18:37 · 旧测速编译缓存清理

按用户确认的四份清单以空闲优先级分批移除 24,885 个单链接文件。文件原占 1,932,820,480 字节（1.80 GiB）。根分区可用空间由 63,105,654,784 增至 65,033,441,280 字节（58.77 → 60.57 GiB），使用率 97%。同期可用空间的净变化单独计量。

|范围|删除文件数|原分配字节|
|---|---:|---:|
|旧测速专用 TorchInductor|23,701|1,192,869,888|
|旧测速专用 Warp|1,124|189,370,368|
|旧测速专用 CUDA|53|33,468,416|
|临时 Warp 预编译头文件|7|517,111,808|

上述前三项目录均属于 `/tmp/s0_parallel500.9JXhJJTB/local5090`。对照前次清单复核路径、设备、inode、大小、修改时间、链接数和所有者。逐批检查可见进程占用和内核错误日志，3 个同用户进程受权限限制。仅移除清单内文件，未清空父目录。重跑旧测速时可能需要重新编译。

删除记录与四份清单完全匹配。复核 26,459 项保护文件，元数据均无变化，包含公共 `/tmp/torchinductor_ubuntu` 中的 19,318 项，以及实验模型、Actor、恢复点、结果、定位代码和资产等。相机、定位、遥操作入口进程的 PID 与启动时间一致。清理期间未发现新增同类 NVMe 介质错误，先前故障仍需处理。记录位于 Ubuntu `~/dexgym/artifacts/bimanual_hoi_s0/inventory_200g_20261222/cleanup_20261226_1836/`。

## 2026-12-26 18:39 起 · Lean 缓存与离线包复查（仅检查）

18:42 根分区可用 65,027,928,064 字节，约 60.56 GiB，使用率 97%。本次没有清理文件。相机、方块定位和遥操作入口进程仍运行。未发现新增同类 NVMe 介质或文件系统错误。沿用故障盘保守策略，限于元数据和小型清单核对，不进行全盘校验。

|可选范围|文件数|已分配字节|
|---|---:|---:|
|`~/math/downloads` 中 lean-4.33.1-linux.tar.zst、gh.tar.gz、elan.tar.gz、elan-init|4|605,360,128|
|formal-conjectures 自身编译产物|4,244|76,992,512|
|Mathlib 编译产物|124,750|6,838,398,976|
|其余 7 项 Lean 依赖编译产物|5,670|350,887,936|

合计约 7.33 GiB。已检查 Lean 4.33.1、Lake、gh 和 elan 可执行文件存在。安装介质清理后会失去这份离线安装来源。编译候选限于 `~/math/formal-conjectures` 及其依赖的 `.lake/build` 内未被 Git 跟踪、有对应 Lean 源文件、单链接的生成文件。依赖提交与锁定版本一致。保留源码、工具链、Git、锁文件和无对应源码的文件。未做实际重建，今后使用时需恢复缓存或重新编译。可查的同用户进程未发现占用上述目录，3 个进程受权限限制。实际清理前需再次检查。

另有三个 OpenWBI 离线包的 19 个 wheel 在清单中哈希和磁盘文件长度一致，额外两套约 0.39 GiB。未重读文件核验哈希，拆除会影响离线包完整性。视觉权重的临时文件中 slat_encoder 缺少同目录完成版，WiLoR 长度不同，另两份仅长度相符。以上均保留，未计入候选。详细清单位于 Ubuntu `~/dexgym/artifacts/bimanual_hoi_s0/inventory_200g_20261222/review_20261226_1839_pNug/`。

## 2026-12-26 18:45 · 四项 Lean 安装介质及构建缓存清理

仅删除上一节列出的四项，未清空目录。共 134,668 个文件，原分配空间 7,871,639,552 字节（7.33 GiB）。执行前后根分区可用空间从 65,024,761,856 增至 72,878,612,480 字节，净增约 7.31 GiB，剩余 67.87 GiB，df 使用率 97%。净增按整个文件系统同期变化计算。

|项目|实际删除文件数|原分配字节|
|---|---:|---:|
|四份安装介质|4|605,360,128|
|formal-conjectures 生成文件|4,244|76,992,512|
|7 项依赖生成文件|5,670|350,887,936|
|Mathlib 生成文件|124,750|6,838,398,976|

复核源码对应关系、依赖提交、Git 跟踪状态、链接数和文件身份。低优先级分批执行，逐批检查进程占用及内核错误记录。3 个同用户进程受权限限制。删除日志与清单完全匹配，路径残留 0。保护清单 38,194 个条目元数据无变化，包括 11,715 个 Lean 源文件、工具、锁文件，以及前次清单中的模型、Actor、恢复点、实验结果和定位系统相关文件。Lean、Lake、elan、gh 可执行文件保留，未运行重建，后续使用需重新获取缓存或编译。

相机、方块定位、遥操作入口进程的 PID 和启动时间一致。检查期间未发现新增同类磁盘错误，历史介质故障仍需处理。记录保存在 Ubuntu `~/dexgym/artifacts/bimanual_hoi_s0/inventory_200g_20261222/cleanup_20261226_1845/`，构建文件清单沿用上一节。

## 2026-12-26 18:48 起 · 桌面缓存、旧构建和定位任务隔离复核（只检查）

18:51 根分区可用 72,855,740,416 字节（67.85 GiB），使用率 97%。本轮只记录清单，未删除文件或更改进程。低优先级检查目录、文件属性、依赖记录及当前用户可见进程，3 个进程受权限限制。相机、定位和遥操作入口 PID 与启动时间未变，未发现新增同类磁盘错误。

|优先候选|普通文件数|分配字节|影响|
|---|---:|---:|---|
|Steam 内嵌网页及着色器缓存|4,853|403,013,632|只含 htmlcache 内 Cache、Code Cache、GPUCache、ShaderCache、GrShaderCache，保留 SteamVR、配置、登录信息和客户端安装包。再次使用会生成缓存。|
|DexGym 旧测速专用 Inductor 生成代码|8,333|227,926,016|仅 ~/.cache/dexgym_speedup/inductor 下哈希命名的生成代码。保留调优配置、Warp、Triton 和公共缓存。后续首次编译可能变慢。|
|六处历史开发目录的 CMake 中间目标文件|189|57,872,384|只选有 .d 依赖记录且对应源码存在的 .o，保留源码、库、可执行文件及结果。重建时需重新编译。|

以上合计 688,812,032 字节（0.642 GiB）。复查时无可见进程引用、无文件身份变化。若随后获准清理仍应复查。清单存放于 Ubuntu `~/dexgym/artifacts/bimanual_hoi_s0/inventory_200g_20261222/review_20261226_1848/`。

- 旧 Claude CLI 2.1.285 和桌面组件 2.1.335 合计 0.615 GiB，当前入口及四个可见 CLI 进程使用 2.1.354。删除会损失旧版回退，建议保留。桌面端网页与 JS 缓存约 1.56 GiB，仍有打开的文件，待正常退出后再查。
- 公共 /tmp/torchinductor_ubuntu 有 21 个进程引用，包括定位进程。9 个禁用 Snap 版本均有第二个硬链接。模拟移除旧内核涉及 NVIDIA 驱动变动。均排除。未触碰模型、Actor、恢复点、实验结果、标定资产、原始录制或数据库。

## 2026-12-26 18:54 至 19:10 · 五类历史资产筛查（仅检查）

19:10 根分区剩余约 67.81 GiB，使用率 97%。本轮未删除、移动、压缩或停用任何候选，未更改运行环境。总计 **54.198 GiB 条件性候选**（58,194,710,528 字节）。其中 45.611 GiB 依赖旧环境退役，8.586 GiB 依赖工作树副本复验和 Git 保护。未列出可立即整批删除的项目。历史 NVMe 介质故障尚未排除，未做全盘内容比对。

### 旧环境与视觉工具

按文件分配块计算，限单链接常规文件。排除含 Actor、Replay、checkpoint 的文件名、权重与数据类后缀、配置及 Conda 元数据等。下表是退役空间估算，不能按后缀局部删包，否则会损坏环境。先确认对应工作流停用，在健康异盘备份，另建隔离环境验证依赖、扩展和本地安装包可用后，再按完整环境处理。包目录名记录不等价于可恢复备份。

|相对家目录路径|候选 GiB|需保留或确认的用途|
|---|---:|---|
|miniconda3/envs/wuji|7.696|旧 Wuji 开发及 IsaacLab 本地依赖|
|miniconda3/envs/manus_wuji_real|8.117|旧 MANUS 实机开发及本地重定向包|
|hoi_ws/object_scanner_runtime/.bundlesdf|6.995|物体扫描与重建|
|hoi_ws/object_scanner_runtime/.bundlesdf-fast|6.583|扫描加速版，未证明与上项互换|
|hoi_ws/hoi_mocap/envs/wilor|7.159|旧单目手姿推理入口，保留模型|
|h2o3d_bimanual_rl/.venv|1.059|旧双手任务|
|manus_wuji_real/.venv|1.025|另一套 MANUS 本地环境|
|d435-depth-benchmark/.pose-venv|1.057|旧 D435 基准环境，另行验证复现入口|
|hoi_ws/hoi_mocap/third_party/doper_eval/DOPER/.venv|5.921|旧 DOPER 评测，有 uv.lock，保留源码、权重和结果|

未计入 allo_track（6 组历史实验共 42 条链接）、anyhand（脚本中 111 个文件引用）、teleop、DexGym 主环境、FoundationPose、Metric6D、Isaac Sim 和定位系统。ISAACSIM_ROOT 出现在 7 个进程的环境中，含遥操作入口。未见直接加载该目录，但运行时仍可能调用。Isaac Sim 6.0.1 约 26.16 GiB 单链接文件全部保留。针对主要定位和遥操作目录抽查启动脚本、软链接与环境变量，未见直接依赖入选项。不可据此推断全部历史工作流可用。

### Git 工作树

57 条登记，43 个实际目录参与索引检查。排除有可见占用、索引或跟踪文件元数据异常、未跟踪结果或独有工作内容的目录。近期使用的 bimanual-core 另行保留。按路径、索引 blob、长度、inode、时间及链接数筛选非候选工作树中的对照副本。排除模型权重、Actor、Replay、恢复点等，不计整个目录。以下文件仍受 Git 跟踪，禁止直接按清单删除。待异盘备份并逐项比对实物内容后，优先采用受 Git 管理的退役或稀疏检出。

- 3 处共 9,073 项，2.584 GiB。bimanual-hoi-v1g-campaign.xP3ll6、s0-teacher-student-gt16-d435、wholebody_s0_precision_2026-11-13 的提交可从本地 origin 跟踪引用到达。尚未在新克隆中验证恢复。
- 5 处共 19,563 项，6.003 GiB。bimanual-hoi-depth-perf.bXBaXn、bimanual-hoi-v1f、bimanual-hoi-v1g-round3-e3a、bimanual-hoi-v1g-round3-series、cube1-gemv-bf16-20261210 的提交未被现有本地分支和远端跟踪分支覆盖。须先固定游离提交，验证归档可恢复。未创建分支或操作工作树。

### Replay、视觉权重和运行任务

- 在训练、工具及有关工作树等目标目录中按文件名含 replay 且至少 8 MiB 筛选，102 个路径按设备与 inode 去重后 66 份，约 292.19 GiB。46 份 checkpoint 或 recovery 类型均有对应模型，另有独立数据和历史运行记录。22k 测速 Replay 的 30 个硬链接仅占一份约 3.99 GiB。无充分证据可注销恢复点，全部保留。
- 旧单目 SAM3 和两份 SAM-3D 生成器合计约 14.01 GiB，模型清单有摘要且文件长度一致，未验证重新下载或恢复。检测到四组同尺寸权重，含不同场景模型和 best、last 文件。仅长度相同不能证明内容相同，全部排除。
- 低优先级检查，可见同用户进程未发现直接占用最终入选路径，3 个进程权限受限。相机、定位、遥操作的 PID 和启动时间一致。检查期间未发现新增同类磁盘错误。初次分类脚本的文件名类型错误已修复，统计采用成功重跑结果。
- Ubuntu 清单位于 `~/dexgym/artifacts/bimanual_hoi_s0/inventory_200g_20261222/review_20261226_1854/`。decision.gz 保存环境和工作树统计，keep-copies.gz 保存候选与保留副本对照，dist-names.gz 记录安装包目录，dep.gz、refs.gz、replays.gz、weights.gz 保存依赖和元数据。以上为审核记录，不是删除脚本。
