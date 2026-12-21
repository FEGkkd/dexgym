# S0 L4 R3 验收数据包

公开结果可直接运行 `python3 docs/experiments/s0_teacher_student_gt16/verify.py` 复核。以下步骤适用于持有完整离线归档的环境，原始包与快照未提交。

## 只复算指标

在本目录用 Python 3.10 或更新版本运行。除了标准库不需要其他包，以下操作不加载策略、仿真或 GPU。解包器先比对各包的 SHA-256，若遇到不同内容的同名结果则停止。

```bash
python3 -B accept_unpack.py lock teacher normal busy load w06
python3 -B accept_metrics.py --root raw --out results --strict
python3 -B accept_w06_stats.py
python3 -B accept_view.py
```

- `raw/protocol.json` 是开跑前锁定的任务、历史摩擦倍率、权重和相机文件指纹。各档逐例相机起点、任务编号和实际施加的扰动在 `raw/jobs_*.json`。
- `raw/E2_*.json`、`raw/REPEAT_*.json`、`raw/E3_*.json` 包含原始执行结果。每拍用未舍入的 `in_band` 判断达标，曲线坐标保留两位小数。E3 的 live 复用同档 E2，混合主表也取自三档已执行的记录。
- `results/acceptance.json`、`acceptance_cases.csv`、`acceptance_events.csv` 分别提供汇总、逐例和逐次推扰。通过 `suite/profile/case_index/rep/mode` 定位，事件再加 `kick_index`。完整表格在 `results/acceptance.md`。
- `w06/bank.json` 与归档根目录中的原 `bank.json` 校核相同的 104 个快照。`w06/plan.json` 记录推扰向量和相机时间。`w06/forks.json` 记录输入、首拍动作和点云摘要，逐快照核验 11 个副本。`w06/cases.json` 记录 1,664 条分叉。原 `w06/summary.json` 沿用早期取整口径，正文使用 `results/w06_exact.json`、`results/w06_cases.csv` 的未舍入达标标志。每组每次分叉最多 150 拍。
- `results/L4_R3_E23.html` 为离线图表。CSV 使用 UTF-8 BOM。跨平台文本可统一换行符再比较。

## 云端执行记录

在云端沿用原 L4 训练环境、相机时序和权重。固定路径的环境变量在 `cloud_l4.sh`。在独立副本上由 `accept_setup.py` 校验训练文件，启用 `run_accept.sh` 入口，追加逐拍达标标志与摩擦读回。检查点和原始训练包只读。下列命令记录已执行的步骤，仅用于复现实验时查阅，复算指标无需执行。

```bash
# S 为云端 L4 目录，A 为本次独立评测目录，LA 为副本内的 run_accept.sh
# CK 为 runs/L4_D_s1000/rounds/r03.student.pt
bash "$LA" accept_l4.py plan
bash "$LA" accept_l4.py load --workers 8 --K 8
bash "$LA" accept_l4.py normal busy --workers 8 --K 8
bash "$LA" accept_l4.py teacher --workers 6 --K 8
bash "$LA" accept_w06.py --checkpoint "$CK" --out "$A/w06" --bank "$A/bank" --workers 8 --K 8
```

原生 CPU 物理，Student 的视觉推理使用云端 GPU。评测按空闲槽位组批，固定任务、种子和相机时序不保证 BF16 批推理与单环境逐位一致。重跑使用新的独立输出目录。原快照来自本项目，`W06_original.tgz` 的 SHA-256 为 `b7fd46262ecd324b89efa3fc5010d494a44c3079dccdc7a0626eceac861218c5`。仅在可信来源且摘要匹配时使用其中的序列化状态。
