# S0 双手操作实验 · gt16 → S1-D → D435 L4

双手从预持状态执行同一条参考轨迹。仿真摩擦系数 0.22，控制 50 Hz，标准轨迹 944 拍。Student 从当前手物点云、随参考推进的目标点云和 667 维数值观测预测 52 维残差，推理时无需当前物体真值或 Teacher。

![操作能力与点云消融](figures/04_results.png)

| 实验 | 主要结果 | 记录 |
|---|---|---|
| Teacher · gt16@53000 | 从 gt14@47000 续训，保留第 53000 次迭代的 actor | [训练配置](results/gt16.json) · [每 100 次迭代的均值](results/gt16_training.csv) |
| Stage 1 · S1-D@R8 | E2 完成 180/185，同批 Teacher 183/185。冻结当前云后 E3 从 23/23 降到 0/23 | [验收](EVAL_S1D_R8.md) · [逐例数据](results/s1_cases.json) |
| Stage 2 · L4@R3 | E2 混合时序 181/185，load 179/185，同批 Teacher 185/185。load 冻结当前云后 E3 从 23/23 降到 8/23 | [训练](L4_TRAIN.md) · [验收](L4_R3_E23.md) · [逐例数据](results/acceptance_cases.csv) |
| 独立工位 Sim2Sim | load，种子 1000，加入实测缺失和外参偏移后 899/944 拍达标，末 10 拍均达标 | [回放条件](L4_R3_SIM2SIM.md) · [汇总](results/sim2sim_field_1000.json) |
| GPU 只读回放 | 6 轮共 5,664 拍，最大耗时 15.63 ms，超过 20 ms 的有 0 拍 | [计时口径](L4_R3_GPU_50HZ.md) · [计时 CSV](results/timing/) |

**如何解读**　E2 统计执行到终点的案例数。单拍达标要求位置误差 ≤10 mm 且旋转误差 ≤15°。E3 只冻结指定输入，其他输入继续更新。混合时序按案例从 normal、busy、load 中各选一档，三档单列结果有重叠。两阶段各自使用同批 Teacher 作为对照。

冻结当前云会降低完成率，说明策略确实使用实时反馈。单轨迹实验还不能证明能跟随任意新目标。持续角速度扰动后，Student 的恢复能力仍低于 Teacher。只读回放未下发动作，耗时不包含相机传输和执行器响应，尚未验证实机闭环。

## 代码与设计

### Teacher

![Teacher 训练架构](figures/01_teacher.png)

[训练入口](../../../scripts/bimanual_hoi_s0/cube1_gt/train.sh) · [训练循环](../../../source/dexgym/tasks/direct/bimanual_hoi_s0/supermimic/v1g_train.py) · [实验参数](results/gt16.args)

### Stage 1 · 完整手物混合云

![固定工作区的双路点云](figures/02_student.png)

[模型](../../../tools/s0_fixed_1219/model.py) · [DAgger](../../../tools/s0_fixed_1219/dagger.py) · [评测](../../../tools/s0_fixed_1219/evalfinal.py) · [前置检查](PREFLIGHT.md)

本版保留 Teacher 对应的数值编码与控制层初始化，视觉和 GRU 从头学习，训练监督为 Teacher 残差动作。目标点云和当前混合云使用同一固定工作区，各自保留占用和颜色信息。

### Stage 2 · 单视角适配

![从完整点云到带延迟的相机点云](figures/03_D435.png)

[观测生成](../../../tools/s0_stage2_1220/observer.py) · [分级零样本测试](ZERO_SENSOR.md) · [训练入口](../../../tools/s0_stage2_1220/l4_dagger.py) · [实际配置](results/L4_RUN.config.json) · [验收脚本](../../../tools/s0_stage2_1220/cloud/L4_D_s1000/accept_r03/)

### Sim2Sim 与只读部署

![从相机和关节反馈到双腕与手指目标](figures/05_deploy.png)

[独立工位](../../../tools/s0_sim2sim_lab_20261218/) · [仿真闭环](../../../tools/s0_stage2_1220/sim2sim_r3/) · [只读桥接、CUDA 推理与测试](../../../tools/s0_stage2_1220/r3_bridge/)

## 结果复核

从仓库根目录运行。仅需 Python 3.10+ 标准库，无需权重、GPU 或相机。脚本按云端打包规则校验 26 份源码指纹，从 CSV 重算 L4 E2、E3 完成数和达标拍，并核对计时表与策略版本。

```bash
python3 docs/experiments/s0_teacher_student_gt16/verify.py
```

[三份权重清单](weights.json) 包含原实验根目录下的相对路径、字节数和 SHA-256。[标准校验文件](weights.sha256) 可供 `sha256sum -c` 使用。在持有离线权重的机器上，以下命令只读文件并计算哈希。

```bash
python3 docs/experiments/s0_teacher_student_gt16/verify.py --weights-root "$HOME/dexgym"
```

## 训练与复现实验的边界

分支以 `99f68e50` 的 Teacher 源码为基线。公开内容包括代码、配置、统计结果和校验清单。模型文件、原始轨迹、相机原始数据、回放快照和本地训练包均保留在离线环境。历史报告里的本地路径指向原实验归档。

下列命令记录原实验参数，仅供已备齐输入的独立环境使用。需保留原实验布局，`~/dexgym/tools` 放置本分支工具，`~/dexgym/worktrees/cube1-gt` 放置对应 Teacher 代码和资产。Stage 1 的部分脚本使用 `/home/ubuntu/dexgym` 绝对路径。环境还依赖 `hoi_ws` 中的参考轨迹库、`cube1-single-traj` 的起步资格文件、gt14 训练断点和 gt16 导出的 actor。L4 还需要 [清单中的相机输入](results/L4_RUN.config.json)、`checks/nominal.npz` 和 S1-D R8 权重。Sim2Sim 与只读桥接依赖本地工位资产、`teleop_ws` 及标定文件。

**Teacher**　[训练脚本](../../../scripts/bimanual_hoi_s0/cube1_gt/train.sh) 已经内置基础参数，只追加本次的覆盖项。`gt16.args` 记录展开后的完整参数。示例使用独立运行名，后续脚本锁定原始实验权重哈希。

```bash
cd ~/dexgym/worktrees/cube1-gt
WARM="$PWD/artifacts/cube1_gt/runs/gt14/checkpoint_47000.pt" \
  bash scripts/bimanual_hoi_s0/cube1_gt/train.sh gt16_repro 55000 \
  --reset-focus 560 720 0.4 --static-starts 0.5 --actor-lr-scale 0.25 \
  --reset-object-noise 10 10 0.5 --object-kicks 0.015 0.15 2.5
```

**Stage 1**　R0 做 5,000 步行为克隆，R1–R3 每轮 2,000 步，R4–R8 每轮 3,000 步。第二次调用从同一输出目录的 R3 断点继续。示例使用新目录重新采集 R0。

```bash
cd ~/dexgym/tools/s0_fixed_1219
run="$PWD/runs/repro_D_s1000"
opts=(--arch D --seed-base 1000 --out "$run" --frames0 200000 --frames 150000
      --steps0 5000 --batch 416 --batch-max 416 --fixed-batch --window 24 --burn 8
      --lr 3e-4 --teacher-lr-scale .2 --workers 24 --K 12 --gpu-from 2 --gpu-N 1536
      --gpu-frames 300000 --data-store cpu --rsi-share .15 --zero-mid .33 --rsi-from 4)
./run.sh dagger.py "${opts[@]}" --rounds 4 --steps 2000
./run.sh dagger.py "${opts[@]}" --rounds 9 --steps 3000
./run.sh evalfinal.py "$run/rounds/r08.student.pt" "$run/eval" --workers 28 --K 12 --repeats 2
```

**Stage 2**　[依赖版本](../../../tools/s0_stage2_1220/l4-requirements.txt) · [预检和打包说明](../../../tools/s0_stage2_1220/L4_PREP.md)。R0 从原 S1-D R8 初始化，三档时序按片段均衡。R0–R3 每轮 3,000 步。`--plan` 只核对输入并列出计划。两条带 `--execute` 的命令分别训练 R0 和续训 R1–R3，续训前应检查 R0 的开发集结果。

```bash
cd ~/dexgym/tools/s0_stage2_1220
./run_l4.sh l4_dagger.py --plan
./run_l4.sh l4_dagger.py --execute --last-round 0 --out "$PWD/runs/repro_L4"
./run_l4.sh l4_dagger.py --execute --resume --last-round 3 --out "$PWD/runs/repro_L4"
```
