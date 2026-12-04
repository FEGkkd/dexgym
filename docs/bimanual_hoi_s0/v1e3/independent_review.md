# V1-E.3 独立证据复核与可视化

复核直接读取冻结的物理评估目录。物体位置和旋转误差由实际求解端点和保存的递推预测重新计算。旋转角用 SO(3) 相对矩阵的迹和反对称部计算，在接近 180° 时避免弦距导致的精度损失。每个时间步和接触分组分别核对有效样本数、独立源回合数、均值、RMSE、中位数、P90、P95 和最大值。

四臂动作扰动可按实际回合、方向和物理步对齐。复核会从真实正负分支重新计算平移和旋转响应，检查重复求解噪声过滤、方向符号、余弦和有效分母。提供接触采集目录后，还会从归档的源快照独立校验每个分支的关节位置、速度、求解器 warm-start 和任务记忆。逐分片物理预算核查使用 `valid` 和实际 `physical_substeps`，同一份真实采样不会因训练多次而累加。

## 复算命令

```bash
bash scripts/supermimic/host.sh docs/bimanual_hoi_s0/v1e3/independent_review.py \
  --qualification artifacts/v1e3/qualification \
  --contact-source artifacts/v1e3/qualification_contact \
  --primary-checkpoint artifacts/v1e3/wm_d0/best.pt \
  --release artifacts/v1e3/replay/train \
  --release artifacts/v1e3/replay/development \
  --release artifacts/v1e3/replay/qualification \
  --native-keypoints \
  --output artifacts/v1e3/independent_review.json
```

路径以实际运行目录为准。开发集复核需要显式传入 `--evidence-split development`，报告将标记 `DEVELOPMENT_ONLY`。可按需去掉外部数据参数，复核 JSON 会记录缺失的证据。指定主模型检查点时，复核另用 CPU 从同一真实初态和四步已执行命令计算固定样本，核对保存的预测。该检查只读取初始世界状态、初始腕部历史和已执行命令，并比较实际模型哈希。全部过程只读原始证据。

`--native-keypoints` 用同一编译场景的 Native MuJoCo 位置运动学复算每个有效 H4 端点。每只手读取腕部原点、15 个关节锚点、5 个指尖站点，逐条取 42 个点的最大误差，再核对各组分母和分位数。只在独立的 `MjData` 中重建观测位姿，无须再次推进物理求解。

## 六张图与预测视频

```bash
bash scripts/supermimic/host.sh \
  -m dexgym.tasks.direct.bimanual_hoi_s0.supermimic.basic_dynamics.figures \
  --manifest artifacts/v1e3/figure_inputs.json --output artifacts/v1e3/figures

MUJOCO_GL=egl bash scripts/supermimic/host.sh \
  -m dexgym.tasks.direct.bimanual_hoi_s0.supermimic.basic_dynamics.visualize \
  --qualification artifacts/v1e3/qualification --output artifacts/v1e3/visualization
```

图表注册使用相对于注册文件的路径。示例中的模型名应与独立资格报告的注册键一致。每个 `scaling` 点需要对应一次测得的独立数据规模对照，单纯增加对同一数据的优化器更新只改变标注。

```json
{
  "models": [
    {
      "label": "WM-D0",
      "qualification_model": "d0",
      "training_log": "wm_d0/train.jsonl",
      "prediction_report": "qualification/qualification.json",
      "scaling": []
    }
  ]
}
```

视频使用同一独立资格集里已经生成的实际 Warp 状态和模型递推状态，以相同视角并排渲染。接触分类使用真实物理标签，候选按模式选取中位误差并补充 H4 达标与最大误差案例。手指主导标签依据实际下发指令中手指变化量、腕部变化上限、已求解接触及物体运动。若一个模式未出现，清单显式记录覆盖缺口。视频逐帧标实际时间并放慢播放。预测画面可通过保存的 NPZ 复现。

## 本地验算范围

CPU 夹具覆盖七项检查。包括代表性失败保留、实测未来标签被篡改时递推预测不变、独立 SO(3) 旋转和错误分母拒绝、接近 180° 时的旋转精度、正负分支调换检测、Native 42 点最大误差，以及图表对资格报告缺失字段的处理。正式结果以真实数据生成的 `independent_review.json`、`figure_manifest.json`、`visualization_manifest.json` 与原始归档为准。
