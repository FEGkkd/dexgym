# Cube1 single-trajectory tracking: results (2026-12-10)

Training runs in MuJoCo Warp (4096 worlds). Evaluation and videos use native MuJoCo on CPU, both at full 1 g.
The actor observation is unchanged; contact and other privileged signals appear only in reward and training.

## Generic recipe (round 11, used for both from-scratch runs)

```
--finger-contact-weight 0.15 --finger-contact-min 3 --finger-contact-threshold-mm 10 --rotation-recovery 0.15 60
--smoothness-scale 10 --action-ema-alpha 0.3 --wrist-ema-alpha 0.2 --tf32-matmul --adaptive-reset-fraction 0.5
--object-smoothness 0.15 1.0 0.03   [+ --wm-cuda-graph --wm-small-matmul for trajectory 2]
```

Launch from iteration 0: `LIBRARY=... CLIP=... Q=<rsi_qualification.json> scripts/bimanual_hoi_s0/cube1_scratch.sh NAME 5000 500 <recipe>`.
To continue a checkpoint whose replay was deleted, pass `v1g_train --warm-start CKPT` with a new output directory.

## Headline

| Run | Trajectory | Best checkpoint | Suite pass | Frame-0 rot rms / max | Finger cmd d2 |
|---|---|---|---|---|---|
| r11 (from r10@22000) | v3 3456ebf3/002030_002401, 12.5 s | 23000 | 54/59 | 1.3° p50 | 10.3 mrad |
| scratch (from 0) | same | 5000 | 50/59 | 2.2° | 5.1 mrad |
| scratch (from 0) | cube_db 6ae4d862/001029_001488, 15.9 s | 4500 | 62/66 | 3.2° / 14° | 4.4 mrad |
| warm start 4500→6000 | same | 5500 | 64/66 | 3.2° / 16° | 4.8 mrad |
| warm start 4500→6000 | same | 6000 | 60/66 | 2.3° / 11° | 4.6 mrad |
| scratch (from 0, 6000 it) | cube_db cc4365b8/000154_000635, 16.1 s | 6000 | 67/67 | 2.2° / 13° | 3.6 mrad |

All from-scratch runs first complete the full trajectory from frame 0 at about iteration 2500 to 3000. Their best checkpoints fall between 4500 and 6000. Intermediate iterations fluctuate, so choose the best checkpoint by evaluating every 500 iterations.

Checkpoints still on disk under `artifacts/cube1_v3/iterations/`. These are not in git.
- r10_wrist_support@22000
- r11_generic@23000 (with replay)
- s11_scratch@5000
- s2_6ae4d862@4500
- s2_ws4500@5500
- s2_ws4500@6000 (with replay)
- s3_cc4365b8@5500
- s3_cc4365b8@6000 (with replay)

## Iteration log


Score = completions out of 59 (23 multi-start + 3×12 perturbed frame-0) from cube1_robustness; also rot p50.
Constraint: no observation changes (teleop S0 deploy); privileged info only in reward/training.

| round | parent | change | best ckpt | 59-case | rot p50 | kept? |
|---|---|---|---|---|---|---|
| base | wm10x2048_from6000@10000 | (5x1024→10x2048 WM) | 10000 | 25 (15/4/2/4) | 6.5° | — |
| r01_fc3 | base@10000 | finger-contact bonus ≥3 fingers/hand, 10 mm, w=0.1 | 12500 | 44 (20/8/7/9); 11000: 39, 12000: 29 | 7.2° | yes — drops 12→1 |
| r02_noise | r01@12500 | + reset object noise ≤3 mm, ≤4°, p=0.5 (target: rot divergence after perturbations, frames 150–250) | 15000 | 34 (19/5/6/4); 13000: 33, 14000: 20; avg 29 vs r01 37 | 7.0° | no — rolled back to r01@12500 |
| r03_rotrec | r01@12500 | fc3 + wide rotation bonus w=0.15 σ=60° (recovery gradient beyond 60° error) | 15000 | 46 (20/9/8/9); 13000: 40, 14000: 36; avg 40.7; avg-weights(14k,15k) 42 with 23/23 multi | 5.2° (pos 2.4 mm) | yes |
| r04_rotrec25 | r03@15000 | rotation bonus w 0.15→0.25 | 17500 | 37 (19/7/6/5); 16000: 35, 17000: 30; avg 34 vs r03 40.7 | 5.4° | no — rolled back to r03@15000 |
| r05_term60 | r03@15000 | r03 config + training-only rotation termination 90°→60° (sustained 10 steps); failures concentrate in left-hand/right-regrasp phase f140–200 | 16000 | 16000: 47 (21/8/8/10) rot 4.0°; 17000: 37; 17500: 19 (new failures f400–450); avg 34.3 | 4.0° @16000 | no — unstable; rolled back to r03@15000 |
| r06_lr05 | r03@15000 | r03 config + actor learning rate ×0.5 (1e-4→5e-5) to damp milestone oscillation | 16000 | 16000: 40, 17000: 25, 17500: 35; avg 33.3; still oscillates | 4.7° @16000 | no — rolled back to r03@15000 |
| r07_smooth10 | r03@15000 | r03 config + action-rate/acceleration cost ×10 (chris: visible jitter; finger cmd 2nd diff ~70× reference) | 17500 | 16000: 38, 17000: 38, 17500: 35 (19/6/7/3); avg 37 vs 40.7 but steadier; finger cmd d2 138→42 mrad, obj ang-acc 13.5×→8.6× ref | 6.2° | yes — jitter is a deployment requirement; robustness within milestone noise |
| (paused by chris after r07, 07:17 UTC) | | | | | | |

From r08 (chris, 07:33 UTC): rounds are 2000 iterations, evaluated once at the end.

| r08_ema03 | r07@16000 (chris) | + EMA action filter α=0.3 on the residual action (training, imagination, evaluation, deployment) + TF32 matmul | 18000 | 39 (20/6/10/3); finger cmd d2 42→18 mrad, action rate 60→29/s, obj ang-acc 7.5× ref; train reward 0.79→1.0 | 2.9° (pos 1.7 mm) | yes |
| r09_regrasp | r08@18000 | + reset focus: 30% of resets from frames 80–200; + left-hand contact boost w=0.15 (target min(3, ref)) in frames 80–200. Cause: sim left hand ~1 finger vs ref 3 during right-hand regrasp; jitter bursts correlate 0.82 with rotation error | 20000 | 42 (22/7/8/5); regrasp f125–225 rot max 64→36°, left fingers 1.1→1.5; finger d2 18→15.5 mrad, wrist jerk 4.2→3.5 mm, obj ang-acc 7.5×→5.7× | 2.0° (pos 1.2 mm) | yes |
| r10_wrist_support | r09@20000 | (chris: both) wrist EMA α 0.3→0.2 (fingers stay 0.3); left-hand contact boost 0.15→0.3 and windows (boost + reset focus) moved to frames 60–200 | 22000 | 56 (22/12/12/10); only 3 drops at f50; regrasp f125–225 rot max 36→21°, left fingers 1.5→2.2; wrist jerk 3.5→2.6 mm, obj ang-acc 5.7×→3.7× | 1.6° (pos 1.0 mm) | yes |
| r11_generic | r10@22000 | generic recipe (chris; two earlier starts stopped at 22835 and ~22100 while choosing hand weights): no frame windows; adaptive reset share .25→.5; contact weight .15 both hands, all frames; + object acceleration tracking w=.15 (σ 1 rad/s, 0.03 m/s per control) | 24000 | 35 (20/5/5/5); frame-0 rollout fails at f110; drops at f50 ×8; finger d2 14.6→27 mrad, obj ang-acc 3.7×→10.8×; left fingers 2.5→1.9 (train reward/failures looked better) | 1.6° | no — rolled back to r10@22000 |

**r11 re-analysis (2026-12-09):** r11@23000 evaluated afterwards: 54/59 (21/12/12/9), frame-0 complete, rot rms 1.8°, finger d2 10.3 mrad, obj ang-acc 2.3× ref, regrasp rot max 6° — best smoothness so far. The collapse is between 23000 and 24000 while Warp training metrics kept improving (task failures 1.15→0.78/iter, adaptive bins 64–127 failure rate fell 2.5e-3→0.9e-3). End-only evaluation missed it. Generic sampler gave bins 64–127 11% of starts vs 20% under the r10 window.

**s11_scratch (from iteration 0, r11 generic recipe, seed 49, 69 min wall):** 3000: 48/59 (first full frame-0 completion); 4500: 51/59; 5000: 50/59, rot p50 1.7°, frame-0 rot rms 2.2°, finger d2 5.1 mrad, obj ang-acc 2.1×, wrist jerk 1.49 mm. Compared with r11@23000 (54/59, 1.3°, 10.3 mrad, 2.3×): slightly less accurate, about half the finger jitter.

## 2026-12-09 · 22k 基线上 WM CUDA Graph

两组均为 r10@22000 出发，4096 环境与 10×2048 WM 窗口，独占 RTX 5090 各跑 300 轮。去掉第 1–99 轮后，整轮 0.843→0.689 s（耗时下降 18.25%，吞吐增加 22.33%），WM 0.512→0.360 s，采集 0.170→0.167 s，显存 +148 MiB。严格 FP32 首步损失、梯度和连续十次参数误差为 0，双向续训通过。速度低于计划门槛，停止在该阶段，2000 轮对照与 BF16 未启动。图模式默认关闭。报告见 `docs/experiments/cube1_training_speedup_results_2026-12-09.md`。

## 2026-12-09 · Replay 采样加速步骤 1

分项计时与 ABAB 守护部署在隔离工作树。CPU 回归 20 通过、2 项 CUDA 跳过，连续 10 次 Replay 采样逐位一致。第一组等待独占，初次守护记录 CPU load1 7.12，另有远程桌面 GPU 上下文。当前没有正式耗时或取数占比。详见 `docs/experiments/cube1_replay_sampling_speedup_step1_2026-12-09.md`。

首轮 ABAB 四组完成，重复均值与时间覆盖通过。CPU 独占不通过，图模式取数加传输诊断占比 26.72%。复测 B1 的 CPU load1 再超 2，只停止自有试验。按计划不进入步骤 2。

**s2_6ae4d862 (trajectory 2, cube_db 6ae4d862/001029_001488, 15.9 s, from iteration 0, same r11 generic recipe + --wm-cuda-graph --wm-small-matmul, 0.50 s/it):** suite is 66 cases here (30 multi-start). 2500: 31/66; 3000: 58/66 (first full completion); 3500: 61; 4000: 58; **4500: 62/66, frame-0 rot rms 3.2° p95 6.0° max 14°, pos rms 2.0 mm, finger d2 4.4 mrad, obj ang-acc 2.1×, wrist jerk 1.35 mm**; 5000: 61/66 but frame-0 lost at frame 265, finger d2 8.3 mrad. Training crashed once at 4500 save (disk full); old replay files of s11_scratch and s2 <4000 deleted, resumed from 4000.

**s2_ws4500 (trajectory 2 continued 4500→6000 with `--warm-start`: full learner state from s2@4500, fresh replay collected by the restored actor):** 5000: 58/66, frame-0 rot rms 3.4°; **5500: 64/66 (only 2 large-perturbation drops), rot p50 1.8°, frame-0 rot rms 3.2° max 16°, finger d2 4.8 mrad**; 6000: 60/66, best frame-0 accuracy (rot rms 2.3°, p95 4.2°, max 11°), rot p50 1.6°, finger d2 4.6 mrad, obj ang-acc 1.8×. Kept 5500 and 6000 (with replay); 5000 deleted.

**s3_cc4365b8 (trajectory 3, cube_db cc4365b8/000154_000635, 16.1 s, from 0, same recipe as s2, 6000 it, 55 min):** suite 67 cases (31 multi-start). 2500: 61/67 (first full completion); 3000: 66; 3500: 67/67; 4000: 66; 4500: 60; 5000: 64; 5500: 67/67; **6000: 67/67, rot p50 1.7°, frame-0 rot rms 2.2° p95 3.9° max 13°, finger d2 3.6 mrad, obj ang-acc 2.0×, wrist jerk 1.18 mm**. Kept 5500 and 6000 (with replay).

**r12_sim2real (trajectory 1, from 0, 6000 it, r11 recipe + `--robustness-ramp 500 2500`: sensing noise/latency/refresh hold/dropouts/finger delay ramped 500→2500, friction ×0.7–1.3, mass ×0.95–1.05, kp ×0.85–1.15, damping ×0.8–1.2 from iteration 0; 0.57 s/it, 68 min):** clean suite / deploy suite (full sensing + friction×mass corners): 2000 21/15 (first frame-0 completion); 3000 50/45; 4000 53/54; 4500 55/54; 5000 57/53; **5500 57/59 clean, 57/59 deploy, frame-0 clean rot rms 3.8° (deploy 4.8°), finger d2 4.4 mrad**; 6000 57/55. Reference: the clean-trained s11_scratch@5000 scores 50/59 clean but 25/59 on the deploy suite. Deploy failures at 5500: two large-perturbation starts at friction ×0.7. Kept 5500 and 6000 (with replay).
