"use strict";
const byId = id => document.getElementById(id);
const fmt = value => Number.isFinite(value) ? new Intl.NumberFormat("zh-CN", {maximumFractionDigits: 3}).format(value) : "—";
const label = (id, text) => { byId(id).textContent = text; };
const wall = value => value ? new Date(value).toLocaleString("zh-CN", {timeZone:"Asia/Shanghai",hour12:false}) : "—";
const stages = ["数据核验", "任务实现", "CPU / GPU 回归", "4096 环境预检", "训练", "评估与归档"];
let snapshot = null;
function pairs(id, rows) {
  const target = byId(id);
  target.replaceChildren(...rows.flatMap(([key, val]) => {
    const a = document.createElement("dt");
    const b = document.createElement("dd");
    a.textContent = key;
    b.textContent = val;
    return [a, b];
  }));
}
function draw() {
  const canvas = byId("chart");
  const metric = byId("metric").value;
  const values = (snapshot?.training || []).map(row => [row.learner_iteration, row.metrics?.[metric]])
    .filter(([x, y]) => Number.isFinite(x) && Number.isFinite(y));
  const w = Math.max(canvas.clientWidth, 10);
  const h = Math.max(canvas.clientHeight, 10);
  const ratio = window.devicePixelRatio || 1;
  canvas.width = w * ratio;
  canvas.height = h * ratio;
  const ctx = canvas.getContext("2d");
  ctx.scale(ratio, ratio);
  if (!values.length) {
    ctx.fillStyle = "#4b6570";
    ctx.font = "14px Segoe UI";
    ctx.fillText("等待实际训练记录", 15, 30);
    label("series-note", "有记录后按外层迭代绘制。");
    return;
  }
  const ys = values.map(([, y]) => y);
  const lo = Math.min(...ys), hi = Math.max(...ys);
  const start = values[0][0], end = values.at(-1)[0];
  const xx = x => 46 + (x - start) * (w - 60) / Math.max(1, end - start);
  const yy = y => h - 27 - (y - lo) * (h - 50) / Math.max(hi - lo, 1e-8);
  ctx.font = "11px Segoe UI"; ctx.fillStyle = "#4b6570"; ctx.strokeStyle = "#c5d5d7";
  for (const [y, px] of [[lo,h-27],[hi,23]]) {
    ctx.beginPath();ctx.moveTo(46,px);ctx.lineTo(w-14,px);ctx.stroke();ctx.fillText(fmt(y),4,px+4);
  }
  ctx.strokeStyle = "#006d77";ctx.lineWidth = 2;ctx.beginPath();
  values.forEach(([x,y],i) => i ? ctx.lineTo(xx(x),yy(y)) : ctx.moveTo(xx(x),yy(y)));
  ctx.stroke();
  ctx.beginPath();ctx.arc(xx(end),yy(ys.at(-1)),3,0,Math.PI*2);ctx.fillStyle="#006d77";ctx.fill();
  ctx.fillText(fmt(start),46,h-8);ctx.fillText(fmt(end),w-49,h-8);
  label("series-note", `最新 ${fmt(ys.at(-1))} · ${values.length} 条实际记录`);
}
function render(s) {
  const info = s.status || {};
  const run = info.active_run || {};
  const metric = s.training.at(-1)?.metrics || {};
  const gpu = s.resources.gpu?.[0] || s.resources.gpus?.[0] || {};
  const current = info.phase_index ?? 0;
  label("phase", info.training_started && (metric.updates_actor ?? 0) === 0 && s.runtime.state === "TRAINING"
    ? "C0 · World Model 训练" : info.phase_label || "等待读取运行状态");
  label("message", info.message || "");
  label("identity", run.run_id || s.ledger.campaign_id || "");
  label("connection", "已连接");
  label("freshness", wall(s.refreshed_at));
  const sampling = s.collection?.pid === run.pid ? s.collection : {};
  const activeIteration = sampling.outer_iteration_in_progress;
  const iteration = Math.max(s.training.at(-1)?.learner_iteration ?? 0, info.iteration ?? 0,
    Number.isInteger(activeIteration) ? activeIteration - 1 : 0);
  label("iteration-number", `${fmt(iteration)} / ${fmt(info.target_iterations ?? 8000)}`);
  byId("iterations").value = iteration ?? 0;
  label("iteration-live", Number.isInteger(activeIteration)
    ? `采样至第 ${fmt(activeIteration)} 轮 · ${fmt(sampling.control_batches)} 个控制批次 · ${fmt(sampling.world_model_optimizer_steps)} 次 World Model 更新`
    : "");
  byId("stages").replaceChildren(...stages.map((name, i) => {
    const li = document.createElement("li");
    li.textContent = name;
    li.className = i === current ? "current" : i < current ? "complete" : "";
    if (i === current) li.setAttribute("aria-current", "step");
    return li;
  }));
  label("envs", fmt(info.live_envs ?? metric.num_envs));
  label("envs-detail", `正式目标 ${fmt(info.target_envs ?? 4096)}`);
  label("pid", s.runtime.pid_observation === "OBSERVED" ? fmt(s.runtime.pid) : "—");
  label("pid-detail", info.training_started ? s.runtime.state :
    s.runtime.pid_observation === "OBSERVED" ? "预检进程 · 正式训练尚未启动" : "正式训练尚未启动");
  const used = Number(gpu.memory_used_mib ?? gpu["memory.used"] ?? NaN);
  const total = Number(gpu.memory_total_mib ?? gpu["memory.total"] ?? NaN);
  label("memory", Number.isFinite(used) ? `${fmt(used/1024)} / ${fmt(total/1024)} GiB` : "—");
  const gpuProcess = s.resources.gpu_processes?.find(row => Number(row.pid) === run.pid);
  const gpuProcessMemory = Number(gpuProcess?.used_gpu_memory ?? NaN);
  label("gpu-name", (gpu.name || "等待读取 GPU") + (Number.isFinite(gpuProcessMemory)
    ? ` · 本进程 ${fmt(gpuProcessMemory / 1024)} GiB` : ""));
  label("transitions", fmt(sampling.complete_transitions ?? metric.physics_transitions ?? metric.actual_transitions));
  label("fps", Number.isFinite(sampling.complete_transitions) ? "已完成的有效转移" :
    Number.isFinite(metric.physics_fps) ? `${fmt(metric.physics_fps)} 拍 / 秒` : "等待实际采样");
  const val = s.evaluation.at(-1);
  const matched = val ? s.evaluation.filter(row => row.learner_iteration === val.learner_iteration) : [];
  pairs("validation", matched.length ? [["轮次", fmt(val.learner_iteration)],
    ["Actor 训练状态", (val.prior_actor_optimizer_steps ?? metric.updates_actor ?? 0) > 0 ? "已更新权重" : "C0 未训练 Actor"],
    ...matched
    .filter(row => ["B0","B54","B14-mask","B40-mask"].includes(row.policy))
    .map(row => [row.policy, `腕 P95 ${fmt(row.metrics?.wrist_p95_mm)} mm · 十指 P95 ${fmt(row.metrics?.dynamic_p95_mm)} mm · 执行 ${fmt(row.metrics?.physical_completion_pct)}%`])]
    : [["状态","等待实际 MuJoCo 评估"]]);
  const wm = s.world_model?.s05_v1;
  byId("c0-figure").hidden = !wm?.plot_available;
  if (wm?.plot_available) {
    const image = byId("c0-image");
    const plot = `/v1/c0-plot.png?v=${encodeURIComponent(wm.checkpoint)}`;
    if (image.getAttribute("src") !== plot) image.src = plot;
  }
  pairs("wm-qualification", wm ? [
    ["Checkpoint", wm.checkpoint],
    ...wm.horizons.map(row => [`${row.steps} 步`, `十指 P95 ${fmt(row.tip_p95_mm)} mm · 关节速度 P95 ${fmt(row.qd_p95_rad_s)} rad/s`]),
    ...(Number.isFinite(wm.stationary_tip_drift_p95_mm)
      ? [["静止指尖漂移 P95", `${fmt(wm.stationary_tip_drift_p95_mm)} mm`]] : []),
    ...(Number.isFinite(wm.eight_step_reward_gap_p95)
      ? [["八步回报偏差 P95", fmt(wm.eight_step_reward_gap_p95)]] : []),
    ["状态", wm.numeric_pass ? "已达到数值阈值 · 独立资格待核验" : "存在未达标数值 · 正式 Actor 暂停"],
  ] : [["状态", "等待实际物理预测对照"]]);
  const capacities = new Map();
  for (const row of s.preflight || []) {
    if (Number.isInteger(row.n) && ["SIGNED_TASK_PREFLIGHT","WARP_REAL_INPUT_PHYSICS_PROBE"].includes(row.event)) {
      if (row.event === "SIGNED_TASK_PREFLIGHT" || !capacities.has(row.n)) capacities.set(row.n, row);
    }
  }
  const capRows = [...capacities].sort(([a], [b]) => a - b).map(([envs, row]) => [
    `${fmt(envs)} 环境`, `${fmt(row.physical_substeps)} 个物理子步 · ${fmt(row.seconds)} s · ${row.event === "SIGNED_TASK_PREFLIGHT" ? "含安全检查" : "Warp 探测"}`
  ]);
  const bank = s.data?.usable_ticks;
  pairs("preflight", [
    ["候选库", Number.isFinite(bank) ? `${fmt(bank)} 拍 · Train ${fmt(s.data.train_ticks)} · Validation ${fmt(s.data.validation_ticks)}` : "等待读取"],
    ...capRows,
  ]);
  pairs("checkpoints", Object.entries(info.checkpoints || {}).length
    ? Object.entries(info.checkpoints).map(([key,val]) => [key,String(val)]) : [["状态","等待检查点落盘"]]);
  byId("events").replaceChildren(...s.events.slice(-7).reverse().map(row => {
    const li = document.createElement("li");li.textContent = row.message || row.event || ""; return li;
  }));
  label("log", typeof info.log_tail === "string" && info.log_tail ? info.log_tail : info.message || "等待运行日志");
  draw();
}
async function refresh() {
  try {
    const response = await fetch("/api/snapshot", {cache:"no-store"});
    if (!response.ok) throw new Error("请求失败");
    snapshot = await response.json();
    render(snapshot);
    byId("connection").classList.remove("alert");
  } catch {
    label("connection", snapshot ? "连接中断 · 保留上一份快照" : "无法连接监控服务");
    byId("connection").classList.add("alert");
  }
}
byId("metric").addEventListener("change", draw);
window.addEventListener("resize", draw);
refresh();
setInterval(refresh, 4000);
