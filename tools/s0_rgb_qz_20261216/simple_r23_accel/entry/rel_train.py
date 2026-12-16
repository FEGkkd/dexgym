"""Train R1 or R2 from scratch, or resume the exact same run."""
import argparse
import json
import math
import os
from pathlib import Path
import random
import shutil
import time
from tempfile import TemporaryDirectory

import mujoco as mj
import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

from build import (OnlineReplay, capture_physical_checkpoint, fit_prefill_normalizers,
                   replay, restore_physical_checkpoint)
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.online_training import get_rng, restore_rng
from rel_build import MAX_AUX_RATIO, make
from relation import VISION_BATCH

# WM_ACCEL: optional per-stage wall clock, synchronised so GPU work is attributed to its stage.
STAGE_TIMING = os.environ.get("DEXGYM_STAGE_TIMING") == "1"


def stage_clock():
    if STAGE_TIMING:
        torch.cuda.synchronize()
    return time.monotonic()


def checkpoints(path):
    return sorted(d for d in path.glob("ckpt_??????")
                  if d.name[5:].isdigit() and not d.is_symlink()
                  and (d / "learner.pt").is_file() and (d / "replay.pt").is_file())


def point_latest(path, slot):
    tmp = path / ".next"
    tmp.write_text(slot.name)
    tmp.replace(path / "latest")


def save(e, valid, path, ident):
    slot = path / f"ckpt_{e.iteration:06d}"
    with TemporaryDirectory(dir=path, prefix=".staging_") as folder:
        tmp = Path(folder)
        e.buffer.save(tmp / "replay.pt", identity=ident)
        torch.save(dict(ident=ident, engine=e.state_dict(), physical=capture_physical_checkpoint(e.env),
                        validation=valid, rng=get_rng(), visual_history=e.actor.physical_history), tmp / "learner.pt")
        if not all((tmp / name).stat().st_size for name in ("learner.pt", "replay.pt")):
            raise IOError("Empty checkpoint")
        if e.policy_updates:
            actor = path / f"actor_{e.iteration:06d}.pt"
            torch.save(dict(actor=e.actor.state_dict(), iteration=e.iteration, wm_only_iters=e.cfg.wm_only_iters,
                            policy_updates=e.policy_updates, ident=ident), tmp / actor.name)
            (tmp / actor.name).replace(actor)
        tmp.rename(slot)
    point_latest(path, slot)
    print("CHECKPOINT", slot, flush=True)
    for old in checkpoints(path)[:-2]:
        shutil.rmtree(old)


def restore(e, path, ident):
    # A crash after directory publication may leave the latest pointer stale.
    slots = checkpoints(path)
    if not slots:
        raise FileNotFoundError(f"No complete checkpoints under {path}")
    slot = slots[-1]
    state = torch.load(slot / "learner.pt", map_location="cpu", weights_only=False)
    if state["ident"] != ident:
        raise ValueError(f"Run identity mismatch: {state['ident']} vs {ident}")
    e.buffer = OnlineReplay.load(slot / "replay.pt", device=e.device, identity=ident)
    restore_physical_checkpoint(e.env, state["physical"])
    e.load_state_dict(state["engine"])
    history = state["visual_history"]
    e.actor.physical_history = None if history is None else tuple(v.to(e.device) for v in history)
    if not all(torch.equal(v.cpu(), state["engine"]["modules"]["actor"][k])
               for k, v in e.actor.state_dict().items()):
        raise RuntimeError("Actor round trip failed")
    if (e.buffer.steps_added * e.env.num_envs != e.sim_steps
            or e.policy_updates != max(0, e.iteration - e.cfg.wm_only_iters)
            or e.iteration != int(slot.name[5:])):
        raise RuntimeError("Checkpoint counters disagree")
    point_latest(path, slot)
    # Discard only metrics newer than the committed checkpoint, including partial lines.
    log = path / "metrics.jsonl"
    if log.exists():
        with log.open("rb+") as f:
            for step in range(1, e.iteration + 1):
                if json.loads(f.readline())["it"] != step:
                    raise RuntimeError("Missing committed metrics")
            f.truncate(f.tell())
    restore_rng(state["rng"])
    print("RESTORED", slot, e.sim_steps, e.wm_updates, e.policy_updates, flush=True)
    return {k: v.to(e.device) for k, v in state["validation"].items()}


def init(e):
    def checked_collect(steps):
        stats = e.collect(steps)
        if int(stats["solver_overflow"]) or int(stats["command_mismatch"]):
            raise RuntimeError(stats)

    # Reserve a validation-only physical segment, then discard its replay.
    checked_collect(16)
    valid = {k: v.clone() for k, v in e.buffer.sample(128, 8).items()}
    print("VALIDATION_ONLY", e.sim_steps, flush=True)
    e.buffer = replay(e)
    e.sim_steps = 0
    e.obs = e.env.reset()[0]["policy"]
    checked_collect(e.cfg.warmup_steps)
    fit_prefill_normalizers(e.wm, e.fail_head, e.buffer, e.task.simulator_context,
                            expected_steps=e.cfg.warmup_steps)
    return valid


def mark(e):
    modules = {key: getattr(e.actor, key) for key in ("goal", "robot", "readout")}
    modules.update(out=e.actor.net[-1], wm=e.wm)
    return {key: [p.detach().clone() for p in mod.parameters()] for key, mod in modules.items()}


def verify_update(e, before, rec):
    delta = {key: float(torch.stack([(p - q).abs().max() for p, q in zip(params, before[key], strict=True)]).max())
             for key, params in mark(e).items()}
    print("UPDATE", e.iteration, delta, flush=True)
    assert rec["pair_count"] > 0 and rec["pair_mse"] > 0 and rec["aux_weight_eff"] > 0
    if (not all(math.isfinite(x) and x > 0 for x in delta.values())
            or min(rec[k] for k in ("rl_visual_norm", "aux_visual_norm", "action_gradient_nonzero_fraction")) <= 0):
        raise RuntimeError(f"Inactive training branch: {rec}")


def run(a):
    start = time.monotonic()
    path = Path(a.out).resolve()
    if not a.resume and ((path / "metrics.jsonl").exists() or checkpoints(path)):
        raise FileExistsError(path)
    random.seed(a.seed)
    np.random.seed(a.seed)
    e = make(a.variant, path, a.smoke, seed=a.seed, n=a.batch_envs,
             warmup_iters=a.warmup_iters, aux_weight=a.aux_weight)
    collect_steps = 2 if e.env.num_envs >= 1024 else 6
    assert e.env.num_envs == e.buffer.num_envs and e.buffer.capacity == e.cfg.buffer_steps
    ident = dict(name=a.variant, smoke=a.smoke, seed=a.seed, sha=os.getenv("S0_SHA", "dev"),
                 aux_weight=a.aux_weight, max_aux_ratio=MAX_AUX_RATIO, batch_envs=e.env.num_envs,
                 pi_batch=e.cfg.pi_batch, wm_batch=e.cfg.wm_batch, buffer_steps=e.cfg.buffer_steps,
                 collect_steps=collect_steps, vision_batch=VISION_BATCH,
                 warmup_iters=e.cfg.wm_only_iters)
    print("SETTINGS", e.task.physical.config.action, e.task.reward_config, flush=True)
    print("BUILD", ident, torch.__version__, mj.__version__, torch.cuda.get_device_name(), flush=True)
    # WM_ACCEL: execution mode only (not part of the run identity, so either mode resumes either checkpoint).
    perf = dict(wm_accel=e.wm_accel, compiled_world_model=e.compiled_world_model,
                wm_update_graph=e._wm_update_graph is not None,
                small_matmul=os.environ.get("DEXGYM_WM_SMALL_MATMUL") == "1",
                tf32=torch.backends.cuda.matmul.allow_tf32, stage_timing=STAGE_TIMING)
    print("PERF", json.dumps(perf), flush=True)
    (path / "perf.jsonl").parent.mkdir(parents=True, exist_ok=True)
    with (path / "perf.jsonl").open("a") as f:
        f.write(json.dumps(dict(start_iteration=e.iteration, **perf)) + "\n")
    print("ACTOR", {k: sum(p.numel() for p in m.parameters())
                    for k, m in e.actor.named_children()}, flush=True)
    e.actor.augment = True
    valid = restore(e, path, ident) if a.resume else init(e)
    print("BEGIN", e.iteration, e.sim_steps, e.policy_updates, flush=True)
    verify = True
    with SummaryWriter(str(path / "tb"), flush_secs=10, purge_step=e.iteration + 1 if a.resume else None) as tb:
        for step in range(e.iteration + 1, a.until + 1):
            e.iteration = step
            active = step > e.cfg.wm_only_iters
            before = mark(e) if active and verify else None
            t0 = stage_clock()
            s = e.collect(collect_steps)
            t1 = stage_clock()
            train = [e.fit_world_model()["wm_loss"].detach() for _ in range(e.cfg.wm_batches)]
            t2 = stage_clock()
            pi = e.policy_update() if active else {}
            t3 = stage_clock()
            elapsed = time.monotonic() - start
            rec = dict(it=step, sim=e.sim_steps, wm=e.wm_updates, pi=e.policy_updates,
                       critic=e.critic_updates, secs=round(elapsed, 2), train_wm=float(torch.stack(train).mean()),
                       gpu_peak_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2),
                       gpu_free_gib=round(torch.cuda.mem_get_info()[0] / 2**30, 2))
            rec.update({k: float(s[k]) for k in ("reward", "solver_overflow", "command_mismatch",
                                                 "valid_fraction", "contact_both", "task_failure")})
            rec.update({k: float(v) for k, v in pi.items()})
            if STAGE_TIMING:  # WM_ACCEL timing (default off)
                rec.update(collect_s=round(t1 - t0, 4), wm_s=round(t2 - t1, 4), pi_s=round(t3 - t2, 4))
            finish = step == a.until or elapsed >= a.seconds
            ck = finish or step % a.every == 0 or step == e.cfg.wm_only_iters + 1
            report = step in (1, 2, 3, 5, 10) or step % 25 == 0 or ck
            if report:
                with torch.no_grad():
                    rec["val_wm"] = float(e.world_model_losses(valid)[0][0])
            if (not all(math.isfinite(x) for x in rec.values()) or rec["solver_overflow"]
                    or rec["command_mismatch"] or rec.get("aux_grad_ratio_eff", 0) > MAX_AUX_RATIO + 1e-6):
                raise ValueError(rec)
            if before is not None:
                verify_update(e, before, rec)
                verify = False
            line = json.dumps(rec, allow_nan=False)
            with (path / "metrics.jsonl").open("a") as f:
                f.write(line + "\n")
            if report:
                print("METRIC", line, flush=True)
                for k, v in rec.items():
                    tb.add_scalar(k, v, step)
                tb.flush()
            if ck:
                save(e, valid, path, ident)
            if finish:
                break
    if a.smoke and (verify or not e.policy_updates):
        raise RuntimeError("Smoke run must exercise at least one policy update")
    print("DONE", a.variant, e.iteration, e.policy_updates, e.sim_steps, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=["R1", "R2"])
    parser.add_argument("out")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--seed", type=int, default=179)
    parser.add_argument("--batch-envs", type=int)
    parser.add_argument("--warmup-iters", type=int)
    parser.add_argument("--aux-weight", type=float, default=.1)
    parser.add_argument("--until", type=int, default=5000)
    parser.add_argument("--every", type=int, default=250)
    parser.add_argument("--seconds", type=int, default=6600)
    args = parser.parse_args()
    if min(args.until, args.every, args.seconds) < 1 or args.until > 999999:
        parser.error("Require positive until/every/seconds and at most 999999 iterations")
    run(args)
