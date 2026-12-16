"""Turn on the Cube1 world-model speedups in a relation experiment directory (rel_build.py / rel_train.py).

Default ON; DEXGYM_WM_ACCEL=0 at launch turns both off (for A/B).
  1. torch.compile of the WM rollout loss      e.use_compiled_world_model()
  2. CUDA graph of the WM update               e.use_world_model_update_graph()  (loss, backward, clip, fused Adam)
The Cube1 small-matrix rewrite is forced OFF: compiled together with torch.compile in this environment
(torch 2.9) its backward is wrong (parity.py, finite differences).
TF32 and the physics CUDA graph were already on. Optional per-stage timing: DEXGYM_STAGE_TIMING=1
(synchronises after collect / WM / policy and adds collect_s, wm_s, pi_s to metrics; default off).

usage: python apply_accel.py <experiment_dir> [...]   (idempotent; refuses files it does not recognise)
"""
import sys
from pathlib import Path

MARK = "# WM_ACCEL"
BUILD_OLD = """    for opt in e.optimizers_for('actor'):
        for group_ in opt.param_groups:
            group_['lr'] = cfg.actor_lr
    return e
"""
BUILD_NEW = """    for opt in e.optimizers_for('actor'):
        for group_ in opt.param_groups:
            group_['lr'] = cfg.actor_lr
    # WM_ACCEL: Cube1 world-model speedups, default on; DEXGYM_WM_ACCEL=0 keeps the plain eager WM update.
    # Must follow make_optimizers() above, which replaces the WM optimizer the update graph steps.
    e.wm_accel = os.environ.get("DEXGYM_WM_ACCEL", "1") != "0"
    # The small-matrix rewrite stays off: under torch.compile (torch 2.9, this env) its backward gives
    # wrong WM gradients (~30% rel. error vs eager and finite differences). See wm_accel/README.md.
    configure_small_matmul(False)
    if e.wm_accel:
        e.use_compiled_world_model()
        e.use_world_model_update_graph()
    return e
"""
TRAIN_BUILD_OLD = """    print("BUILD", ident, torch.__version__, mj.__version__, torch.cuda.get_device_name(), flush=True)
"""
TRAIN_BUILD_NEW = """    print("BUILD", ident, torch.__version__, mj.__version__, torch.cuda.get_device_name(), flush=True)
    # WM_ACCEL: execution mode only (not part of the run identity, so either mode resumes either checkpoint).
    perf = dict(wm_accel=e.wm_accel, compiled_world_model=e.compiled_world_model,
                wm_update_graph=e._wm_update_graph is not None,
                small_matmul=os.environ.get("DEXGYM_WM_SMALL_MATMUL") == "1",
                tf32=torch.backends.cuda.matmul.allow_tf32, stage_timing=STAGE_TIMING)
    print("PERF", json.dumps(perf), flush=True)
    (path / "perf.jsonl").parent.mkdir(parents=True, exist_ok=True)
    with (path / "perf.jsonl").open("a") as f:
        f.write(json.dumps(dict(start_iteration=e.iteration, **perf)) + "\\n")
"""
TRAIN_LOOP_OLD = """            s = e.collect(collect_steps)
            train = [e.fit_world_model()["wm_loss"].detach() for _ in range(e.cfg.wm_batches)]
            pi = e.policy_update() if active else {}
"""
TRAIN_LOOP_NEW = """            t0 = stage_clock()
            s = e.collect(collect_steps)
            t1 = stage_clock()
            train = [e.fit_world_model()["wm_loss"].detach() for _ in range(e.cfg.wm_batches)]
            t2 = stage_clock()
            pi = e.policy_update() if active else {}
            t3 = stage_clock()
"""
TRAIN_REC_OLD = """            rec.update({k: float(v) for k, v in pi.items()})
"""
TRAIN_REC_NEW = """            rec.update({k: float(v) for k, v in pi.items()})
            if STAGE_TIMING:  # WM_ACCEL timing (default off)
                rec.update(collect_s=round(t1 - t0, 4), wm_s=round(t2 - t1, 4), pi_s=round(t3 - t2, 4))
"""
TRAIN_HEAD_OLD = "from relation import VISION_BATCH\n"
TRAIN_HEAD_NEW = """from relation import VISION_BATCH

# WM_ACCEL: optional per-stage wall clock, synchronised so GPU work is attributed to its stage.
STAGE_TIMING = os.environ.get("DEXGYM_STAGE_TIMING") == "1"


def stage_clock():
    if STAGE_TIMING:
        torch.cuda.synchronize()
    return time.monotonic()
"""
BUILD_IMPORT_OLD = "from relation import RelationPolicy\n"
BUILD_IMPORT_NEW = ("from relation import RelationPolicy\n"
                    "from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.small_matmul import configure_small_matmul  # WM_ACCEL\n")


def edit(path, pairs):
    text = path.read_text()
    if MARK in text:
        print("already", path); return
    for old, new in pairs:
        assert text.count(old) == 1, (path, old[:60], text.count(old))
        text = text.replace(old, new)
    compile(text, str(path), "exec")
    path.write_text(text)
    print("patched", path)


for root in map(Path, sys.argv[1:]):
    build = (root / "entry/rel_build.py")
    if "import os\n" not in build.read_text():
        BUILD_IMPORT = (BUILD_IMPORT_OLD, "import os\n" + BUILD_IMPORT_NEW)
    else:
        BUILD_IMPORT = (BUILD_IMPORT_OLD, BUILD_IMPORT_NEW)
    edit(build, [BUILD_IMPORT, (BUILD_OLD, BUILD_NEW)])
    edit(root / "entry/rel_train.py", [(TRAIN_HEAD_OLD, TRAIN_HEAD_NEW), (TRAIN_BUILD_OLD, TRAIN_BUILD_NEW),
                                      (TRAIN_LOOP_OLD, TRAIN_LOOP_NEW), (TRAIN_REC_OLD, TRAIN_REC_NEW)])
    env = root / "env_rel.sh"
    text = env.read_text()
    if MARK not in text:
        text += ("# WM_ACCEL: Cube1 world-model speedups (compiled loss, CUDA-graph update; small-matrix rewrite stays off)\n"
                 "# are on by default in rel_build.make(); launch with DEXGYM_WM_ACCEL=0 to turn them off.\n"
                 "export DEXGYM_WM_ACCEL=${DEXGYM_WM_ACCEL:-1}\n")
        env.write_text(text); print("patched", env)
