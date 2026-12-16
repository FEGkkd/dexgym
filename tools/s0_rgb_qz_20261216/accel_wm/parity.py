"""Numerical parity of the WM speedups on one real replay (TF32 off, same batches, same start state).
usage (in an accelerated experiment dir, env_rel.sh sourced, DEXGYM_WM_ACCEL=0): $PY parity.py <out.json> [n_envs]
A  eager loss, small-matrix rewrite off (the previous runs)   B  eager, rewrite on
C  compiled loss, rewrite on                                  -> loss and per-parameter gradients
D  10 eager updates (rewrite off)  E  10 compiled updates (rewrite on, no graph)  F  10 graph updates (rewrite on)
"""
import copy, json, os, sys
from pathlib import Path
import torch
sys.argv, OUT, N = sys.argv[:1], Path(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 64
assert os.environ.get("DEXGYM_WM_ACCEL") == "0"
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic import small_matmul as SM
from rel_build import make
import rel_train

out_dir = Path(os.environ.get("TMPDIR", "/tmp")) / "accel_parity_run"
e = make("R1", out_dir, False, seed=179, n=N, warmup_iters=1)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
rel_train.init(e)
assert not e.compiled_world_model and e._wm_update_graph is None
torch.manual_seed(0)
batches = [{k: v.clone() for k, v in e.buffer.sample(e.cfg.wm_batch, e.cfg.wm_window).items()} for _ in range(10)]
params = list(e.wm.parameters())
p0 = [p.detach().clone() for p in params]
opt = e.optimizers["wm"]
s0 = copy.deepcopy(opt.state_dict())


def reset():
    with torch.no_grad():
        for p, q in zip(params, p0):
            p.copy_(q)
    opt.load_state_dict(copy.deepcopy(s0))


def grad_pass():
    losses, stats, grads = e._world_model_gradient(batches[0])
    return float(losses[0]), [g.detach().double() for g in grads[0]]


def updates(graph):
    reset()
    if graph:
        for group in opt.param_groups:
            group["capturable"] = True
        e._wm_update_graph.reset()
    else:
        for group in opt.param_groups:
            group["capturable"] = False
    loss = []
    for b in batches:
        loss.append(float(e._fit_world_model_batch(b)["wm_loss"]))
    return loss, [(p.detach() - q).double() for p, q in zip(params, p0)]


def rel(a, b):
    num = torch.sqrt(sum(((x - y) ** 2).sum() for x, y in zip(a, b)))
    den = torch.sqrt(sum((y ** 2).sum() for y in b))
    worst = max(float((x - y).norm() / y.norm().clamp_min(1e-30)) for x, y in zip(a, b))
    return dict(total_rel_l2=float(num / den), worst_param_rel_l2=worst)


rep = dict(n_envs=N, wm_batch=e.cfg.wm_batch, window=e.cfg.wm_window, tf32=False)
SM.configure_small_matmul(False); la, ga = grad_pass()
SM.configure_small_matmul(True); lb, gb = grad_pass()
e.use_compiled_world_model(); lc, gc = grad_pass()
rep["loss"] = dict(A_eager=la, B_eager_small=lb, C_compiled_small=lc,
                   rel_B_vs_A=abs(lb - la) / abs(la), rel_C_vs_A=abs(lc - la) / abs(la), rel_C_vs_B=abs(lc - lb) / abs(lb))
rep["grad"] = dict(B_vs_A=rel(gb, ga), C_vs_A=rel(gc, ga), C_vs_B=rel(gc, gb))
# 10 updates
e.compiled_world_model = False
e.world_model_losses = type(e).world_model_losses.__get__(e)          # back to eager for D
SM.configure_small_matmul(False)
lD, dD = updates(False)
SM.configure_small_matmul(True)
e.use_compiled_world_model()
lE, dE = updates(False)
e.use_world_model_update_graph()
lF, dF = updates(True)
rep["ten_updates"] = dict(loss_D_eager=lD, loss_E_compiled=lE, loss_F_graph=lF,
                          max_loss_rel_E_vs_D=max(abs(x - y) / abs(y) for x, y in zip(lE, lD)),
                          max_loss_rel_F_vs_D=max(abs(x - y) / abs(y) for x, y in zip(lF, lD)),
                          max_loss_rel_F_vs_E=max(abs(x - y) / abs(y) for x, y in zip(lF, lE)),
                          param_change_E_vs_D=rel(dE, dD), param_change_F_vs_D=rel(dF, dD), param_change_F_vs_E=rel(dF, dE))
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(rep, indent=1))
print(json.dumps(rep, indent=1), flush=True)
os._exit(0)
