"""Record the first control steps of a training start, to compare two versions of the code: same seed, same draws, so everything that differs
beyond a repeat of the same version comes from the code.  usage: DUMP=out.pt ENTRY=scripts/bimanual_hoi_s0/speedup/dump_collect.py train.sh NAME END ...
then: dump_collect.py compare A.pt B.pt [C.pt ...]   (B, C, ... against A)"""

import os
import sys

import torch


def dump(args, engine, *_, **__):
    physical, rows = engine.task.physical, []
    engine.iteration += 1
    for _ in range(int(os.environ.get("STEPS", 12))):
        engine.collect(1)
        batch, domain = physical.batch, physical.domain
        row = {"obs": engine.obs, "qpos": batch.qpos, "qvel": batch.qvel, "sensing": physical.perception_state, "ctrl": batch.ctrl, "context": physical.sim_context,
               "cursor": physical.progress.cursor}
        rows.append({k: v.detach().float().cpu().clone() for k, v in row.items() if v is not None})
    torch.manual_seed(0)
    starts = engine.buffer.sample_starts(engine.cfg.pi_batch)
    graph, engine.actor_gradient_graph = engine.actor_gradient_graph, None
    stats, grads, data = engine._policy_gradient(starts=starts)
    torch.save({"rows": rows, "loss": stats["actor_loss"].cpu(), "gradient": torch.cat([g.flatten() for g in grads]).cpu(), "targets": data[1].cpu()}, os.environ["DUMP"])
    print("DUMP DONE", flush=True)
    os._exit(0)


def compare(paths):
    first, *others = (torch.load(p, weights_only=True) for p in paths)
    for path, other in zip(paths[1:], others):
        for k, (a, b) in enumerate(zip(first["rows"], other["rows"], strict=True)):
            print(os.path.basename(path), "step", k, {n: "%.1e / %.1e, %d of %d rows" % (float((a[n] - b[n]).abs().nan_to_num().max()), float((a[n] - b[n]).abs().nan_to_num().mean()),
                  int((a[n] != b[n]).reshape(len(a[n]), -1).any(-1).sum()), len(a[n])) for n in a})
        relative = lambda n: float((first[n] - other[n]).norm() / first[n].norm())
        print(os.path.basename(path), "policy update", {n: "%.1e" % relative(n) for n in ("loss", "gradient", "targets")})


if __name__ == "__main__":
    if sys.argv[1:2] == ["compare"]:
        compare(sys.argv[2:])
    else:
        from dexgym.tasks.direct.bimanual_hoi_s0.supermimic import v1g_train

        v1g_train.run_iterations = dump
        v1g_train.main()
