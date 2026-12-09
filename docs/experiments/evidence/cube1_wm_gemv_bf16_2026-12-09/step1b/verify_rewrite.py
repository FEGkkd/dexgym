"""Compare the opt-in Cube1 rewrite to legacy math on the real fixed r10 batch."""

from copy import deepcopy
import json
import math
import os
from pathlib import Path

import torch
from torch._dynamo.utils import counters

from dexgym.tasks.direct.bimanual_hoi_s0.supermimic import v1g_train
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.basic_dynamics.world_model import rollout_loss
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.codec import STATE_SLICES, matrix_to_quat
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.online_dynamics import _with_context
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.online_training import cpu_tree
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.small_matmul import configure_small_matmul

OUT = Path(os.environ["DEXGYM_GEMV_OUTPUT"])


def compare(reference, candidate):
    assert reference.keys() == candidate.keys()
    errors, total_delta, total_reference = {}, [], []
    for name, a in reference.items():
        b = candidate[name].double()
        a = a.double()
        delta = (b - a).square().sum().item()
        scale = a.square().sum().item()
        errors[name] = math.sqrt(delta / scale) if scale else (math.inf if delta else 0.)
        total_delta.append(delta)
        total_reference.append(scale)
    return dict(max=max(errors.values()), overall=math.sqrt(math.fsum(total_delta) / math.fsum(total_reference)),
                per_tensor=errors)


def geometry_values(geometry, x):
    q = x[..., STATE_SLICES["finger_q"]]
    p = x[..., STATE_SLICES["wrist_position"]].unflatten(-1, (2, 3))
    r = x[..., STATE_SLICES["wrist_rotation"]].unflatten(-1, (2, 3, 3))
    wrist = torch.cat((p, matrix_to_quat(r)), -1)
    points = geometry.landmarks(q, wrist)
    pos, rot = geometry.body_frames(q, wrist)
    return dict(landmarks=points.cpu(), body_positions=pos.cpu(), body_rotations=rot.cpu())


def verify(args, engine, *unused, **unused_options):
    assert engine.iteration == 22000
    assert engine.cfg.wm_batch == 2048 and engine.cfg.wm_window == 8
    assert torch.get_float32_matmul_precision() == "highest"
    assert not torch.backends.cuda.matmul.allow_tf32
    assert engine._wm_update_graph is not None
    torch.backends.cudnn.allow_tf32 = False
    batch = engine.buffer.sample(engine.cfg.wm_batch, engine.cfg.wm_window)
    batch = engine._world_model_graph_inputs(batch)
    prepared = _with_context(batch, engine.task.simulator_context)
    wm = engine.wm
    geometry = wm.features.geometry
    parameters = dict(wm.named_parameters())
    (optimizer,) = engine.optimizers_for("wm")
    weights = deepcopy(cpu_tree(wm.state_dict()))
    adam_state = deepcopy(cpu_tree(optimizer.state_dict()))
    snapshots = []
    for active in (False, True):
        from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.wm_update_graph import WorldModelUpdateGraph

        configure_small_matmul(active)
        wm.load_state_dict(weights)
        optimizer.load_state_dict(deepcopy(adam_state))
        torch.cuda.empty_cache()
        before_breaks = sum(counters["graph_break"].values())
        with torch.no_grad():
            x = batch["x"][:, 0]
            first = prepared["sim"][:, 0] if prepared["sim"].ndim == 3 else prepared["sim"]
            output = wm(x, batch["u"][:, 0], batch["aux"][:, 0], first)
            _, _, predictions, mask = rollout_loss(wm, prepared, return_rollout=True)
            geometry_outputs = geometry_values(geometry, x)
            predictions = dict(single=output.cpu(), open_loop=predictions[mask].cpu())
        loss, stats = engine._single_world_model_loss(batch)
        gradient = torch.autograd.grad(loss, tuple(parameters.values()))
        gradients = {name: g.detach().cpu() for name, g in zip(parameters, gradient, strict=True)}
        loss_values = {name: value.detach().cpu() for name, value in stats.items() if name.endswith("loss")}
        loss_values["wm_loss"] = loss.detach().cpu()
        del loss, stats, gradient
        graph = WorldModelUpdateGraph(engine._single_world_model_loss, optimizer, parameters.values())
        for _ in range(10):
            graph(batch)
        torch.cuda.synchronize()
        updated = {name: p.detach().cpu() for name, p in parameters.items()}
        del graph
        snapshots.append(dict(geometry=geometry_outputs, forward=predictions, losses=loss_values,
                              gradients=gradients, parameters_after_10=updated,
                              graph_breaks=sum(counters["graph_break"].values()) - before_breaks))
        print("completed FP32 real-replay witness, small_matmul", active, flush=True)

    baseline, candidate = snapshots
    evidence = {key: compare(baseline[key], candidate[key]) for key in
                ("geometry", "forward", "losses", "gradients", "parameters_after_10")}
    evidence["graph_breaks"] = {name: row["graph_breaks"] for name, row in
                                zip(("baseline", "candidate"), snapshots, strict=True)}
    evidence["thresholds"] = {"geometry": 1e-6, "losses": 1e-6,
                              "gradients": 1e-5, "parameters_after_10": 1e-5}
    # Use the strictest tensor error so a small parameter group cannot be hidden.
    evidence["accepted"] = all(evidence[key]["max"] <= threshold
                               for key, threshold in evidence["thresholds"].items())
    evidence["accepted"] &= candidate["graph_breaks"] <= baseline["graph_breaks"]
    evidence["replay_valid_positions"] = int(batch["mask"].sum())
    evidence["updates_per_mode"] = 10
    (OUT / "numerical_parity.json").write_text(json.dumps(evidence, indent=2) + "\n")
    print("strict FP32 comparison", {key: evidence[key]["max"] for key in evidence["thresholds"]}, flush=True)
    if not evidence["accepted"]:
        raise SystemExit(2)


if __name__ == "__main__":
    v1g_train.run_iterations = verify
    v1g_train.main()
