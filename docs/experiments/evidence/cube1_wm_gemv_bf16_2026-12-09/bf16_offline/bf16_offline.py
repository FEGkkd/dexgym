"""Verify the MLP-only BF16 path on the actual fixed r10 cube Replay."""

import json
import math
import os
from pathlib import Path

import torch

from dexgym.tasks.direct.bimanual_hoi_s0.supermimic import v1g_train
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.basic_dynamics.world_model import rollout_loss
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.codec import STATE_SLICES, rotation_delta
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.online_dynamics import _with_context

OUT = Path(os.environ["DEXGYM_WM_BF16_OUTPUT"])


def rmse(error):
    return float(error.square().mean().sqrt())


def physical_errors(prediction, observed):
    def difference(key):
        field = STATE_SLICES[key]
        return prediction[..., field] - observed[..., field]

    def angle(key, shape):
        field = STATE_SLICES[key]
        start = observed[..., field].reshape(shape + (3, 3))
        following = prediction[..., field].reshape(shape + (3, 3))
        return rmse(torch.linalg.vector_norm(rotation_delta(start, following), dim=-1)) * 180 / math.pi

    return dict(
        object_position_mm=1000 * rmse(torch.linalg.vector_norm(difference("object_position"), dim=-1)),
        object_rotation_deg=angle("object_rotation", (-1,)),
        finger_rad=rmse(difference("finger_q")),
        wrist_position_mm=1000 * rmse(torch.linalg.vector_norm(difference("wrist_position").unflatten(-1, (2, 3)), dim=-1)),
        wrist_rotation_deg=angle("wrist_rotation", (-1, 2)),
    )


def one_step(window):
    active = {"x", "x1", "u", "aux", "mask", "full_step"}
    return {name: value[:, :1] if name in active or (name == "sim" and value.ndim == 3) else value
            for name, value in window.items()}


def cosine(a, b):
    dot = (a * b).sum()
    left, right = a.norm(), b.norm()
    if not (float(left) and float(right)):
        return 1. if not (float(left) or float(right)) else 0.
    return float((dot / (left*right)).clamp(-1., 1.))


def evaluate(args, engine, *unused, **unused_options):
    assert engine.iteration == 22000 and engine.cfg.wm_batch == 2048 and engine.cfg.wm_window == 8
    assert not torch.backends.cuda.matmul.allow_tf32
    torch.backends.cudnn.allow_tf32 = False
    raw = engine._world_model_graph_inputs(engine.buffer.sample(2048, 8))
    context = _with_context(raw, engine.task.simulator_context)
    metrics, gradients = {}, {}
    params = dict(engine.wm.named_parameters())
    for label, bf16 in (("fp32", False), ("bf16", True)):
        engine.wm.mlp_bf16 = bf16
        with torch.no_grad():
            one, _ = rollout_loss(engine.wm, one_step(context), keypoint_weight=.05,
                                  batched_keypoints=engine.wm.batched_keypoints)
            _, _, forecast, mask = rollout_loss(engine.wm, context, keypoint_weight=.05,
                                               batched_keypoints=engine.wm.batched_keypoints,
                                               return_rollout=True)
            valid = mask[:, -1]
            errors = physical_errors(forecast[:, -1][valid], context["x1"][:, -1][valid])
        loss, _ = engine._single_world_model_loss(raw)
        grads = torch.autograd.grad(loss, tuple(params.values()))
        gradients[label] = {name: item.detach().cpu().double() for name,item in zip(params,grads,strict=True)}
        metrics[label] = dict(h1_loss=float(one), h8_loss=float(loss.detach()), h8_rmse=errors,
                              valid_h8=int(valid.sum()))
        print(label, metrics[label], flush=True)

    old, new = metrics["fp32"], metrics["bf16"]
    relative = {key: (new["h8_rmse"][key] - value) / value if value else
                (0. if new["h8_rmse"][key] == 0. else math.inf)
                for key, value in old["h8_rmse"].items()}
    a, b = gradients["fp32"], gradients["bf16"]
    sim = {name: cosine(a[name], b[name]) for name in a}
    all_cosine = cosine(torch.cat([v.flatten() for v in a.values()]),
                        torch.cat([b[name].flatten() for name in a]))
    one_step_change = abs(new["h1_loss"] - old["h1_loss"]) / abs(old["h1_loss"])
    gates = dict(one_step_loss=one_step_change <= .02, h8_physical_errors=all(value <= .05 for value in relative.values()),
                 gradient_cosine=min(all_cosine, *sim.values()) >= .99)
    result = dict(arms=metrics, h1_loss_relative_change=one_step_change, h8_rmse_relative_changes=relative,
                  gradient_cosine=all_cosine, parameter_gradient_cosine=sim,
                  gates=gates, accepted=all(gates.values()))
    (OUT / "bf16_offline_gate.json").write_text(json.dumps(result, indent=2) + "\n")
    print(gates, flush=True)
    if not result["accepted"]:
        raise SystemExit(2)


if __name__ == "__main__":
    v1g_train.run_iterations = evaluate
    v1g_train.main()
