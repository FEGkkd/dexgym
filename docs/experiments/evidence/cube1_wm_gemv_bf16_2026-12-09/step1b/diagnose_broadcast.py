"""Isolate rewrite-induced numerical changes on the same real FP32 replay batch."""

import json
import os
from pathlib import Path

import torch

from dexgym.tasks.direct.bimanual_hoi_s0.supermimic import geometry, v1g_train
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.basic_dynamics import state_features
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.basic_dynamics.world_model import rollout_loss
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.codec import STATE_SLICES
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.online_dynamics import _with_context
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.small_matmul import configure_small_matmul, small_matmul
import runpy
compare = runpy.run_path(str(Path(__file__).with_name("verify_rewrite.py")))["compare"]


def fma_three(left, right, order):
    first, mid, last = order
    product = left[..., :, first:first+1] * right[..., first:first+1, :]
    product = torch.addcmul(product, left[..., :, mid:mid+1], right[..., mid:mid+1, :])
    return torch.addcmul(product, left[..., :, last:last+1], right[..., last:last+1, :])


def diagnosed(args, engine, *unused, **options):
    assert engine.iteration == 22000 and torch.get_float32_matmul_precision() == "highest"
    torch.backends.cudnn.allow_tf32 = False
    batch = engine._world_model_graph_inputs(engine.buffer.sample(2048, 8))
    batch = _with_context(batch, engine.task.simulator_context)
    parameters = dict(engine.wm.named_parameters())
    configure_small_matmul(True)
    def broadcast(left, right):
        return (left.unsqueeze(-1) * right.unsqueeze(-3)).sum(-2)

    def double_sum(left, right):
        product = left.double().unsqueeze(-1) * right.double().unsqueeze(-3)
        return product.sum(-2).to(left.dtype)

    scenarios = {
        "legacy": (torch.matmul, torch.matmul),
        "legacy_repeat": (torch.matmul, torch.matmul),
        "broadcast_fk": (broadcast, torch.matmul),
        "broadcast_both": (broadcast, broadcast),
        "double_precision_diagnostic": (double_sum, double_sum),
    }
    reference = None
    summaries = {}
    for name, methods in scenarios.items():
        geometry.small_matmul, state_features.small_matmul = methods
        loss, stats, predicted, mask = rollout_loss(
            engine.wm, batch, keypoint_weight=.05, return_rollout=True,
            batched_keypoints=engine.wm.batched_keypoints,
        )
        grads = torch.autograd.grad(loss, tuple(parameters.values()))
        values = dict(loss=dict(loss=loss.detach().cpu()),
                      grad={k: g.cpu() for k,g in zip(parameters,grads,strict=True)},
                      forward={f"h{t+1}": predicted[:,t][mask[:,t]].detach().cpu()
                               for t in range(8)})
        if reference is None:
            reference = values
            continue
        rows = {key: compare(reference[key], values[key]) for key in values}
        truth = reference["forward"]["h8"]
        candidate = values["forward"]["h8"]
        rows["h8_fields"] = {key: compare({"field": truth[:, sli]}, {"field": candidate[:, sli]})["max"]
                             for key,sli in STATE_SLICES.items()}
        summaries[name] = rows
        print(name, {key: rows[key]["max"] for key in values}, flush=True)
    target = Path(os.environ["DEXGYM_GEMV_OUTPUT"]) / "rounding_diagnostics.json"
    target.write_text(json.dumps(summaries, indent=2) + "\n")


if __name__ == "__main__":
    v1g_train.run_iterations = diagnosed
    v1g_train.main()
