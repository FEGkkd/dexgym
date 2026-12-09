"""Benchmark-only high-precision anchor for the original Cube1 D0 arithmetic."""

from copy import deepcopy
import hashlib
import json
import math
import os
from pathlib import Path
from types import MethodType

import torch

from dexgym.tasks.direct.bimanual_hoi_s0.supermimic import v1g_train
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.online_dynamics import _with_context
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.basic_dynamics.world_model import rollout_loss
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.small_matmul import configure_small_matmul

OUT = Path(os.environ["DEXGYM_WM_FP64_OUTPUT"])
PRIOR = Path(os.environ["DEXGYM_WM_PRIOR_FP32_RESULTS"])


def reference_forward(wm, x, issued, aux, sim):
    # Same D0 stages as BasicWorldModel.forward without its explicit FP32 casts.
    assert all(a.dtype == torch.float64 for a in (x, issued, aux, sim))
    features = wm.features(x, issued, aux, sim)
    assert features.dtype == torch.float64
    normalized = (features - wm.input_mean) / wm.input_std
    prediction = wm.net(normalized)
    delta = prediction * wm.delta_std + wm.delta_mean
    following = wm.decode_delta(x, delta, issued, aux)
    assert prediction.dtype == delta.dtype == following.dtype == torch.float64
    return following


def relative_error(reference, actual):
    assert reference.keys() == actual.keys()
    numerator = {}
    reference_energy = {}
    errors = {}
    for name, truth in reference.items():
        truth = truth.double()
        other = actual[name].double()
        assert truth.shape == other.shape
        numerator[name] = (other - truth).square().sum().item()
        reference_energy[name] = truth.square().sum().item()
        denominator = reference_energy[name]
        errors[name] = math.sqrt(numerator[name] / denominator) if denominator else (
            0. if numerator[name] == 0. else math.inf
        )
    result = dict(relative_l2=math.sqrt(math.fsum(numerator.values()) / math.fsum(reference_energy.values())),
                  max_individual=max(errors.values()), per_tensor=errors)
    assert all(math.isfinite(v) for v in errors.values())
    return result


def gradient(loss, model):
    arguments = tuple(model.named_parameters())
    updates = torch.autograd.grad(loss, [p for _, p in arguments])
    return {name: g.detach().cpu() for (name, _), g in zip(arguments, updates, strict=True)}


def fingerprint(values):
    digest = hashlib.sha256()
    for name, value in sorted(values.items()):
        array = value.detach().cpu().contiguous().numpy()
        digest.update(name.encode())
        digest.update(str(array.dtype).encode())
        digest.update(str(array.shape).encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def compare(args, engine, *unused, **options):
    assert engine.iteration == 22000 and engine.compiled_world_model
    assert engine.cfg.wm_batch == 2048 and engine.cfg.wm_window == 8
    assert not engine.wm.mlp_bf16 and torch.get_float32_matmul_precision() == "highest"
    assert not torch.backends.cuda.matmul.allow_tf32
    torch.backends.cudnn.allow_tf32 = False

    work = engine._world_model_graph_inputs(engine.buffer.sample(2048, 8))
    batch = _with_context(work, engine.task.simulator_context)
    digest = fingerprint(work)
    weight_digest = fingerprint(engine.wm.state_dict())
    print("real replay batch", digest, "weight digest", weight_digest, flush=True)

    configure_small_matmul(False)
    precise = deepcopy(engine.wm).double()
    precise.forward = MethodType(reference_forward, precise)
    assert all(p.dtype == torch.float64 for p in precise.parameters())
    wide = {k: v.double() if v.is_floating_point() else v for k, v in batch.items()}
    loss, _, prediction, mask = rollout_loss(
        precise, wide, keypoint_weight=.05, return_rollout=True,
        batched_keypoints=precise.batched_keypoints,
    )
    assert loss.dtype == prediction.dtype == torch.float64
    reference_prediction = {"h8": prediction[:, -1][mask[:, -1]].detach().cpu()}
    reference_gradient = gradient(loss, precise)
    reference_loss = float(loss.detach())
    del precise, wide, loss, prediction
    torch.cuda.empty_cache()
    print("FP64 forward, loss and gradients complete", flush=True)

    metrics, raw = {}, {}
    for mode, enabled in (("legacy_fp32", False), ("rewrite_fp32", True)):
        configure_small_matmul(enabled)
        loss, _ = engine._single_world_model_loss(work)
        loss_value = float(loss.detach())
        raw[mode] = gradient(loss, engine.wm)
        with torch.no_grad():
            _, _, prediction, physical_mask = rollout_loss(
                engine.wm, batch, keypoint_weight=.05, return_rollout=True,
                batched_keypoints=engine.wm.batched_keypoints,
            )
        assert torch.equal(mask, physical_mask)
        forward = {"h8": prediction[:, -1][mask[:, -1]].cpu()}
        metrics[mode] = dict(gradient=relative_error(reference_gradient, raw[mode]),
                             h8=relative_error(reference_prediction, forward),
                             loss=loss_value, loss_relative_error=abs(loss_value-reference_loss)/abs(reference_loss))
        print(mode, metrics[mode]["gradient"]["relative_l2"],
              metrics[mode]["gradient"]["max_individual"], flush=True)
    assert fingerprint(engine.wm.state_dict()) == weight_digest

    base = metrics["legacy_fp32"]["gradient"]
    rewrite = metrics["rewrite_fp32"]["gradient"]
    protocol = json.loads((OUT / "protocol.json").read_text())
    ratio = rewrite["relative_l2"] / base["relative_l2"]
    gradient_gate = {
        "noise_ratio": ratio <= protocol["max_overall_noise_ratio"],
        "individual_relative_l2": rewrite["max_individual"] <= protocol["max_individual_gradient_relative_l2_alternative"],
    }
    prior = json.loads(PRIOR.read_text())
    old_constraints = {key: prior[key]["max"] <= limit for key, limit in protocol["unchanged_maxima"].items()}
    old_constraints["no_added_graph_breaks"] = prior["graph_breaks"]["candidate"] <= prior["graph_breaks"]["baseline"]
    assert prior["replay_valid_positions"] == int(batch["mask"].sum())
    result = dict(
        protocol=protocol, batch_sha256=digest, weight_state_sha256=weight_digest,
        fp64_loss=reference_loss, valid_replay_positions=int(mask.sum()),
        modes=metrics, overall_noise_ratio=ratio,
        parameter_norm_against_fp64={name: float(g.norm()) for name, g in reference_gradient.items()},
        original_vs_rewrite_fp32=relative_error(raw["legacy_fp32"], raw["rewrite_fp32"]),
        gradient_gate=gradient_gate, other_gates=old_constraints,
        accepted=any(gradient_gate.values()) and all(old_constraints.values()),
    )
    (OUT / "noise_floor_acceptance.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    if not result["accepted"]:
        raise SystemExit(2)


if __name__ == "__main__":
    v1g_train.run_iterations = compare
    v1g_train.main()
