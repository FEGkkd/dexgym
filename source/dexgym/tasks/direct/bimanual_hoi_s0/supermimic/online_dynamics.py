"""D0 integration for scratch online learning on real issued commands."""

import torch
from torch.nn import functional as F

from .basic_dynamics.delta_codec import GROUP_NAMES, GROUP_WIDTHS
from .basic_dynamics.state_features import FEATURE_DIM, FEATURE_SLICES, StateFeatures, object_rotation
from .basic_dynamics.world_model import BasicWorldModel, _keypoints, fit_normalizers, rollout_loss
from .codec import HYBRID_DELTA_DIM
from .geometry import HandObjectGeometry
from ..domain import HAND_CONTEXT_DIM


class AssistedStateFeatures(StateFeatures):
    """D0 state and control features plus the executed external training wrench."""

    feature_dim = 376
    context_dim = 16

    def forward(self, x, issued, previous_wrist, sim):
        ordinary = super().forward(x, issued, previous_wrist, sim[..., :10])
        extra = sim[..., 10:]
        if extra.shape[-1] == 0:
            extra = ordinary.new_zeros((*ordinary.shape[:-1], 6))
        extra = extra.expand(*ordinary.shape[:-1], 6).unflatten(-1, (2, 3))
        local = torch.einsum("...ij,...wi->...wj", object_rotation(x), extra)
        return torch.cat((ordinary, local.flatten(-2)), dim=-1)


class TeacherContextFeatures(StateFeatures):
    """D0 features unchanged; the context also carries the Teacher's four randomization factors, which only the
    policy reads. The world model never predicts them (they are constant within an episode)."""

    context_dim = 14

    def forward(self, x, issued, previous_wrist, sim):
        return super().forward(x, issued, previous_wrist, sim[..., :10])


class HandContextFeatures(StateFeatures):
    """D0 features, then the episode's hand (10 finger strengths, 10 finger frictions, 40 joint frictions, see
    DomainRandomization.context) and the part of every finger's control error that the weaker finger does not answer."""

    context_dim = 10 + HAND_CONTEXT_DIM
    feature_dim = FEATURE_DIM + 40 + HAND_CONTEXT_DIM  # 100 more, 102 with DEXGYM_SKIN_RANGE (skin hardness, closer contact) at the end

    def forward(self, x, issued, previous_wrist, sim):
        ordinary = super().forward(x, issued, previous_wrist, sim[..., :10])
        hand = sim[..., 10:].expand(*x.shape[:-1], sim.shape[-1] - 10)
        missing = hand[..., :10].repeat_interleave(4, dim=-1) * ordinary[..., FEATURE_SLICES["finger_control"]]
        return torch.cat((ordinary, hand[..., :60], missing, hand[..., 60:]), dim=-1)


def hand_context_std(std):
    """The scale of the inputs after the FEATURE_DIM ordinary ones: they are built to be about 0 to 2 in size (DomainRandomization.context)."""
    return torch.cat((std.new_ones(60), std[FEATURE_SLICES["finger_control"]], std.new_ones(HandContextFeatures.feature_dim - FEATURE_DIM - 100)))


def fix_hand_context_scale(wm):
    """Give a world model that starts from zero the known scale of the hand context instead of the one measured in the prefill.

    With DEXGYM_GAP_RAMP the prefill has the nominal hand: finger strength, joint friction and skin hardness are 0 in every episode, so their
    measured spread is the floor of .01, and once the ramp begins these 91 inputs arrive a hundred times too large. take6_z1 and the block runs
    new1_k1 to new1_k10 were trained like that (2026-12-26): the error of the world model tripled during the ramp."""
    if not isinstance(wm.features, HandContextFeatures):
        return 0
    measured = wm.input_std[FEATURE_DIM:].clone()
    wm.input_mean[FEATURE_DIM:] = 0.
    wm.input_std[FEATURE_DIM:] = hand_context_std(wm.input_std)
    return int((measured <= wm.input_std_floor * 1.001).sum())


def widen_for_hand_context(modules, optimizers):
    """Let a world model trained without the hand context read it: zero weights, so the same function at the start."""
    from ..domain import WM_HAND_CONTEXT

    state = modules["wm"]
    known = state["input_mean"].numel()
    extra = HandContextFeatures.feature_dim - known
    if not WM_HAND_CONTEXT or extra <= 0:
        return False
    if known not in (FEATURE_DIM, FEATURE_DIM + 100):
        raise ValueError(f"No hand context migration from {known} inputs")
    wider = lambda value: torch.cat((value, value.new_zeros(len(value), extra)), dim=-1)
    std = state["input_std"]
    state["input_mean"] = torch.cat((state["input_mean"], std.new_zeros(extra)))
    state["input_std"] = torch.cat((std, hand_context_std(std)[known - FEATURE_DIM:]))
    state["net.0.weight"] = wider(state["net.0.weight"])
    optimizer = optimizers["wm"]
    slots = optimizer["state"].get(optimizer["param_groups"][0]["params"][0], {})
    for key, value in list(slots.items()):
        if isinstance(value, torch.Tensor) and value.ndim == 2:
            slots[key] = wider(value)
    return True


class OnlineDynamics(BasicWorldModel):
    """The fixed V1-F 370-input D0, including analytic wrists and SO(3) deltas."""

    def __init__(self, mujoco_model, device, *, geometry=None, mlp_bf16=False, batched_keypoints=False, assisted=False):
        if geometry is None:
            geometry = HandObjectGeometry(mujoco_model)
        from ..domain import WM_HAND_CONTEXT
        from ..mdp import TEACHER_OBS

        if assisted and (TEACHER_OBS or WM_HAND_CONTEXT):
            raise ValueError("The Teacher and hand contexts are not defined for assisted dynamics")
        feature_type = (AssistedStateFeatures if assisted else TeacherContextFeatures if TEACHER_OBS else
                        HandContextFeatures if WM_HAND_CONTEXT else StateFeatures)
        features_wide = 470 + max(0, HAND_CONTEXT_DIM - 60)
        features = feature_type(geometry, mode="object", control_error=True)
        super().__init__(features, variant="d0", hidden=(2048, 2048, 2048), mlp_bf16=mlp_bf16)
        if features.feature_dim != (376 if assisted else features_wide if WM_HAND_CONTEXT else 370) or HYBRID_DELTA_DIM != 92:
            raise RuntimeError("V1-F requires the 370-input, 92-delta D0 contract")
        self.batched_keypoints = batched_keypoints
        self.to(device)


def _with_context(batch, sim_context):
    if "sim" in batch:
        return batch
    from .study_gravity import sampled_context

    sim = sampled_context(batch, sim_context)
    applied = batch.get("support_wrench")
    if applied is not None:
        if sim.ndim < applied.ndim:
            sim = sim[:, None].expand(*applied.shape[:-1], sim.shape[-1])
        sim = torch.cat((sim, applied), dim=-1)
    return dict(batch, sim=sim)


def d0_losses(wm, fail_head, batch, sim_context, *, keypoint_weight=.05, failure_positive_weight=1.):
    """Train the autoregressive D0 and one contact-derived failure head.

    D0 consumes real issued controls in order. Only its first physical state is
    supplied by replay. The failure head is trained against measured penetration
    failure, independently of the dynamics gradient and the deterministic task
    completion/termination rules.
    """
    batch = _with_context(batch, sim_context)
    wm_loss, stats = rollout_loss(
        wm, batch, keypoint_weight=keypoint_weight, batched_keypoints=getattr(wm, "batched_keypoints", False),
    )
    if fail_head is None:
        return (wm_loss,), stats
    mask = batch["mask"] & torch.isfinite(batch["x"]).all(-1) & torch.isfinite(batch["u"]).all(-1)
    features = fail_head.features(batch["x"], batch["u"])
    logits = fail_head(torch.where(mask.unsqueeze(-1), features, 0.))
    label = batch["safety_failure"] & mask
    per_position = F.binary_cross_entropy_with_logits(logits, label.to(logits), reduction="none",
                                                      pos_weight=logits.new_full((), failure_positive_weight))
    positions = mask.sum()
    failure_loss = torch.where(mask, per_position, 0.).sum() / positions.clamp_min(1)
    stats.update(failure_loss=failure_loss.detach(), failure_positions=positions.detach(),
                 failure_positive=label.sum().detach(), wm_state_positions=stats["valid_steps"])
    return (wm_loss, failure_loss), stats


@torch.no_grad()
def fit_prefill_normalizers(wm, fail_head, replay, sim_context, *, batch_size=8192, expected_steps=None,
                            retain_wm_statistics=False):
    """Fit the failure normalization and initialize D0 statistics for a scratch model."""
    inherited_count = int(wm.normalization_count)
    if int(fail_head.norm.count) or (inherited_count and not retain_wm_statistics):
        raise ValueError("Online D0 and failure normalization are already fitted")
    if retain_wm_statistics and not inherited_count:
        raise ValueError("Warm-start D0 must supply fitted normalizers")
    if expected_steps is not None and replay.steps_added != expected_steps:
        raise ValueError("World-model normalization must use exactly the configured physical prefill")
    counts = replay.counts()
    positives = torch.zeros((), dtype=torch.long, device=sim_context.device)

    def batches():
        for sample in replay.prefill_batches(batch_size):
            batch = _with_context(sample, sim_context)
            valid = batch["mask"]
            for field in ("x", "x1", "u", "aux", "sim"):
                valid = valid & torch.isfinite(batch[field]).all(-1)
            features = fail_head.features(batch["x"], batch["u"])
            fail_head.norm.update_masked(features, valid)
            positives.add_((batch["safety_failure"] & valid).sum())
            yield batch

    if retain_wm_statistics:
        for _ in batches():
            pass
        report = dict(split="train", fitted_transitions=inherited_count, source="warm_start_world_model")
    else:
        report = fit_normalizers(wm, batches())
        report["hand_context_inputs_without_spread"] = fix_hand_context_scale(wm)
        report.update(input_mean=wm.input_mean.tolist(), input_std=wm.input_std.tolist())
        report["source"] = "scratch_physical_prefill"
    failure_count = int(fail_head.norm.count)
    if not failure_count:
        raise RuntimeError("Physical prefill supplied no valid failure labels")
    if not retain_wm_statistics and report["fitted_transitions"] != failure_count:
        raise RuntimeError("D0 and failure normalizers did not use the same physical prefill")
    report.update(frozen=True, prefill_steps=replay.steps_added,
                  physical_prefill_transitions=counts["retained_transitions"], failure_positions=failure_count,
                  failure_positive=int(positives))
    return report


@torch.no_grad()
def prediction_metrics(wm, batch, sim_context, *, horizons=(1, 2, 4, 8, 16)):
    """Compare open-loop rollouts to independently supplied real windows."""
    batch = _with_context(batch, sim_context)
    if any(not 0 < horizon <= batch["u"].shape[1] for horizon in horizons):
        raise ValueError("Requested horizon is outside the measured replay window")
    _, _, predicted, mask = rollout_loss(wm, batch, return_rollout=True)
    result = {}
    for horizon in horizons:
        index = horizon - 1
        valid = mask[:, index]
        count = int(valid.sum())
        row = {"physical_windows": count}
        if count:
            actual = batch["x1"][valid, index]
            model = predicted[valid, index]
            error = wm.codec.state_error(model, actual)
            values = {name: group.norm(dim=-1) for name, group in
                      zip(GROUP_NAMES, error.split(GROUP_WIDTHS, dim=-1), strict=True)}
            values["object_position_mm"] = values.pop("object_position") * 1000.
            values["object_rotation_deg"] = torch.rad2deg(values.pop("object_rotation"))
            points = _keypoints(wm.features.geometry, model) - _keypoints(wm.features.geometry, actual)
            values["hand_keypoint_mm"] = points.norm(dim=-1).flatten() * 1000.
            row.update({name: {"rmse": float(error.square().mean().sqrt()), "p95": float(error.quantile(.95))}
                        for name, error in values.items()})
        result[f"h{horizon}"] = row
    return result
