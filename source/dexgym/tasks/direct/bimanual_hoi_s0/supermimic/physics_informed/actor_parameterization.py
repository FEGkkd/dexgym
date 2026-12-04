"""Optional bounded correction to the frozen PPO6000 mean policy."""

import argparse
from copy import deepcopy
from dataclasses import fields
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn

from ...mdp import ACTION_DIM, OBSERVATION_DIM, decode_action, next_goal_index, orientation_error


CHANNEL_GROUPS = {
    "left_finger": (0, 20), "right_finger": (20, 40),
    "left_wrist_translation": (40, 43), "right_wrist_translation": (43, 46),
    "left_wrist_rotation": (46, 49), "right_wrist_rotation": (49, 52),
}
COMMAND_SLICES = {"finger_rad": slice(0, 40), "wrist_translation_m": slice(40, 46),
                  "wrist_rotation_rad": slice(46, 52)}
PARITY_FIELDS = (
    "frame_index", "physical_time_s", "actual_finger_q", "actual_wrist_pose", "actual_wrist_twist",
    "actual_object_pose", "actual_object_twist", "bounded_action", "requested_wrist_pose", "requested_finger_q",
    "issued_wrist_pose", "issued_finger_q", "contact_fraction", "contact_peak_normal_n", "penetration_m",
    "gravity_g", "gravity_vector_m_s2", "reward", "dropped", "numerical_failure", "overflow", "failure",
    "reference_end", "truncated", "contact_region_load_n", "contact_hand_moment_nm",
)


def project_action(action):
    """True elementwise Euclidean box projection, including its boundary kink."""
    one = action.new_tensor(1.)
    return torch.minimum(torch.maximum(action, -one), one)


class BoundedResidualActor(nn.Module):
    """Keep the exact teacher and learn at most a small normalized action correction.

    Freezing the teacher parameters preserves gradients through observations
    in closed-loop BPTT. The true projection uses the same box as the solver,
    before the solver applies joint limits and coupled wrist constraints.
    """

    def __init__(self, exact_teacher, observation_dim=OBSERVATION_DIM, correction_limit=.05):
        super().__init__()
        if observation_dim < 1 or not math.isfinite(correction_limit) or not 0. < correction_limit <= .2:
            raise ValueError("Expected a positive observation width and a normalized correction limit in (0, .2]")
        self.teacher = deepcopy(exact_teacher).eval().requires_grad_(False)
        prototype = next((value for value in self.teacher.parameters() if value.is_floating_point()), None)
        if prototype is None:
            prototype = next((value for value in self.teacher.buffers() if value.is_floating_point()), None)
        options = {} if prototype is None else {"device": prototype.device, "dtype": prototype.dtype}
        self.head = nn.Linear(observation_dim, ACTION_DIM, **options)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        self.correction_limit = float(correction_limit)

    def train(self, mode=True):
        super().train(mode)
        self.teacher.eval()
        return self

    def teacher_action(self, observation):
        raw = self.teacher(observation)
        if raw.ndim != 2 or raw.shape[-1] != ACTION_DIM:
            raise ValueError("Expected one exact teacher action per batched 52D control")
        return project_action(torch.nan_to_num(raw, nan=0., posinf=0., neginf=0.))

    def correction(self, observation):
        policy = observation if torch.is_tensor(observation) else observation["policy"]
        return self.correction_limit * self.head(policy.tanh()).tanh()

    def forward(self, observation):
        return project_action(self.teacher_action(observation) + self.correction(observation))


def _batch(values):
    first = values[0]
    if torch.is_tensor(first):
        return torch.cat([value.detach().clone() for value in values])
    return type(first)(**{field.name: _batch([getattr(value, field.name) for value in values])
                          for field in fields(first)})


def _summary(values):
    value = values.detach().double().flatten()
    finite = value[torch.isfinite(value)]
    return dict(n=value.numel(), nonfinite=value.numel() - finite.numel(),
                median=float(torch.quantile(finite, .5)) if len(finite) else None,
                p95=float(torch.quantile(finite, .95)) if len(finite) else None,
                max=float(finite.max()) if len(finite) else None)


def _physical_command_decode(raw, goal, history, lower, upper, scales, baseline_wrist):
    command = decode_action(raw, goal, history, lower, upper, scales).issued
    angular = orientation_error(baseline_wrist[..., 3:], command.wrist_pose[..., 3:])
    return torch.cat((command.finger_q, command.wrist_pose[..., :3].flatten(1), angular.flatten(1)), -1)


def _choose_boundary_channels(records, cap):
    raw = _batch([record["raw_action"] for record in records])
    selected, counts = [], {}
    for label, (begin, end) in CHANNEL_GROUPS.items():
        for sign, sign_name in ((1, "upper"), (-1, "lower")):
            sites = (sign * raw[:, begin:end] >= 1.).nonzero().tolist()
            key = f"{label}/{sign_name}"
            counts[key] = len(sites)
            if len(sites) > cap:
                indices = np.linspace(0, len(sites) - 1, cap, dtype=int)
                sites = [sites[index] for index in indices]
            selected.extend((frame, begin + channel, sign, key) for frame, channel in sites)
    return raw, selected, counts


def audit_boundaries(records, lower, upper, scales, *, epsilon=.002, max_per_group_sign=8):
    """Probe both signs at real Native observations without changing the simulated object."""
    if not 1.e-4 <= epsilon <= .02 or not 1 <= max_per_group_sign <= 64:
        raise ValueError("Use bounded normalized finite differences and a positive per-group case cap")
    if not records:
        return dict(status="BLOCKED", reason="No Native source observations", evaluated_sites=0), {}
    raw, selected, counts = _choose_boundary_channels(records, max_per_group_sign)
    if not selected:
        return dict(status="BLOCKED", reason="No teacher components touched a box boundary",
                    evaluated_sites=0, available_group_sign_counts=counts), {}
    device = raw.device
    row = torch.as_tensor([i for i, _, _, _ in selected], dtype=torch.long, device=device)
    channel = torch.as_tensor([j for _, j, _, _ in selected], dtype=torch.long, device=device)
    sign = torch.as_tensor([s for _, _, s, _ in selected], dtype=raw.dtype, device=device)
    raw = raw[row]
    inward = -sign[:, None] * torch.nn.functional.one_hot(channel, ACTION_DIM).to(raw)
    goal = _batch([records[i]["goal"] for i, _, _, _ in selected])
    history = _batch([records[i]["history"] for i, _, _, _ in selected])
    lower, upper = lower.clone(), upper.clone()
    base = project_action(raw)
    baseline_wrist = decode_action(base, goal, history, lower, upper, scales).issued.wrist_pose.detach()

    def exact(delta):
        proposal = raw + delta[:, None] * inward
        return proposal.clamp(-1., 1.), _physical_command_decode(proposal, goal, history, lower, upper, scales,
                                                                  baseline_wrist)

    def residual(delta):
        proposal = project_action(base + delta[:, None] * inward)
        return proposal, _physical_command_decode(proposal, goal, history, lower, upper, scales, baseline_wrist)

    zero = raw.new_zeros(len(raw))
    picks = torch.arange(len(raw), device=device)
    results, details = {}, {}
    for name, method in (("exact_teacher_raw", exact), ("bounded_residual", residual)):
        at_center, auto = torch.func.jvp(method, (zero,), (torch.ones_like(zero),))
        incoming = method(zero + epsilon)
        outgoing = method(zero - epsilon)
        inward_derivative = tuple((value - mid) / epsilon for value, mid in zip(incoming, at_center, strict=True))
        outward_derivative = tuple((mid - value) / epsilon for value, mid in zip(outgoing, at_center, strict=True))
        central = tuple((hi - lo) / (2. * epsilon) for hi, lo in zip(incoming, outgoing, strict=True))
        measurements = dict(inward=inward_derivative, outward=outward_derivative, central=central, autodiff=auto)
        projected = {mode: -sign * values[0][picks, channel] for mode, values in measurements.items()}
        commands = {group: {mode: _summary(values[1][:, span].norm(dim=-1))
                             for mode, values in measurements.items()} for group, span in COMMAND_SLICES.items()}
        changed = (incoming[1] - at_center[1]).abs().amax(dim=-1) > 1.e-7
        asymmetry = (inward_derivative[1] - outward_derivative[1]).abs().amax(dim=-1) > .001
        results[name] = dict(
            projection_along_inward_axis={key: _summary(value) for key, value in projected.items()},
            issued_command_directional_norms=commands,
            issued_inward_changed_sites=int(changed.sum()), issued_one_sided_asymmetry_sites=int(asymmetry.sum()),
            issued_autodiff_minus_central={group: _summary((auto[1][:, span] - central[1][:, span]).norm(dim=-1))
                                            for group, span in COMMAND_SLICES.items()},
            issued_changed_by_group_sign={key: int(changed[torch.as_tensor(
                [sample[3] == key for sample in selected], dtype=torch.bool, device=device)].sum()) for key in counts},
        )
        for mode, value in projected.items():
            details[f"{name}_{mode}_projection"] = value.detach().cpu().numpy()
        for mode, value in measurements.items():
            details[f"{name}_{mode}_issued_tangent"] = value[1].detach().cpu().numpy()
    details.update(source_frame=np.asarray([records[i]["frame"] for i, _, _, _ in selected]),
                   action_channel=channel.cpu().numpy(), boundary_sign=sign.cpu().numpy(),
                   teacher_raw=raw[picks, channel].detach().cpu().numpy(),
                   channel_group_and_sign=np.asarray([key for _, _, _, key in selected]))
    expected = "Box projection has numerical slope 1 inward, 0 outward, and central slope 0.5 at equality."
    residual = "bounded_residual"
    projection_pass = all(np.allclose(details[f"{residual}_{mode}_projection"], slope, rtol=0, atol=2.e-4)
                          for mode, slope in (("inward", 1.), ("outward", 0.), ("central", .5), ("autodiff", .5)))
    return dict(status="PASS" if projection_pass else "FAIL", projected_contract_pass=bool(projection_pass),
                numerical_perturbation=epsilon, expected_projected_contract=expected,
                evaluated_sites=len(selected), observed_source_frames=len(records), available_group_sign_counts=counts,
                evaluated_source_frequencies={key: sum(sample[3] == key for sample in selected) for key in counts},
                results=results), details


def _teacher_case(asset, reference, starts, actor, reward, horizon, count):
    from ...ppo_evaluate import physical_case
    from ..config import make_physical_env
    from ..evaluate import NativeContacts, physical_quality

    env = make_physical_env(asset.load_model(), reference, starts, num_envs=1, device="cpu", reward_config=reward,
                            horizon=horizon)
    recorder = NativeContacts(env)
    selection = set(np.linspace(0, horizon - 1, min(count, horizon), dtype=int))
    records = []
    step = env.step

    def capture(action, *, auto_reset=False):
        frame = int(env.progress.cursor[0])
        if frame in selection:
            records.append(dict(frame=frame, raw_action=action.detach().clone(),
                                history=_batch([env.history]),
                                goal=_batch([env._goal(next_goal_index(env.progress, env.num_states))])))
        return step(action, auto_reset=auto_reset)

    env.step = capture
    try:
        trace, report, _ = physical_case(env, 0, horizon, actor)
    finally:
        env.step = step
    if recorder.loads:
        trace["contact_region_load_n"] = np.asarray(recorder.loads)
        trace["contact_hand_moment_nm"] = np.asarray(recorder.moments)
        report["physical_quality"] = physical_quality(trace, report, reference)
    return trace, report, records, env.lower, env.upper, env.config.action


def audit_native_parameterization(asset, reference, starts, exact_teacher, *, output, correction_limit=.05,
                                  horizon=None, audit_frames=32, epsilon=.002):
    """Replay two separate 1g Native worlds from frame zero and audit real issued commands."""
    from ..config import R0_REWARD
    from ..evaluate import native_case, write_json
    from ..train import module_hash

    horizon = reference.control_intervals if horizon is None else horizon
    if not 1 <= horizon <= reference.control_intervals or not 1 <= audit_frames <= 640:
        raise ValueError("The requested prefix or audit observation count is out of range")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    teacher = deepcopy(exact_teacher).cpu().eval()
    residual = BoundedResidualActor(teacher, correction_limit=correction_limit).eval()
    teacher_hash = module_hash(teacher)
    baseline, baseline_report, observations, lower, upper, scales = _teacher_case(
        asset, reference, starts, teacher, R0_REWARD, horizon, audit_frames)
    variant, variant_report = native_case(asset, reference, starts, residual, R0_REWARD, 0, horizon,
                                          contact_substeps=True)
    exact = {name: bool(name in baseline and name in variant
                        and np.array_equal(baseline[name], variant[name])) for name in PARITY_FIELDS}
    actual = baseline.get("sampled_action")
    alternative = variant.get("sampled_action")
    at_zero = bool(actual is not None and alternative is not None and np.array_equal(
        np.clip(np.nan_to_num(actual, nan=0., posinf=0., neginf=0.), -1, 1), alternative))
    probes, rows = audit_boundaries(observations, lower, upper, scales, epsilon=epsilon)
    if rows:
        np.savez_compressed(output / "boundary_probes.npz", **rows)
    np.savez_compressed(output / "exact_ppo_native.npz", **baseline)
    np.savez_compressed(output / "bounded_residual_zero_native.npz", **variant)
    unchanged = module_hash(teacher) == teacher_hash == module_hash(residual.teacher)
    paired = all(exact.values()) and at_zero and unchanged
    healthy = (baseline_report["complete"] and variant_report["complete"] and
               all(report["mid_episode_resets"] == 0 and not report["numerical_failure"]
                   for report in (baseline_report, variant_report)))
    full = horizon == reference.control_intervals
    status = "FAIL" if not paired or not healthy or probes["status"] == "FAIL" else (
        "BLOCKED_BOUNDARY_COVERAGE" if probes["status"] != "PASS" else "PASS" if full else "PASS_PREFIX_DIAGNOSTIC")
    report = dict(
        status=status, reference_sha256=reference.sha256, exact_teacher_module_sha256=teacher_hash,
        residual_actor_module_sha256=module_hash(residual), teacher_parameters_unchanged=unchanged,
        correction_limit=correction_limit, correction_initialization="all affine weights and biases exactly zero",
        correction_trainable_parameters=sum(p.numel() for p in residual.parameters() if p.requires_grad),
        nonzero_correction_has_been_trained=False, planned_physical_intervals=horizon,
        reference_control_intervals=reference.control_intervals, ran_full_reference=full,
        teacher_observed_controls=baseline_report["observed_control_intervals"],
        residual_observed_controls=variant_report["observed_control_intervals"],
        actual_solver_substeps=sum(report["physics_steps_from_clock"] or 0
                                   for report in (baseline_report, variant_report)),
        exact_decoded_and_physical_parity=paired, zero_policy_matches_teacher_component_clamp=at_zero,
        exact_fields=exact, exact_teacher=baseline_report, residual_zero=variant_report, boundary=probes,
        issued_boundary_scope="Static decoder checks at real Native observations, with matched goal/history and no new solve",
    )
    write_json(output / "actor_parameterization_report.json", report)
    return report


def main():
    from ..config import PPO6000_SHA256, load_teacher
    from ..contact_repair import open_scene
    from ..evaluate import write_json
    from ..task_adapter import ExactPPOActor
    from ..train import LIBRARY, TEACHER

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, default=LIBRARY)
    parser.add_argument("--teacher", type=Path, default=TEACHER)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--correction-limit", type=float, default=.05)
    parser.add_argument("--horizon", type=int)
    parser.add_argument("--audit-frames", type=int, default=32)
    parser.add_argument("--epsilon", type=float, default=.002)
    args = parser.parse_args()
    asset, _, reference, starts = open_scene(args)
    teacher, _ = load_teacher(args.teacher, reference, "cpu")
    report = audit_native_parameterization(asset, reference, starts, ExactPPOActor(teacher), output=args.output,
                                          correction_limit=args.correction_limit, horizon=args.horizon,
                                          audit_frames=args.audit_frames, epsilon=args.epsilon)
    report["teacher_checkpoint_sha256"] = PPO6000_SHA256
    write_json(args.output / "actor_parameterization_report.json", report)
    print(report["status"], "teacher controls", report["teacher_observed_controls"],
          "residual controls", report["residual_observed_controls"],
          "boundary sites", report["boundary"]["evaluated_sites"], flush=True)
    return 0 if report["status"] in ("PASS", "PASS_PREFIX_DIAGNOSTIC") else 1


if __name__ == "__main__":
    raise SystemExit(main())
