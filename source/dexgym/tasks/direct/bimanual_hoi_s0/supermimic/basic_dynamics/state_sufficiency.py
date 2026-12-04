"""Change only the hidden solver initialization at a real Cube1 control boundary."""

import argparse
from dataclasses import replace
import json
import math
from pathlib import Path
from time import perf_counter

import torch

from ...mdp import decode_action, next_goal_index
from ..codec import CommandCodec, DELTA_SLICES, StateCodec, rotation_delta
from ..config import load_teacher, make_physical_env
from ..contact_repair import identity, open_scene, record_run
from ..contact_sampling import _inset
from ..evaluate import write_json
from ..exploration import StructuredExplorer
from ..physical_snapshot import (
    _restore_warp_workspace, _warp_workspace, capture_snapshot, compare_snapshots, restore_snapshot,
)
from ..qualification import _full_interval, _measured_step, _physical_flags, _solved_substeps
from ..task_adapter import CubeTask, ExactPPOActor
from ..train import module_hash
from .collection import inside, split_ranges
from .dataset import digest, read_json
from .paired_dataset import HORIZONS, RESPONSE_FLOORS


WARMSTART = "physics.qacc_warmstart"
REGIONS = ("neither", "left", "right", "both")
UNIT_SCALES = (1000., 180. / math.pi, 1., 1.)
NUMERICAL_FLOORS = (1.e-7, 1.e-6, 1.e-6, 1.e-5)
ARMS = ("baseline", "repeat", "zero_warmstart")


def _restore(physical, snapshot, workspace):
    if workspace:
        _restore_warp_workspace(physical.batch, workspace)
    return restore_snapshot(physical, snapshot)


def _zero_warmstart(physical):
    if physical.device.type == "cuda":
        import warp as wp

        with physical.batch.stream():
            wp.to_torch(physical.batch.data.qacc_warmstart).zero_()
    else:
        for lane in physical.batch.physics.data:
            lane.qacc_warmstart.fill(0.)


def _changed_fields(comparison, *, except_field=None):
    return [key for key, equal in comparison.fields.items() if key != except_field and not bool(equal.all())]


def _branch(physical, start, workspace, raw, *, clear_warmstart):
    _restore(physical, start, workspace)
    if clear_warmstart:
        _zero_warmstart(physical)
    restored = capture_snapshot(physical)
    comparison = compare_snapshots(start, restored)
    fields = tuple(value for name, value in comparison.fields.items()
                   if not clear_warmstart or name != WARMSTART)
    exact = torch.stack(fields).all(0)
    if clear_warmstart and bool(restored.fields[WARMSTART].ne(0).any()):
        raise RuntimeError("The selected diagnostic arm did not clear the solver warm-start buffer")
    trace = []
    physical_substeps = 0
    for action in raw:
        step, elapsed = _measured_step(physical, action)
        flags = _physical_flags(step, _full_interval(elapsed))
        trace.append(dict(state=StateCodec.encode(step.state).cpu(), command=CommandCodec.encode(step.action.issued).cpu(),
                          contact=step.contacts.fraction.cpu(), flags=flags.cpu(), elapsed_s=elapsed.cpu()))
        physical_substeps += int(_solved_substeps(physical, elapsed))
    rows = {key: torch.stack([step[key] for step in trace], dim=1) for key in trace[0]}
    valid = rows["flags"][..., 0] & ~rows["flags"][..., 1:].any(-1)
    return rows | dict(exact_start=exact.cpu(),
                       changed_fields=_changed_fields(comparison, except_field=WARMSTART if clear_warmstart else None),
                       warmstart=restored.fields[WARMSTART].cpu(),
                       valid=valid.long().cumprod(1).bool(), substeps=physical_substeps)


def _controller_intervention(physical, raw, older_twist):
    """Check a feasible historical twist at the decoder, with no physical pose changes."""
    prior = physical.history
    goal = physical._goal(next_goal_index(physical.progress, physical.num_states))
    altered = replace(prior, previous_wrist_twist=older_twist)
    original = decode_action(raw, goal, prior, physical.lower, physical.upper, physical.config.action)
    counterfactual = decode_action(raw, goal, altered, physical.lower, physical.upper, physical.config.action)
    return dict(history_twist=prior.previous_wrist_twist.cpu(), older_twist=older_twist.cpu(),
                original=CommandCodec.encode(original.issued).cpu(),
                alternate=CommandCodec.encode(counterfactual.issued).cpu(),
                both_feasible=(~original.command_infeasible & ~counterfactual.command_infeasible).cpu())


def _counterfactual_packet(physical, raw, older_twist):
    start = capture_snapshot(physical)
    visible = StateCodec.encode(physical._state).cpu()
    previous = CommandCodec.encode(physical.history.previous_command).cpu()
    workspace = _warp_workspace(physical.batch) if physical.device.type == "cuda" else ()
    try:
        alternative = _controller_intervention(physical, raw[0], older_twist)
        arms = [_branch(physical, start, workspace, raw, clear_warmstart=(name == "zero_warmstart"))
                for name in ARMS]
        return dict(arms=dict(zip(ARMS, arms, strict=True)), decode_only=alternative,
                    physical_state=visible, previous_issued=previous,
                    qpos=start.fields["physics.qpos"].cpu(), qvel=start.fields["physics.qvel"].cpu(),
                    actuator_state=start.fields["physics.act"].cpu(),
                    reference_cursor=start.fields["progress.cursor"].cpu(),
                    workspace_arrays_restored=len(workspace))
    finally:
        _restore(physical, start, workspace)


def _summary(values):
    if not len(values):
        return {"median": None, "p95": None, "max": None}
    values = values.float()
    return dict(median=float(values.quantile(.5)), p95=float(values.quantile(.95)), max=float(values.max()))


def _orbit_changes(start, end):
    difference = StateCodec.difference(start, end)
    return torch.stack([difference[..., DELTA_SLICES[name]].norm(dim=-1) for name in RESPONSE_FLOORS], -1)


def _report(packets):
    episode = torch.cat([row["episode_id"] for row in packets])
    valid_anchor = torch.cat([row["complete_before_branch"] for row in packets])
    fraction = torch.cat([row["anchor_contact"] for row in packets])
    loaded = (fraction > 0).any(-1)
    mode = loaded[:, 0].long() + 2 * loaded[:, 1].long()
    data = {}
    for name in ARMS:
        arms = [row["arms"][name] for row in packets]
        keys = ("exact_start", "valid", "state", "command", "warmstart", "contact")
        data[name] = {k: torch.cat([row[k] for row in arms]) for k in keys}
        data[name]["changes"] = sorted({field for row in arms for field in row["changed_fields"]})
    baseline, repeat, alternate = (data[k] for k in ARMS)
    exact_sources = valid_anchor & baseline["exact_start"] & repeat["exact_start"] & alternate["exact_start"]
    cache_difference = (baseline["warmstart"] != alternate["warmstart"]).flatten(1).any(-1)
    repeat_issued = (baseline["command"] == repeat["command"]).all(-1).long().cumprod(1).bool()
    altered_issued = (baseline["command"] == alternate["command"]).all(-1).long().cumprod(1).bool()
    valid = baseline["valid"] & repeat["valid"] & alternate["valid"] & exact_sources[:, None]
    equal_command = repeat_issued & altered_issued
    duplicate = _orbit_changes(baseline["state"], repeat["state"])
    influence = _orbit_changes(baseline["state"], alternate["state"])
    contact_equal = ((baseline["contact"] > 0) == (alternate["contact"] > 0)).flatten(2).all(-1)
    contact_equal = contact_equal.long().cumprod(1).bool()
    selection = {"all": torch.ones_like(exact_sources)}
    selection.update({name: mode == i for i, name in enumerate(REGIONS)})
    rows = {}
    for horizon in HORIZONS:
        tick = horizon - 1
        groups = {}
        for name, group in selection.items():
            complete = valid[:, tick] & group
            matched = complete & equal_command[:, tick]
            selected = matched & cache_difference
            groups[name] = dict(complete_comparisons=int(complete.sum()), byte_identical_issued=int(matched.sum()),
                                eligible_cache_changes=int(selected.sum()), unique_episodes=int(episode[selected].unique().numel()),
                                changed_contact_intervals=int((selected & ~contact_equal[:, tick]).sum()), channels={})
            for k, (channel, floor) in enumerate(RESPONSE_FLOORS.items()):
                d, effect = duplicate[selected, tick, k], influence[selected, tick, k]
                beyond_noise = 5 * d
                groups[name]["channels"][channel] = dict(
                    repeat_noise=_summary(UNIT_SCALES[k] * d), cleared_cache_effect=_summary(UNIT_SCALES[k] * effect),
                    beyond_repeat_noise=int((effect > beyond_noise.clamp_min(NUMERICAL_FLOORS[k])).sum()),
                    beyond_training_response_floor=int((effect > beyond_noise.clamp_min(floor)).sum()),
                )
        rows[str(horizon)] = groups
    decode = {key: torch.cat([row["decode_only"][key] for row in packets]) for key in packets[0]["decode_only"]}
    eligible = valid_anchor & decode["both_feasible"] & (
        decode["older_twist"] != decode["history_twist"]).flatten(1).any(-1)
    old, new = decode["original"][eligible], decode["alternate"][eligible]
    position_m = (old[:, 40:46] - new[:, 40:46]).unflatten(-1, (2, 3)).norm(dim=-1).amax(-1)
    old_wrist, new_wrist = (value[:, 46:].unflatten(-1, (2, 3, 3)) for value in (old, new))
    rotation_deg = rotation_delta(old_wrist, new_wrist).norm(dim=-1).amax(-1).rad2deg()
    memory = dict(eligible=int(eligible.sum()), changed_issued=int((old != new).any(-1).sum()),
                  max_finger_difference_rad=_summary((old[:, :40] - new[:, :40]).abs().amax(-1)),
                  wrist_translation_change_mm=_summary(1000. * position_m),
                  wrist_rotation_change_deg=_summary(rotation_deg),
                  semantics="previous real twist substituted in the decoder only; output is not a matched physics label")
    return dict(anchor_rows=len(episode), anchor_complete=int(valid_anchor.sum()),
                exactly_restored_sources=int(exact_sources.sum()), tested_cache_changes=int((exact_sources & cache_difference).sum()),
                start_field_mismatches_by_arm={name: data[name]["changes"] for name in ARMS},
                horizons=rows, controller_memory=memory)


@torch.no_grad()
def run(args):
    if args.warmup < 8 or args.warmup % 4 or min(args.num_envs, args.rounds) < 1:
        raise ValueError("Use positive worlds and rounds, with at least eight warm controls in four-step increments")
    torch.manual_seed(args.seed)
    args.output.mkdir(parents=True, exist_ok=False)
    asset, model, reference, starts = open_scene(args)
    manifest = read_json(args.manifest)
    ranges = split_ranges(manifest, reference.sha256, reference.num_states)[args.split]
    legal = torch.as_tensor(starts)
    legal = legal[inside(legal, ranges, reserve=args.warmup + max(HORIZONS))]
    if not len(legal):
        raise ValueError("No real fresh rollout fits the registered reference split and warm/diagnostic lengths")
    physical = make_physical_env(model, reference, starts, num_envs=args.num_envs, device=args.device, seed=args.seed)
    physical.starts = legal.to(physical.device)
    task = CubeTask(physical)
    teacher = ExactPPOActor(load_teacher(args.teacher, reference, args.device)[0]).eval()
    actor_before = module_hash(teacher)
    write_json(args.output / "protocol.json", dict(
        diagnostic_only=True, policy_updates=0, perturbations=tuple(ARMS), same_issued_rule="bitwise equality at all preceding steps",
        response_floor=RESPONSE_FLOORS, numeric_floor=dict(zip(RESPONSE_FLOORS, NUMERICAL_FLOORS, strict=True)),
        split=args.split, seed=args.seed, registered_ranges=ranges,
        evaluated_horizons=HORIZONS, warmup=args.warmup, rounds=args.rounds, worlds=args.num_envs))
    rng = torch.Generator().manual_seed(args.seed)
    explorer = StructuredExplorer(args.num_envs, args.device, seed=args.seed + 198,
                                  proportions=(.35, .35, .30, 0.))
    device = physical.device
    physical_substeps = 0
    packets = []
    begun = perf_counter()
    for i in range(args.rounds):
        frames = legal[torch.randint(len(legal), (args.num_envs,), generator=rng)].to(device)
        obs = physical.reset(frames=frames)
        episode = torch.arange(args.num_envs, device=device) + (i + 1) * args.num_envs
        valid_prefix = torch.ones_like(episode, dtype=torch.bool)
        for tick in range(1, args.warmup + 1):
            prior_twist = physical.history.previous_wrist_twist.clone()
            raw = explorer(teacher(obs), episode)
            step, elapsed = _measured_step(physical, raw)
            flags = _physical_flags(step, _full_interval(elapsed))
            valid_prefix &= flags[:, 0] & ~flags[:, 1:].any(-1)
            physical_substeps += int(_solved_substeps(physical, elapsed))
            obs = step.observation
            if tick >= 4 and tick % 4 == 0 and bool(valid_prefix.any()):
                control = _inset(teacher(obs))
                tape = control.expand(max(HORIZONS), -1, -1)
                packet = _counterfactual_packet(physical, tape, prior_twist)
                packet.update(episode_id=episode.cpu(), reset_frame=frames.cpu(), anchor_contact=step.contacts.fraction.cpu(),
                              anchor_contact_peak_normal_load=step.contacts.peak_normal_force.cpu(),
                              complete_before_branch=valid_prefix.cpu().clone(), raw_control=tape.cpu(), warm_controls=tick)
                packets.append(packet)
                physical_substeps += sum(row["substeps"] for row in packet["arms"].values())
    if module_hash(teacher) != actor_before:
        raise ValueError("The frozen PPO collector changed during diagnostics")
    if not packets:
        raise ValueError("No intact real rollout reached a diagnostic anchor")
    evidence = args.output / "state_sufficiency_tapes.pt"
    torch.save(packets, evidence)
    report = _report(packets)
    report.update(status="DIAGNOSTIC_ONLY", backend=device.type,
                  attempted_controls=args.num_envs * (args.rounds * args.warmup + len(packets) * len(ARMS) * max(HORIZONS)),
                  physical_substeps=physical_substeps, snapshot_packets=len(packets),
                  wall_seconds=perf_counter() - begun, evidence_sha256=digest(evidence),
                  units={"object_position": "mm", "object_rotation": "deg",
                         "object_linear_velocity": "m/s", "object_angular_velocity": "rad/s"})
    record_run(args.output, args, identity(task, asset, reference), diagnostic_only=True,
               source_actor_sha256=actor_before, actor_updates=0, critic_updates=0, policy_updates=0)
    write_json(args.output / "state_sufficiency.json", report)
    print(json.dumps(report, allow_nan=False), flush=True)


def main():
    from .qualification import _physical_arguments

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "development"), default="development")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--num-envs", type=int, default=16)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--warmup", type=int, default=12)
    _physical_arguments(parser)
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
