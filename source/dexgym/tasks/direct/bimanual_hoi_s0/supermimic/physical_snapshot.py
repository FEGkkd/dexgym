"""Indexed physical branching at control boundaries on isolated probe environments."""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields, is_dataclass, replace
from time import perf_counter
from weakref import ref

import mujoco
import numpy as np
import torch

from ..mdp import ACTION_DIM, CONTROL_DT, orientation_error
from ..physics.contract import ContactReport


_INTEGRATION = ("time", "qpos", "qvel", "act", "ctrl", "qacc_warmstart", "qfrc_applied",
                "xfrc_applied", "eq_active", "mocap_pos", "mocap_quat", "userdata")
_DERIVED = ("qacc", "qfrc_actuator", "xpos", "xanchor", "site_xpos", "geom_xpos", "nefc", "solver_niter")
_WARP_OPTIONAL = ("history", "plastic", "act_dot", "tree_asleep", "sensordata", "xquat", "xmat",
                  "geom_xquat", "geom_xmat", "site_xquat", "site_xmat", "overflow", "ne", "nf", "nl")
_NATIVE_CONTROLLER = ("_finger_command", "_applied_finger_command", "_requested_wrist_pose",
                      "_previous_wrist_target", "_prescribed_wrist_pose", "_prescribed_wrist_twist",
                      "_control_cycles", "_physics_substeps")


@dataclass(frozen=True)
class PhysicalSnapshot:
    world_indices: torch.Tensor
    fields: dict[str, torch.Tensor]
    config: object
    backend: str
    _origin: object
    _native_data: tuple = ()
    _native_contacts: ContactReport | None = None
    _warp_contacts: dict[str, torch.Tensor] | None = None
    _rng: torch.Tensor | None = None
    _cycles: int | None = None


@dataclass(frozen=True)
class SnapshotComparison:
    exact: torch.Tensor
    fields: dict[str, torch.Tensor]


def _indices(values, limit, device, label, *, unique=True):
    if values is None:
        return torch.arange(limit, device=device)
    ids = torch.as_tensor(values, device=device)
    if ids.ndim == 0:
        ids = ids.unsqueeze(0)
    if ids.ndim != 1 or not len(ids) or ids.dtype not in (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64):
        raise ValueError(f"{label} must be a nonempty vector of integer indices")
    ids = ids.to(torch.long)
    if bool((ids < 0).any() or (ids >= limit).any()) or (unique and len(ids.unique()) != len(ids)):
        raise ValueError(f"{label} contains invalid or duplicate world/row indices")
    return ids


def _tensor_fields(tree, prefix):
    for field in fields(tree):
        name = f"{prefix}.{field.name}"
        value = getattr(tree, field.name)
        if torch.is_tensor(value):
            yield name, value
        else:
            yield from _tensor_fields(value, name)


def _select(value, ids):
    return value.detach().index_select(0, ids)


def _restore_tree(tree, prefix, values, ids, rows):
    updates = {}
    for field in fields(tree):
        name = f"{prefix}.{field.name}"
        value = getattr(tree, field.name)
        if torch.is_tensor(value):
            updates[field.name] = value.index_copy(0, ids, _select(values[name], rows))
        else:
            updates[field.name] = _restore_tree(value, name, values, ids, rows)
    return replace(tree, **updates)


def _require_eligible(env):
    if env.progress is None or env.history is None or env._state is None:
        raise RuntimeError("Take a physical branch snapshot after an explicit reset or complete control interval")
    if env.device.type == "cuda":
        # Sleep and contact sensors can depend on previous shared contact arena entries.
        # The fixed rigid Cube1 scene uses neither, nor an external plugin or callback.
        sleep = getattr(mujoco.mjtEnableBit, "mjENBL_SLEEP", 0)
        if (int(env.model.opt.enableflags) & int(sleep) or env.model.nsensor
                or getattr(env.model, "nplugin", 0) or getattr(env.model, "nflex", 0)):
            raise ValueError("Indexed Warp snapshots require rigid, awake worlds without sensor or plugin history")
        if not env.batch._model.opt.run_collision_detection:
            raise ValueError("Indexed Warp snapshots require the scene's normal collision rebuild")
    elif env.batch.physics.last_substeps:
        raise ValueError("Native snapshots are available at TrackingEnv control boundaries")


def _warp_buffers(batch):
    import warp as wp

    result = {"controller.previous_wrist": batch._previous_wrist}
    for name in (*_INTEGRATION, *_DERIVED, *_WARP_OPTIONAL):
        value = getattr(batch.data, name, None)
        if value is not None and value.size:
            tensor = wp.to_torch(value)
            if tensor.shape[0] != batch.num_envs:
                raise RuntimeError(f"Physical Warp buffer {name} is not indexed by world")
            result[f"physics.{name}"] = tensor
    for name in ("qpos", "qvel", "ctrl", "time", "qacc_warmstart", "xpos", "xanchor", "site_xpos"):
        if f"physics.{name}" not in result:
            raise RuntimeError(f"Required physical Warp buffer {name} is missing")
    return result


def _select_native_contacts(report, ids):
    return ContactReport(tuple(report.end[i] for i in ids),
                         tuple(tuple(row[i] for i in ids) for row in report.substeps),
                         report.peak_penetration[ids].copy())


def _warp_contact_evidence(batch, ids):
    import warp as wp

    contact = batch.data.contact
    valid = batch._contact_index < batch._nacon.reshape(-1)[0]
    selected = torch.nonzero(valid & torch.isin(batch._world.long(), ids)).flatten()
    evidence = {name: _select(wp.to_torch(value), selected)
                for name in ("worldid", "geom", "dist", "pos", "frame", "friction", "dim", "efc_address")
                if (value := getattr(contact, name, None)) is not None and value.size}
    return evidence


@torch.no_grad()
def capture_snapshot(env, indices=None, *, include_contacts=False):
    """Capture selected physical worlds without touching the live solver state."""
    _require_eligible(env)
    ids = _indices(indices, env.num_envs, env.device, "Snapshot worlds")
    entire_batch = len(ids) == env.num_envs
    native_data = ()
    native_contacts = warp_contacts = None
    batch = env.batch
    with batch.stream():
        if env.device.type == "cuda":
            captured = {name: _select(value, ids) for name, value in _warp_buffers(batch).items()}
            if env.model.na == 0:
                captured["physics.act"] = captured["physics.qpos"].new_empty((len(ids), 0))
            if include_contacts:
                # Warp contact entries share a batch-wide arena. Preserve them for
                # evidence only. The next rigid, awake solve rebuilds that arena.
                warp_contacts = _warp_contact_evidence(batch, ids)
        else:
            physics = batch.physics
            selected = ids.tolist()
            native_data = tuple(mujoco.MjData(env.model) for _ in selected)
            for target, index in zip(native_data, selected, strict=True):
                mujoco.mj_copyData(target, env.model, physics.data[index])
            native_contacts = _select_native_contacts(physics.read_contacts(), selected)
            captured = {f"physics.{name}": torch.from_numpy(np.stack([getattr(data, name) for data in native_data]))
                        for name in (*_INTEGRATION, *_DERIVED, "ncon", "act_dot") if hasattr(native_data[0], name)}
            captured["physics.warning_number"] = torch.from_numpy(np.stack([d.warning.number for d in native_data]))
            captured.update({f"controller.{name[1:]}": torch.from_numpy(getattr(physics, name)[selected].copy())
                             for name in _NATIVE_CONTROLLER})
        captured["gravity"] = _select(batch.gravity(), ids)
        captured["observation"] = _select(env._observation(), ids)
        for prefix, tree in (("progress", env.progress), ("history", env.history), ("state", env._state)):
            captured.update({name: _select(value, ids) for name, value in _tensor_fields(tree, prefix)})
        rng = env.rng.get_state() if entire_batch else None
    return PhysicalSnapshot(ids.clone(), captured, env.config, env.device.type, ref(env), native_data,
                            native_contacts, warp_contacts, rng, env.cycles if entire_batch else None)


def _restore_native_contacts(physics, report, destinations, rows):
    prior = physics.read_contacts()
    selected = dict(zip(destinations, rows, strict=True))
    end = tuple(report.end[selected[i]] if i in selected else row for i, row in enumerate(prior.end))
    substeps = tuple(
        tuple((report.substeps[tick][selected[i]] if tick < len(report.substeps) else ()) if i in selected
              else (prior.substeps[tick][i] if tick < len(prior.substeps) else ())
              for i in range(physics.num_envs))
        for tick in range(max(len(report.substeps), len(prior.substeps)))
    )
    peak = prior.peak_penetration.copy()
    peak[destinations] = report.peak_penetration[rows]
    physics._contacts = ContactReport(end, substeps, peak)


@torch.no_grad()
def restore_snapshot(env, snapshot, destinations=None, *, source_rows=None):
    """Restore the same lanes, or clone selected rows into unique lanes on the same probe env."""
    _require_eligible(env)
    if snapshot._origin() is not env or env.config != snapshot.config:
        raise ValueError("Physical restore requires the original simulator and its unchanged configuration")
    ids = _indices(snapshot.world_indices if destinations is None else destinations,
                   env.num_envs, env.device, "Restore worlds")
    rows = _indices(source_rows, len(snapshot.world_indices), env.device, "Snapshot rows", unique=False)
    if len(ids) != len(rows):
        raise ValueError("Provide one source snapshot row per destination world")
    batch, values = env.batch, snapshot.fields
    with batch.stream():
        if not torch.equal(_select(batch.gravity(), ids), _select(values["gravity"], rows)):
            raise ValueError("Snapshot gravity differs from the destination world")
        if env.device.type == "cuda":
            buffers = _warp_buffers(batch)
            for name, target in buffers.items():
                target.index_copy_(0, ids, _select(values[name], rows))
        else:
            physics = batch.physics
            selected, sources = ids.tolist(), rows.tolist()
            for target, source in zip(selected, sources, strict=True):
                mujoco.mj_copyData(physics.data[target], env.model, snapshot._native_data[source])
            for name in _NATIVE_CONTROLLER:
                getattr(physics, name)[selected] = values[f"controller.{name[1:]}"][sources].numpy()
            _restore_native_contacts(physics, snapshot._native_contacts, selected, sources)

        env.progress = _restore_tree(env.progress, "progress", values, ids, rows)
        env.history = _restore_tree(env.history, "history", values, ids, rows)
        # Read the restored physics and observations instead of overwriting the
        # visible state with the stored witness the comparator is checking.
        env._state = batch.state()
        if snapshot._rng is not None and torch.equal(ids, snapshot.world_indices) and torch.equal(
            rows, torch.arange(env.num_envs, device=env.device)
        ):
            env.rng.set_state(snapshot._rng)
            env.cycles = snapshot._cycles
        return env._observation()


def compare_snapshots(expected, actual, *, expected_rows=None):
    """Compare copied state and task memory rowwise, requiring exact finite values."""
    rows = _indices(expected_rows, len(expected.world_indices), expected.world_indices.device,
                    "Expected rows", unique=False)
    if len(rows) != len(actual.world_indices) or expected.fields.keys() != actual.fields.keys():
        raise ValueError("Snapshot comparison requires aligned rows and matching physical fields")
    evidence = {}
    for name, actual_value in actual.fields.items():
        wanted = _select(expected.fields[name], rows)
        if wanted.shape != actual_value.shape or wanted.dtype != actual_value.dtype:
            raise ValueError(f"Incompatible physical snapshot field {name}")
        equal = wanted == actual_value
        if wanted.is_floating_point():
            equal &= torch.isfinite(wanted) & torch.isfinite(actual_value)
        evidence[name] = equal.reshape(len(rows), -1).all(-1)
    return SnapshotComparison(torch.stack(tuple(evidence.values())).all(0), evidence)


def snapshot_payload(snapshot):
    """Serialize probe evidence independently of the simulator and restore handles."""
    native = snapshot._native_contacts
    contacts = snapshot._warp_contacts
    if native is not None:
        contacts = {"end": [[asdict(contact) for contact in lane] for lane in native.end],
                    "substeps": [[[asdict(contact) for contact in lane] for lane in tick] for tick in native.substeps],
                    "peak_penetration": torch.from_numpy(native.peak_penetration.copy())}
    elif contacts is not None:
        contacts = {name: value.to("cpu", copy=True) for name, value in contacts.items()}
    return dict(backend=snapshot.backend, world_indices=snapshot.world_indices.to("cpu", copy=True),
                fields={name: value.to("cpu", copy=True) for name, value in snapshot.fields.items()},
                config=asdict(snapshot.config),
                contact_evidence=contacts, cycles=snapshot._cycles,
                rng_state=None if snapshot._rng is None else snapshot._rng.clone())


def _probe_clock(env, ids):
    if env.device.type == "cuda":
        import warp as wp

        with env.batch.stream():
            return _select(wp.to_torch(env.batch.data.time), ids)
    return torch.tensor([env.batch.physics.data[i].time for i in ids.tolist()], dtype=torch.float64)


def _warp_workspace(batch):
    """Copy persistent Warp data, including the packed contact/constraint arena, for diagnosis."""
    import warp as wp

    def arrays(component):
        if isinstance(component, wp.array) and component.size:
            yield component
        elif is_dataclass(component):
            for field in fields(component):
                yield from arrays(getattr(component, field.name))

    with batch.stream():
        return tuple((array, wp.clone(array)) for array in (*arrays(batch.data), batch._force))


def _restore_warp_workspace(batch, workspace):
    import warp as wp

    with batch.stream():
        for target, saved in workspace:
            wp.copy(target, saved, stream=batch._stream)


def _run_smoke_branch(env, original, source, destinations, actions, horizons, workspace):
    if workspace:
        _restore_warp_workspace(env.batch, workspace)
    restore_snapshot(env, original)
    common = compare_snapshots(original, capture_snapshot(env))
    rows = torch.zeros_like(destinations)
    all_worlds = torch.arange(env.num_envs, device=env.device)
    untouched = all_worlds[~torch.isin(all_worlds, destinations)]
    before = capture_snapshot(env, untouched) if len(untouched) else None
    restore_snapshot(env, source, destinations, source_rows=rows)
    start = compare_snapshots(source, capture_snapshot(env, destinations), expected_rows=rows)
    local = compare_snapshots(before, capture_snapshot(env, untouched)).exact if before is not None else None
    time = _probe_clock(env, all_worlds)
    t0 = perf_counter()
    complete = torch.ones_like(destinations, dtype=torch.bool)
    completed_all = attempted = substeps_all = 0
    mark = {}
    for horizon, action in enumerate(actions, start=1):
        if action.ndim == 1:
            action = action.expand(env.num_envs, -1)
        else:
            proposals = _select(action, source.world_indices).expand(len(destinations), -1)
            action = action.index_copy(0, destinations, proposals)
        outcome = env.step(action, auto_reset=False)
        updated = _probe_clock(env, all_worlds)
        elapsed = updated - time
        full = torch.isfinite(elapsed) & ((elapsed - CONTROL_DT).abs() <= 2e-5)
        completed_all += int(full.sum())
        substeps_all += int((elapsed / env.model.opt.timestep).nan_to_num(0., posinf=0., neginf=0.).round().clamp_min(0).sum())
        attempted += env.num_envs
        complete &= _select(full, destinations)
        complete &= ~_select(outcome.transition.done | outcome.contacts.overflow, destinations)
        time = updated
        if horizon in horizons:
            mark[horizon] = (capture_snapshot(env, destinations), outcome.contacts)
        if not bool(complete.any()):
            break
    cost = dict(attempted_intervals=attempted, completed_intervals=completed_all,
                solver_substeps=substeps_all, measured_wall_seconds=perf_counter() - t0)
    return start, local, complete, mark, cost, common


def _matrix_smoke_report(anchor, repeat):
    start, untouched, complete, marks, cost, common = repeat
    evidence = {}
    for horizon in sorted(anchor[3].keys() & marks.keys()):
        expected, expected_contact = anchor[3][horizon]
        observed, observed_contact = marks[horizon]
        rows = torch.zeros_like(observed.world_indices)
        exact = compare_snapshots(expected, observed, expected_rows=rows)
        p = expected.fields["state.object_pose"].expand(len(rows), -1)
        q = observed.fields["state.object_pose"]
        contact_a = _select(expected_contact.fraction, expected.world_indices).expand(len(rows), -1, -1)
        contact_b = _select(observed_contact.fraction, observed.world_indices)
        evidence[str(horizon)] = dict(
            exact=exact.exact.tolist(),
            mismatched_fields=[name for name, equal in exact.fields.items() if not bool(equal.all())],
            object_position_error_m=(q[..., :3] - p[..., :3]).norm(dim=-1).tolist(),
            object_orientation_error_rad=orientation_error(q[..., 3:], p[..., 3:]).norm(dim=-1).tolist(),
            contact_regions_equal=((contact_a > 0) == (contact_b > 0)).flatten(1).all(-1).tolist(),
        )
    return dict(exact_start=start.exact.tolist(),
                start_mismatched_fields=[name for name, equal in start.fields.items() if not bool(equal.all())],
                full_batch_common_state_exact=common.exact.tolist(),
                full_batch_common_state_mismatched_fields=[name for name, pairs in common.fields.items()
                                                           if not bool(pairs.all())],
                untouched_lanes_exact=None if untouched is None else untouched.tolist(),
                complete_without_terminal=complete.tolist(), horizons=evidence, cost=cost)


@torch.no_grad()
def smoke_snapshot_branching(env, actions, source, destinations=None, *, horizons=(1, 4, 8), pulse=None,
                             restore_warp_workspace=False):
    """Measure identical-action repeat noise and optional signed pulse responses.

    One physical source lane is compared with another solve in the same lane.
    Optional cross-world results are reported independently. The probe restores
    the complete original environment on exit and never invokes automatic reset.
    The optional Warp workspace copy also rewinds the shared solver arenas so
    their effect can be measured independently of indexed restore and repeat noise.
    """
    actions = torch.as_tensor(actions, dtype=torch.float32, device=env.device)
    if (not horizons or min(horizons) < 1 or actions.ndim not in (2, 3) or actions.shape[-1] != ACTION_DIM
            or (actions.ndim == 3 and actions.shape[1] != env.num_envs)
            or len(actions) < max(horizons) or not bool(torch.isfinite(actions).all())):
        raise ValueError("Expected one finite 52D action per step through the requested horizons")
    actions = actions[:max(horizons)]
    source = _indices(source, env.num_envs, env.device, "Smoke source")
    if len(source) != 1:
        raise ValueError("Snapshot smoke requires exactly one physical source lane")
    targets = None if destinations is None else _indices(destinations, env.num_envs, env.device, "Smoke destinations")
    if pulse is not None:
        pulse = torch.as_tensor(pulse, dtype=actions.dtype, device=env.device)
        if pulse.shape != (ACTION_DIM,) or not bool(torch.isfinite(pulse).all()):
            raise ValueError("Expected a finite 52D first-action pulse")
    original = capture_snapshot(env)
    point = capture_snapshot(env, source)
    if restore_warp_workspace and env.device.type != "cuda":
        raise ValueError("Only Warp has an optional shared workspace to restore")
    workspace = _warp_workspace(env.batch) if restore_warp_workspace else ()
    try:
        anchor = _run_smoke_branch(env, original, point, source, actions, horizons, workspace)
        report = {"same_lane": _matrix_smoke_report(
            anchor, _run_smoke_branch(env, original, point, source, actions, horizons, workspace)),
            "anchor_cost": anchor[4], "anchor_full_batch_common_state_exact": anchor[5].exact.tolist(),
            "anchor_exact_start": anchor[0].exact.tolist(), "anchor_complete_without_terminal": anchor[2].tolist(),
            "restored_warp_workspace_arrays": len(workspace)}
        if targets is not None:
            report["cross_lane"] = _matrix_smoke_report(
                anchor, _run_smoke_branch(env, original, point, targets, actions, horizons, workspace))
        if pulse is not None:
            for name, sign in (("plus", 1), ("minus", -1)):
                signed = actions.clone()
                if actions.ndim == 2:
                    signed[0] += sign * pulse
                else:
                    signed[0, source] += sign * pulse
                report[name] = _matrix_smoke_report(
                    anchor, _run_smoke_branch(env, original, point, source, signed, horizons, workspace))
        return report
    finally:
        if workspace:
            _restore_warp_workspace(env.batch, workspace)
        restore_snapshot(env, original)


def _repeat_within_budget(result, position_m, angle_rad):
    return (all(result["exact_start"]) and all(result["full_batch_common_state_exact"])
            and all(result["untouched_lanes_exact"] or [])
            and all(result["complete_without_terminal"]) and result["horizons"].keys() == {"1", "4", "8"}
            and all(max(row["object_position_error_m"]) <= position_m
                    and max(row["object_orientation_error_rad"]) <= angle_rad
                    and all(row["contact_regions_equal"]) for row in result["horizons"].values()))


@torch.no_grad()
def main():
    import argparse
    from hashlib import sha256
    import json
    from pathlib import Path

    from ..assets import load_object_asset
    from ..cube1_reward_ab import shared_starts
    from ..ppo_train import to_observation
    from ..reference.cube1 import load_cube1_reference
    from .config import PPO6000_SHA256, load_teacher, make_physical_env

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--library", type=Path, default=Path("data/hoi/processed/cube1_1085186d_000165_000543"))
    parser.add_argument("--teacher", type=Path, default=Path("models/bimanual_hoi_s0/cube1_v1d_seed49_update_006000.pt"))
    parser.add_argument("--frame", type=int, default=0)
    parser.add_argument("--prefix-steps", type=int, default=4)
    parser.add_argument("--repeat-position-m", type=float, default=2e-5)
    parser.add_argument("--repeat-angle-rad", type=float, default=2e-4)
    parser.add_argument("--restore-warp-workspace", action="store_true")
    parser.add_argument("--eager-physics", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.prefix_steps <= 100 or not 0 < args.repeat_position_m or not 0 < args.repeat_angle_rad:
        parser.error("Expected 1–100 prefix steps and positive same-action noise budgets")

    model = load_object_asset("cube1").load_model()
    reference, _ = load_cube1_reference(args.library, model)
    starts = shared_starts(args.library / "rsi_qualification.json", reference)
    env = make_physical_env(model, reference, starts, num_envs=4, device=args.device)
    if args.eager_physics and env.device.type == "cuda":
        env.batch.capture_physics = False
    teacher, _ = load_teacher(args.teacher, reference, env.device)
    teacher.eval()
    source, targets = [0], [1, 2]
    untouched_start = 118 if bool((env.starts == 118).any()) else int(env.starts[-1])
    obs = env.reset(frames=[args.frame] * 3 + [untouched_start])
    t0 = perf_counter()
    prefix_time = _probe_clock(env, torch.arange(env.num_envs, device=env.device))
    for _ in range(args.prefix_steps):
        proposal = teacher(to_observation(obs))
        proposal[1:3] = proposal[0]
        step = env.step(proposal, auto_reset=False)
        if bool(step.transition.done.any()):
            raise RuntimeError("The baseline prefix ended before its physical snapshot")
        obs = step.observation
    warmed = capture_snapshot(env)
    prefix_elapsed = warmed.fields["physics.time"] - prefix_time
    prefix_seconds = perf_counter() - t0
    old_equal = compare_snapshots(capture_snapshot(env, source), capture_snapshot(env, targets), expected_rows=[0, 0])
    point = capture_snapshot(env, source, include_contacts=True)

    # Freeze one command proposal sequence from the teacher before doing any
    # repeat or counterfactual. The untouched lane keeps its own proposals.
    planned = []
    t0 = perf_counter()
    for _ in range(8):
        proposal = teacher(to_observation(obs))
        planned.append(proposal)
        obs = env.step(proposal, auto_reset=False).observation
    plan_elapsed = _probe_clock(env, torch.arange(env.num_envs, device=env.device)) - warmed.fields["physics.time"]
    planning_seconds = perf_counter() - t0
    restore_snapshot(env, warmed)
    actions = torch.stack(planned)
    pulse = torch.zeros(ACTION_DIM, device=env.device)
    axis = int(actions[0, 0, :40].abs().argmin())
    pulse[axis] = .02
    report = smoke_snapshot_branching(env, actions, source, targets, pulse=pulse,
                                      restore_warp_workspace=args.restore_warp_workspace)
    same_ok = (all(report["anchor_full_batch_common_state_exact"]) and all(report["anchor_exact_start"])
               and all(report["anchor_complete_without_terminal"])
               and _repeat_within_budget(report["same_lane"], args.repeat_position_m, args.repeat_angle_rad))
    cross_ok = same_ok and _repeat_within_budget(report["cross_lane"], args.repeat_position_m, args.repeat_angle_rad)
    restored_ok = bool(compare_snapshots(warmed, capture_snapshot(env)).exact.all())
    scene_buffer = np.empty(mujoco.mj_sizeModel(model), dtype=np.uint8)
    mujoco.mj_saveModel(model, None, scene_buffer)
    report.update(
        status="PASS" if same_ok and restored_ok else "FAIL",
        cross_lane_qualified_for_fixture=cross_ok,
        final_batch_restored_exactly=restored_ok,
        device=str(env.device), backend=point.backend, gravity=point.fields["gravity"][0].tolist(),
        cuda_graph_physics=env.device.type == "cuda" and env.batch.capture_physics,
        teacher_sha256=PPO6000_SHA256, reference_sha256=reference.sha256,
        compiled_scene_sha256=sha256(scene_buffer).hexdigest(),
        source_frame=args.frame, start_reference_cursor=int(point.fields["progress.cursor"][0]),
        untouched_start_frame=untouched_start, pulse_axis=axis, pulse_amplitude=.02,
        repeat_budget=dict(object_position_m=args.repeat_position_m, object_orientation_rad=args.repeat_angle_rad),
        previous_matched_warm_lane_exact=old_equal.exact.tolist(),
        previous_matched_warm_lane_differences=[name for name, value in old_equal.fields.items() if not bool(value.all())],
        contact_points_at_source=(len(point._native_contacts.end[0]) if point._native_contacts is not None
                                  else len(point._warp_contacts["dist"])),
        prefix_cost=dict(attempted_intervals=args.prefix_steps * env.num_envs,
                         elapsed_seconds=prefix_elapsed.tolist(), wall_seconds=prefix_seconds),
        planning_cost=dict(attempted_intervals=8 * env.num_envs, elapsed_seconds=plan_elapsed.tolist(),
                           wall_seconds=planning_seconds),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(snapshot_payload(point), args.output.with_suffix(".snapshot.pt"))
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(args.output)
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
