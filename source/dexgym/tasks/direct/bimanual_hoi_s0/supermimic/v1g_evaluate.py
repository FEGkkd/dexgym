"""Independent actor-only V1-G acceptance on Native MuJoCo and MuJoCo Warp."""

import argparse
from copy import deepcopy
from dataclasses import asdict
from hashlib import file_digest
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from ..env import EnvConfig, TrackingEnv
from ..physics.contract import Layout
from ..physics.wrist_control import CONTROL_DT, SUBSTEPS
from ..ppo_evaluate import FULL_HORIZON, TARGETS, distribution, geometry_depth, physical_case
from .evaluate import write_json
from .online_observation import V1GActor, load_v1g_actor
from .remote_online import open_scene
from .v1g_contract import (
    ACTION_SCALES, CAMPAIGN_REWARDS, HISTORICAL_REWARDS, HISTORICAL_TERMINATION_CONFIG,
    R018_REWARD_CONFIG, REWARD_CONFIG, TERMINATION_CONFIG,
    action_scales_for_saved_contract,
)


BACKENDS = {"native": "Native MuJoCo", "warp": "MuJoCo Warp"}
NOMINAL_TRIALS = 5
PERTURBATION_TRIALS = 12
PERTURBATION_SEED = 20261206
CONTACTS_PER_WORLD = 1024
CONSTRAINTS_PER_WORLD = 1536
GRAVITY = (0., 0., -9.81)


def _selected_collider_count():
    # Key name kept for report compatibility; it checks the selected collision variant.
    from ..assets import load_remote_control_asset

    return load_remote_control_asset().collision_geom_count


def _sha(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


class _TrialAudit:
    """Count actual solver calls independently of the floating-point physics clock."""

    def __init__(self, reset):
        self.reset_batch = reset
        self.reset_calls = self.completed_resets = self.solver_substeps = 0

    def reset(self, *args, **kwargs):
        self.reset_calls += 1
        result = self.reset_batch(*args, **kwargs)
        self.completed_resets += 1
        return result

    def before_substep(self, tick):
        if tick != self.solver_substeps % SUBSTEPS:
            raise RuntimeError("Solver substep order is discontinuous")

    def after_substep(self, tick, **_):
        self.solver_substeps += 1


def _make_env(model, reference, starts, device, controls, *, reward_config, action_config):
    env = _tracking_env(model, reference, starts, device, controls, reward_config=reward_config,
                        action_config=action_config)
    if os.environ.get("DEXGYM_EVAL_ARM") == "1":
        # Policies trained with the real-arm wrist model are evaluated on it: arm on, sensing exact.
        from ..perception import Perception

        env.perception = Perception()
        env.perception.scale = 0.
        env.perception.arm_scale = 1.
    return env


def _tracking_env(model, reference, starts, device, controls, *, reward_config, action_config):
    return TrackingEnv(
        EnvConfig(num_envs=1, device=device, gravity=1., horizon=controls,
                  contacts_per_world=CONTACTS_PER_WORLD, constraints_per_world=CONSTRAINTS_PER_WORLD,
                  action=action_config, reward=reward_config, termination=TERMINATION_CONFIG),
        reference=reference, model=model, qualified_frames=starts,
    )


def _bind_actor(metadata, asset, reference, qualification):
    physical = metadata["physical_identity"]
    action_config = action_scales_for_saved_contract(physical.get("action"))
    saved_termination = physical.get("termination")
    if saved_termination not in (asdict(HISTORICAL_TERMINATION_CONFIG), asdict(TERMINATION_CONFIG)):
        raise ValueError("Unregistered V1-G Actor training termination contract")
    expected = dict(
        asset_id=asset.asset_id, scene_sha256=_sha(asset.scene_path), reference_sha256=reference.sha256,
        asset_manifest_sha256=_sha(asset.manifest_path), qualification_sha256=_sha(qualification),
        collision_geom_count=asset.collision_geom_count, reference_control_intervals=FULL_HORIZON,
        training_gravity=1., physical_horizon=FULL_HORIZON, control_substeps=SUBSTEPS,
        action=asdict(action_config), termination=saved_termination,
    )
    if asset.collision_geom_count not in (165, 1) or reference.control_intervals != FULL_HORIZON:
        raise ValueError("V1-G requires a pinned Remote Controller scene and the 1,232-control reference")
    differing = [key for key, value in expected.items() if physical.get(key) != value]
    if differing:
        hint = (" (set DEXGYM_REMOTE_COLLISION=convex165 or shell to match the Actor's training scene)"
                if "asset_id" in differing else "")
        raise ValueError(f"Actor does not match the V1-G physical evaluation contract: {differing}{hint}")
    return expected, _actor_reward(metadata["reward_config"]), action_config


def _actor_reward(saved):
    for config in (*CAMPAIGN_REWARDS.values(), R018_REWARD_CONFIG, *HISTORICAL_REWARDS):
        if saved == asdict(config):
            return config
    raise ValueError("Actor does not match a registered V1-G evaluation reward")


def _penetration_audit(trace, observed, *, native):
    # The contact reducer reports float32 max depth across all ten solved substeps in both backends.
    limit = TERMINATION_CONFIG
    depths = np.asarray(trace.get("penetration_m", np.empty((0, 3))), dtype=np.float32)
    substeps = trace.get("penetration_substep_m")
    source = "per-control maximum of all ten solved substeps"
    valid = (
        depths.shape == (observed, 3) and observed > 0
        and bool(np.isfinite(depths).all() and (depths >= 0).all())
    )
    if substeps is not None:
        source = "recorded solved substeps checked against the per-control maximum"
        valid = (valid and substeps.shape == (observed, SUBSTEPS, 3)
                 and bool(np.isfinite(substeps).all() and (substeps >= 0).all())
                 and np.array_equal(depths, substeps.max(axis=1)))
    elif native:
        valid = False
    if not valid:
        return {"source": source, "valid_evidence": False, "pass": False}
    depth = depths[:, 0]
    warning = depth > limit.warning_m
    persistent = depth > limit.persistent_m
    immediate = depth > limit.immediate_m
    longest = run = 0
    first_persistent = None
    for control, over in enumerate(persistent, 1):
        run = run + 1 if over else 0
        longest = max(run, longest)
        if run == limit.penetration_persistence_steps and first_persistent is None:
            first_persistent = control
    immediate_controls = np.flatnonzero(immediate) + 1
    return dict(
        source=source, valid_evidence=True,
        peak_by_contact_class_mm=dict(zip(("hand_object", "self", "cross_hand"),
                                          (1000. * depths.max(axis=0).astype(float)).tolist(), strict=True)),
        hand_object_controls_by_grade={
            "at_or_below_2_mm": int((~warning).sum()),
            "above_2_through_3_mm": int((warning & ~persistent).sum()),
            "above_3_through_5_mm": int((persistent & ~immediate).sum()),
            "above_5_mm": len(immediate_controls),
        },
        longest_run_above_3_mm=longest, first_persistent_stop_control=first_persistent,
        immediate_stop_controls=immediate_controls.tolist(),
    ) | {"pass": first_persistent is None and not len(immediate_controls)}


def _smoothness(trace, reference):
    if len(trace["frame_index"]) < 2:
        return {}

    def norm_stats(values, order):
        delta = np.diff(values, n=order, axis=0) / CONTROL_DT**order
        return distribution(np.linalg.norm(delta, axis=-1))

    def motion_stats(twist):
        linear, angular = twist[:, :3], twist[:, 3:]
        return dict(linear_speed_m_s=norm_stats(linear, 0), angular_speed_rad_s=norm_stats(angular, 0),
                    linear_acceleration_m_s2=norm_stats(linear, 1), angular_acceleration_rad_s2=norm_stats(angular, 1),
                    linear_jerk_m_s3=norm_stats(linear, 2), angular_jerk_rad_s3=norm_stats(angular, 2))

    actions = trace["bounded_action"]
    issued = trace["issued_finger_q"]
    return dict(
        sampled_at_hz=1. / CONTROL_DT,
        actual_object=motion_stats(trace["actual_object_twist"]),
        reference_object=motion_stats(reference.object_twist_ref[trace["frame_index"]]),
        bounded_actor_action_rate_per_s=norm_stats(actions, 1),
        bounded_actor_action_acceleration_per_s2=norm_stats(actions, 2),
        actual_wrist={side: motion_stats(trace["actual_wrist_twist"][:, index])
                      for index, side in enumerate(("left", "right"))},
        issued_finger_command_rate_rad_s=norm_stats(issued, 1),
        issued_finger_command_acceleration_rad_s2=norm_stats(issued, 2),
    )


def _json_safe(value):
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    return None if isinstance(value, float) and not np.isfinite(value) else value


def _score_trial(trace, report, reference, layout, audit, controls, initial_pose, *, native):
    observed = report["observed_control_intervals"]
    penetration = _penetration_audit(trace, observed, native=native)
    nonfinite = sum(int((~np.isfinite(value)).sum()) for value in trace.values() if value.dtype.kind in "fc")
    initial_expected = {
        "actual_finger_q": reference.q_ref[0], "actual_wrist_pose": reference.wrist_pose_ref[0],
        "actual_wrist_twist": reference.wrist_twist_ref[0], "actual_object_pose": initial_pose,
        "actual_object_twist": reference.object_twist_ref[0],
    }
    checks = dict(
        exact_control_count_and_end=(
            report["complete"] and observed == controls
            and np.array_equal(trace["frame_index"], np.arange(controls + 1))
            and (controls != reference.control_intervals or bool(trace["reference_end"][-1]))
        ),
        exact_solver_substeps=audit.solver_substeps == controls * SUBSTEPS,
        initialized_at_frame_zero=bool(
            np.isclose(trace["physical_time_s"][0], 0., rtol=0., atol=1e-8)
            and all(np.allclose(trace[key][0], expected, rtol=0., atol=2e-6)
                    for key, expected in initial_expected.items())
        ),
        normal_gravity_from_initial_state=bool(
            float(trace["gravity_g"]) == 1.
            and np.allclose(trace["gravity_vector_m_s2"], GRAVITY, rtol=0., atol=1e-6)
        ),
        compiled_object_has_165_colliders=len(layout.object_geom_ids) == (
            1 if reference.object_asset_id == "cube1" else _selected_collider_count()),
        continuous_clock=(
            report["clock_discontinuities"] == 0 and report["measured_clock_max_error_s"] is not None
            and report["measured_clock_max_error_s"] <= .01
        ),
        no_mid_episode_resets=audit.reset_calls == audit.completed_resets == 1 and report["mid_episode_resets"] == 0,
        no_drops=report["unexpected_drops"] == 0,
        all_finite=nonfinite == 0 and not report["numerical_failure"],
        no_overflow=not bool(np.any(trace.get("overflow", False))),
        graded_penetration=penetration["pass"],
        tracking_precision=report["tracking_gate_pass"],
    )
    return dict(gates=checks, evaluation_termination=asdict(TERMINATION_CONFIG), graded_penetration=penetration, nonfinite_trace_values=nonfinite,
                measured_smoothness=_smoothness(trace, reference)) | {"pass": all(checks.values())}


def _attempt(model, reference, starts, actor, device, controls, destination, initial_pose=None, *,
             reward_config=REWARD_CONFIG, action_config=ACTION_SCALES):
    audit, trace, report = None, None, None
    native = torch.device(device).type == "cpu"
    try:
        if not native and not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable for MuJoCo Warp")
        actor.to(device).eval()
        env = _make_env(model, reference, starts, device, controls, reward_config=reward_config,
                        action_config=action_config)
        audit = _TrialAudit(env.batch.reset)
        env.batch.reset = audit.reset
        env.batch._wrench_substep_observer = audit
        try:
            def policy(observation):
                return actor.simulation_action(observation["policy"])

            trace, report, _ = physical_case(env, 0, controls, policy, initial_object_pose=initial_pose,
                                             record_reward_terms=True)
        finally:
            env.batch.reset = audit.reset_batch
            env.batch._wrench_substep_observer = None
        target_pose = reference.object_pose_ref[0] if initial_pose is None else initial_pose
        report.update(_score_trial(trace, report, reference, env.batch.layout, audit, controls,
                                   target_pose, native=native))
    except (RuntimeError, ValueError, FloatingPointError, ImportError) as error:
        if report is None:
            report = dict(start_frame=0, planned_control_intervals=controls, complete=False,
                          observed_control_intervals=0, failure=None)
        report["evaluation_error"] = {"type": type(error).__name__, "message": str(error)}
        report["pass"] = False
    report.update(solver_substeps_measured=audit.solver_substeps if audit else 0,
                  reset_calls_measured=audit.reset_calls if audit else 0,
                  initialized=audit is not None and audit.completed_resets == 1)
    if trace is not None:
        np.savez_compressed(destination, **trace)
        report.update(trace_file=destination.name, trace_sha256=_sha(destination))
    return _json_safe(report)


def _cohort(scene):
    """Precommit to 12 distinct legal poses without consulting actor output."""
    rng = np.random.default_rng(PERTURBATION_SEED)
    nominal = scene.reference.object_pose_ref[0]
    chosen = []
    for candidate in range(1000):
        direction, axis = rng.normal(size=(2, 3))
        offset = direction / np.linalg.norm(direction) * rng.uniform(.0005, .002)
        rotvec_deg = axis / np.linalg.norm(axis) * rng.uniform(.25, 1.5)
        pose = nominal.copy()
        pose[:3] += offset
        pose[3:] = (Rotation.from_rotvec(np.deg2rad(rotvec_deg)) * Rotation.from_quat(nominal[3:])).as_quat()
        depth = geometry_depth(scene, 0, pose)
        if np.isfinite(depth) and depth <= .002:
            chosen.append(dict(candidate_index=candidate, translation_world_m=offset.tolist(),
                               rotation_vector_world_deg=rotvec_deg.tolist(), initial_pose_xyzw=pose.tolist(),
                               native_initial_depth_mm=1000. * depth))
            if len(chosen) == PERTURBATION_TRIALS:
                break
    return chosen


def evaluate_native_actor(asset, model, reference, starts, actor, output, *, limit=FULL_HORIZON,
                          reward_config=REWARD_CONFIG, action_config=ACTION_SCALES):
    """Run one same-policy Native rollout at a training milestone."""
    if not isinstance(actor, V1GActor) or not 1 <= limit <= max(FULL_HORIZON, reference.control_intervals):
        raise ValueError("Expected a V1-G actor and a valid milestone control count")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    frozen = deepcopy(actor).cpu().eval()
    result = _attempt(model, reference, starts, frozen, "cpu", limit, output / "native_full_actor.npz",
                      reward_config=reward_config, action_config=action_config)
    write_json(output / "evaluation.json", dict(backend=BACKENDS["native"], gravity_g=1.,
                                               asset_id=asset.asset_id, reference_sha256=reference.sha256,
                                               formal_acceptance=False, full=result))
    return result


def evaluate(args):
    actor, metadata = load_v1g_actor(args.actor)
    asset, model, reference, starts = open_scene(args.reference, args.qualification)
    physical, reward_config, action_config = _bind_actor(metadata, asset, reference, args.qualification)
    if 0 not in starts:
        raise ValueError("The exact first frame must be in the qualified reset set")
    layout = Layout(model, object_asset=asset)
    scene = SimpleNamespace(model=model, reference=reference, batch=SimpleNamespace(layout=layout))
    nominal_depth = geometry_depth(scene, 0, reference.object_pose_ref[0])
    if not np.isfinite(nominal_depth) or nominal_depth > .002:
        raise ValueError("The pinned first frame does not pass the physical initialization check")
    args.output.mkdir(parents=True, exist_ok=True)
    if any(args.output.iterdir()):
        raise FileExistsError(f"Use an empty evaluation folder: {args.output}")

    backends = tuple(BACKENDS) if args.backend == "both" else (args.backend,)
    is_smoke = args.smoke_controls is not None
    controls = args.smoke_controls if is_smoke else FULL_HORIZON
    repeats = 1 if is_smoke else NOMINAL_TRIALS
    cohort = [] if is_smoke else _cohort(scene)
    record = dict(
        protocol="implementation_smoke" if is_smoke else "frame_zero_acceptance",
        status="IN_PROGRESS", actor_file=args.actor.name, actor_sha256=_sha(args.actor),
        task_version=metadata["task_version"], task_fingerprint=metadata["task_fingerprint"],
        actor_architecture=metadata["actor_architecture"], iteration=metadata["iteration"],
        training_smoke_actor=metadata["training_smoke"],
        evaluation_termination=asdict(TERMINATION_CONFIG),
        physical_identity=physical, wrist_residual_weight=reward_config.wrist_residual_weight, gravity_g=1.,
        initial_native_geometry_depth_mm=1000. * nominal_depth,
        controls_per_trial=controls, tracking_thresholds=TARGETS, nominal_trials_per_backend=repeats,
        nominal={}, perturbations=dict(seed=PERTURBATION_SEED, planned_poses=0 if is_smoke else PERTURBATION_TRIALS,
                                        initial_poses=cohort, by_backend={}),
    )
    receipt = args.output / "acceptance.json"
    write_json(receipt, record)
    devices = {"native": "cpu", "warp": args.warp_device}
    for backend in backends:
        trials = record["nominal"][backend] = []
        for trial in range(1, repeats + 1):
            path = args.output / f"{backend}_nominal_{trial:02d}.npz"
            result = _attempt(model, reference, starts, actor, devices[backend], controls, path,
                              reward_config=reward_config, action_config=action_config)
            trials.append({"trial": trial, **result})
            write_json(receipt, record)
    record["nominal_totals"] = {key: dict(planned=repeats, attempted=len(rows),
                                         passed=sum(row["pass"] for row in rows))
                                for key, rows in record["nominal"].items()}
    write_json(receipt, record)
    perturbed_report = record["perturbations"]
    if not is_smoke:
        for backend in backends:
            perturbed = perturbed_report["by_backend"][backend] = []
            for trial, case in enumerate(cohort, 1):
                path = args.output / f"{backend}_perturbation_{trial:02d}.npz"
                result = _attempt(model, reference, starts, actor, devices[backend], controls, path,
                                  initial_pose=np.asarray(case["initial_pose_xyzw"]),
                                  reward_config=reward_config, action_config=action_config)
                perturbed.append({"trial": trial, "candidate_index": case["candidate_index"], **result})
                write_json(receipt, record)
    perturbed_report["totals"] = {
        key: dict(planned=PERTURBATION_TRIALS, attempted=len(rows), initialized=sum(row["initialized"] for row in rows),
                  passed=sum(row["pass"] for row in rows))
        for key, rows in perturbed_report["by_backend"].items()
    }
    nominal_pass = all(len(rows) == repeats and all(row["pass"] for row in rows)
                       for rows in record["nominal"].values())
    perturbed_report["executed_all"] = not is_smoke and all(
        perturbed_report["totals"][key]["initialized"] == PERTURBATION_TRIALS for key in backends
    )
    if is_smoke:
        status = "SMOKE"
    elif not nominal_pass or not perturbed_report["executed_all"]:
        status = "FAIL"
    elif metadata["training_smoke"]:
        status = "INELIGIBLE_TRAINING_SMOKE"
    else:
        status = "PASS" if args.backend == "both" else "SINGLE_BACKEND_PASS"
    record.update(status=status, formal_acceptance=status == "PASS")
    if is_smoke:
        record["implementation_smoke_pass"] = all(
            trial["complete"] and "evaluation_error" not in trial
            and all(value for name, value in trial["gates"].items() if name != "tracking_precision")
            for rows in record["nominal"].values() for trial in rows
        )
    write_json(receipt, record)
    return record


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("actor", "reference", "qualification", "output"):
        cli.add_argument(f"--{key}", type=Path, required=True)
    cli.add_argument("--backend", choices=(*BACKENDS, "both"), default="both")
    cli.add_argument("--warp-device", default="cuda:0")
    cli.add_argument("--smoke-controls", type=int, help="Run one shortened physical trial per selected backend")
    args = cli.parse_args()
    if args.smoke_controls is not None and not 1 <= args.smoke_controls < FULL_HORIZON:
        cli.error(f"--smoke-controls must be between 1 and {FULL_HORIZON - 1}")
    device = torch.device(args.warp_device)
    if device.type != "cuda" or device.index is None:
        cli.error("--warp-device must identify a CUDA device by index")
    torch.set_num_threads(1)
    report = evaluate(args)
    print(json.dumps({key: report[key] for key in ("status", "formal_acceptance", "nominal_totals")}, allow_nan=False))
    if report["status"] == "SMOKE":
        return 0 if report["implementation_smoke_pass"] else 2
    return 0 if report["status"] in ("PASS", "SINGLE_BACKEND_PASS") else 2


if __name__ == "__main__":
    raise SystemExit(main())
