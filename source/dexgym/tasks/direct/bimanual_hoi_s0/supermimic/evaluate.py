"""Native MuJoCo evaluation using the published V1-D protocol."""

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch

from ..mdp import CONTACT_MAX_DISTANCE_M, CONTACT_MIN_REGION_LOAD_N, TerminationConfig
from ..physics.contract import HAND_REGIONS, SUBSTEPS
from ..ppo_evaluate import compare_traces, distribution, kinematic_trace, legal_perturbations, physical_case
from .config import make_physical_env


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                         encoding="utf-8")
    temporary.replace(path)


class NativeContacts:
    """Read normal loads and moment arms from the same solved substeps."""

    def __init__(self, environment):
        self.physics = environment.batch.physics
        self.layout = self.physics.layout
        self.center_id = self.layout.object_body_id
        self.object_geom_names = {
            geom: environment.model.geom(geom).name for geom in self.layout.object_geom_ids
        }
        self.original_contacts = self.physics._read_contacts_backend
        self.original_step = environment.batch.step
        self.pending = []
        self.loads = []
        self.moments = []
        self.physics._read_contacts_backend = self.read
        environment.batch.step = self.step

    def read(self):
        results = self.original_contacts()
        center = self.physics.data[0].xipos[self.center_id]
        loads = np.zeros((2, len(HAND_REGIONS)))
        moments = np.zeros((2, 3))
        for hit in results[0]:
            if hit.hand_side is None or hit.object_geom is None or hit.distance > CONTACT_MAX_DISTANCE_M:
                continue
            normal_force = hit.normal_force
            if normal_force is None or normal_force <= 0:
                continue
            side = hit.hand_side
            # The contact-frame force points from geom[0] onto geom[1].
            sign = 1 if hit.geom[1] == self.object_geom_names[hit.object_geom] else -1
            force = sign * (normal_force * np.asarray(hit.normal) + np.asarray(hit.tangential_force))
            loads[side, hit.hand_region] += normal_force
            moments[side] += np.cross(np.asarray(hit.position) - center, force)
        self.pending.append((loads, moments))
        return results

    def step(self, command):
        self.pending.clear()
        result = self.original_step(command)
        if len(self.pending) != SUBSTEPS + 1:
            raise RuntimeError("Native recorder missed a solver substep")
        # The last reading is the endpoint forward pass.
        loads, moments = zip(*self.pending[:SUBSTEPS], strict=True)
        self.loads.append(loads)
        self.moments.append(moments)
        return result


def physical_quality(trace, report, reference):
    if not report["observed_control_intervals"] or report["numerical_failure"]:
        return {}
    load = trace["contact_region_load_n"]
    moment = trace["contact_hand_moment_nm"]
    active = (load > CONTACT_MIN_REGION_LOAD_N).any(-1)
    if not np.allclose((load > CONTACT_MIN_REGION_LOAD_N).mean(1), trace["contact_fraction"], rtol=0, atol=3e-8):
        raise ValueError("500 Hz contact counts do not agree with the physical observation")
    indices = trace["frame_index"]
    dt = .02
    substep_dt = dt / SUBSTEPS
    omega = reference.object_twist_ref[indices[1:], 3:]
    axis = omega / np.maximum(np.linalg.norm(omega, axis=-1, keepdims=True), 1e-9)
    projected = np.einsum("tshi,ti->tsh", moment, axis)
    actual = trace["actual_object_twist"]
    actions = trace["bounded_action"]
    rotation = report["observed_time_metrics"]["object"]
    source_rotation = rotation["target_cumulative_rotation_deg"]

    def motion_norm(values, order=1):
        changes = np.diff(values, n=order, axis=0) / dt**order
        return distribution(np.linalg.norm(changes, axis=-1))

    return dict(
        physical_substeps=int(len(load) * SUBSTEPS),
        left_loaded_contact_ratio=float(active[..., 0].mean()),
        right_loaded_contact_ratio=float(active[..., 1].mean()),
        both_loaded_contact_ratio=float(active.all(-1).mean()),
        contact_force_n=distribution(load.sum(-1)),
        projected_net_moment_nms=(projected.sum(axis=(0, 1)) * substep_dt).tolist(),
        projected_absolute_moment_nms=(np.abs(projected).sum(axis=(0, 1)) * substep_dt).tolist(),
        object_cumulative_rotation_deg=rotation["cumulative_rotation_deg"],
        reference_cumulative_rotation_deg=source_rotation,
        excess_rotation_ratio=rotation["cumulative_rotation_deg"] / source_rotation - 1 if source_rotation else None,
        linear_speed_m_s=distribution(np.linalg.norm(actual[:, :3], axis=-1)),
        angular_speed_rad_s=distribution(np.linalg.norm(actual[:, 3:], axis=-1)),
        linear_acceleration_m_s2=motion_norm(actual[:, :3]),
        angular_acceleration_rad_s2=motion_norm(actual[:, 3:]),
        action_rate_s_inverse=motion_norm(actions),
        action_acceleration_s_inverse2=motion_norm(actions, 2),
        raw_saturation_fraction=float((np.abs(trace["sampled_action"]) >= .999).mean()),
        bounded_saturation_fraction=float((np.abs(actions) >= .999).mean()),
    )


def native_case(asset, reference, starts, actor, reward_config, frame, horizon, *, ablation=None,
                initial_object_pose=None, contact_substeps=False, termination_config=TerminationConfig()):
    env = make_physical_env(asset.load_model(), reference, starts, num_envs=1,
                            device="cpu", reward_config=reward_config, horizon=horizon,
                            termination_config=termination_config)
    instrumentation = NativeContacts(env) if contact_substeps else None
    trace, report, _ = physical_case(env, frame, horizon, actor, ablation=ablation,
                                     initial_object_pose=initial_object_pose)
    if instrumentation is not None and len(instrumentation.loads):
        trace["contact_region_load_n"] = np.asarray(instrumentation.loads)
        trace["contact_hand_moment_nm"] = np.asarray(instrumentation.moments)
        report["physical_quality"] = physical_quality(trace, report, reference)
    if "reward" in trace:
        report["reward_mean"] = float(np.mean(trace["reward"]))
    return trace, report


def evaluate_actor(asset, reference, starts, actor, reward_config, output, *, diagnostics=True,
                   baseline_dir=None, termination_config=TerminationConfig()):
    """Evaluate a frozen actor on the fixed full/1s/3s Native suite."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    policy = copy.deepcopy(actor).cpu().eval()
    horizon = reference.control_intervals
    trace, full = native_case(asset, reference, starts, policy, reward_config, 0, horizon,
                              contact_substeps=True, termination_config=termination_config)
    np.savez_compressed(output / "native_full_actor.npz", **trace)
    windows = {}
    for horizon in (50, 150):
        eligible = starts[starts + horizon < reference.num_states]
        fixed = eligible[np.linspace(0, len(eligible) - 1, 6, dtype=int)]
        cases = []
        for frame in fixed:
            abbreviated, result = native_case(asset, reference, starts, policy, reward_config, int(frame), horizon,
                                               termination_config=termination_config)
            np.savez_compressed(output / f"native_{horizon:03d}_{frame:04d}.npz", **abbreviated)
            cases.append(result)
        windows[str(horizon)] = dict(
            complete=sum(case["complete"] for case in cases),
            precision_pass=sum(case["tracking_gate_pass"] for case in cases),
            count=len(cases), cases=cases,
        )
    report = dict(backend="Native MuJoCo", gravity_g=1., reference_sha256=reference.sha256,
                  full=full, windows=windows)
    if baseline_dir is not None:
        baseline_dir = Path(baseline_dir)
        baseline = json.loads((baseline_dir / "native_replay.json").read_text(encoding="utf-8"))
        baseline_full = baseline["full_reference"]["ppo"]
        with np.load(baseline_dir / "native_full_ppo.npz", allow_pickle=False) as baseline_trace:
            report["matched_ppo6000"] = compare_traces(baseline_trace, trace, baseline_full, full)
        baseline_metrics = baseline_full.get("observed_time_metrics") or {}
        candidate_metrics = full.get("observed_time_metrics") or {}
        metrics = ("bounded_action_saturation", "max_penetration_mm", "positive_peak_normal_force_n")
        report["physical_quality_comparison"] = {
            "ppo6000": {name: baseline_metrics.get(name) for name in metrics},
            "candidate": {name: candidate_metrics.get(name) for name in metrics},
        }
    if diagnostics:
        env = make_physical_env(asset.load_model(), reference, starts, num_envs=1, device="cpu",
                                reward_config=reward_config, horizon=150, termination_config=termination_config)
        object_poses, perturbations = legal_perturbations(env, 0)
        cases = {}
        for name, object_pose in object_poses.items():
            raw, trial = native_case(asset, reference, starts, policy, reward_config, 0, 150,
                                     initial_object_pose=object_pose, termination_config=termination_config)
            np.savez_compressed(output / f"perturb_{name}.npz", **raw)
            cases[name] = trial
        report["perturbations"] = dict(geometry=perturbations, cases=cases)
        report["dependency"] = {}
        for name, group in (("wrist", slice(40, 52)), ("fingers", slice(0, 40)),
                            ("left", [*range(20), *range(40, 43), *range(46, 49)]),
                            ("right", [*range(20, 40), *range(43, 46), *range(49, 52)])):
            def ablated(obs):
                action = policy(obs).clone()
                action[:, group] = 0
                return action

            raw, trial = native_case(asset, reference, starts, ablated, reward_config, 0, 150,
                                     termination_config=termination_config)
            report["dependency"][name] = trial
            np.savez_compressed(output / f"ablate_{name}.npz", **raw)
    write_json(output / "evaluation.json", report)
    return report


def render_comparison(library, evaluation, baseline):
    """Render the saved physical execution traces next to the kinematic target."""
    from tempfile import TemporaryDirectory

    from ..assets import load_object_asset
    from ..ppo_render import MovieRenderer, stack
    from ..reference.cube1 import load_cube1_reference

    model = load_object_asset("cube1").load_model()
    ref, _ = load_cube1_reference(library, model)
    reference = kinematic_trace(ref, 0, ref.control_intervals)
    output = evaluation / "reference_ppo6000_supermimic.mp4"
    renderer = MovieRenderer(model, np.median(reference["actual_object_pose"][:, :3], axis=0))
    try:
        with TemporaryDirectory(dir=evaluation) as directory, np.load(
                baseline / "native_full_ppo.npz", allow_pickle=False) as teacher, np.load(
                evaluation / "native_full_actor.npz", allow_pickle=False) as candidate:
            paths = []
            for name, label, trace in (("reference", "Cube1 kinematic target", reference),
                                       ("ppo6000", "PPO6000 1g physical", teacher),
                                       ("supermimic", "V1-E 1g physical", candidate)):
                path = Path(directory) / f"{name}.mp4"
                renderer.render(trace, path, label)
                paths.append(path)
            stack(paths, output, "Cube1 reference and physical policies")
    finally:
        renderer.close()
    return output


if __name__ == "__main__":
    options = argparse.ArgumentParser(description=render_comparison.__doc__)
    for name in ("library", "evaluation", "baseline"):
        options.add_argument("--" + name, type=Path, required=True)
    arguments = options.parse_args()
    render_comparison(arguments.library, arguments.evaluation, arguments.baseline)
