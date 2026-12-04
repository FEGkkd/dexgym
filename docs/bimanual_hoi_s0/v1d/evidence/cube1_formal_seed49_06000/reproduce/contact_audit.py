"""Audit the hand contact and geometry of the fixed Cube1 physical replay."""
import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from dexgym.tasks.direct.bimanual_hoi_s0.assets import load_object_asset
from dexgym.tasks.direct.bimanual_hoi_s0.cube1_formal import reward_settings
from dexgym.tasks.direct.bimanual_hoi_s0.cube1_reward_ab import shared_starts
from dexgym.tasks.direct.bimanual_hoi_s0.cube1_tracking import make_env
from dexgym.tasks.direct.bimanual_hoi_s0.mdp import CONTACT_MAX_DISTANCE_M, CONTACT_MIN_REGION_LOAD_N
from dexgym.tasks.direct.bimanual_hoi_s0.physics.contract import SUBSTEPS, SIDES, HAND_REGIONS
from dexgym.tasks.direct.bimanual_hoi_s0.ppo_evaluate import physical_case
from dexgym.tasks.direct.bimanual_hoi_s0.ppo_train import load_checkpoint_models
from dexgym.tasks.direct.bimanual_hoi_s0.reference.cube1 import BOX_HALF_SIZE, load_cube1_reference


def geometry(model, layout, fingers, wrists, objects):
    data = mujoco.MjData(model)
    cube = layout.object_geom_id
    enabled = (model.geom_contype & model.geom_conaffinity[cube]) | (model.geom_conaffinity & model.geom_contype[cube])
    geoms = np.flatnonzero((layout.hand_side >= 0) & (enabled != 0))
    if set(layout.hand_side[geoms]) != {0, 1}:
        raise ValueError("Both named hands must have enabled Cube1 collision pairs")
    nearest = np.full((len(fingers), 2, len(HAND_REGIONS)), .15)
    for i, (q, wrist, obj) in enumerate(zip(fingers, wrists, objects, strict=True)):
        data.qpos[layout.finger_qpos] = q
        data.qpos[layout.wrist_qpos] = wrist[:, [0, 1, 2, 6, 3, 4, 5]]
        data.qpos[layout.object_qpos] = obj[[0, 1, 2, 6, 3, 4, 5]]
        mujoco.mj_fwdPosition(model, data)
        for g in geoms:
            distance = mujoco.mj_geomDistance(model, data, int(g), cube, .15, None)
            side, region = layout.hand_side[g], layout.hand_region[g]
            nearest[i, side, region] = min(nearest[i, side, region], distance)
    return nearest * 1000


def fingertips_to_box(hands, poses):
    delta = hands[:, :, 4::4] - poses[:, None, None, :3]
    local = np.einsum("tji,thfj->thfi", Rotation.from_quat(poses[:, 3:]).as_matrix(), delta)
    gap = np.abs(local) - BOX_HALF_SIZE
    return (np.linalg.norm(np.maximum(gap, 0), axis=-1) + np.minimum(gap.max(axis=-1), 0)) * 1000


def instrument(env):
    """Read real normal loads and point moment arms on the solved Cube1."""
    physics = env.batch.physics
    model = env.model
    layout = physics.layout
    cube = model.geom(layout.object_geom_id).name
    original_contacts = physics._read_contacts_backend
    original_step = env.batch.step
    pending, loads, wrench = [], [], []

    def read_contacts():
        contacts = original_contacts()
        center = physics.data[0].xipos[layout.object_body_id]
        region_load = np.zeros((2, len(HAND_REGIONS)))
        moments = np.zeros((2, 3))
        for hit in contacts[0]:
            if hit.hand_side is None or hit.object_geom is None or hit.distance > CONTACT_MAX_DISTANCE_M:
                continue
            if hit.normal_force is None or hit.normal_force <= 0:
                continue
            sign = 1 if hit.geom[1] == cube else -1
            force = sign * (hit.normal_force * np.asarray(hit.normal) + np.asarray(hit.tangential_force))
            region_load[hit.hand_side, hit.hand_region] += hit.normal_force
            moments[hit.hand_side] += np.cross(np.asarray(hit.position) - center, force)
        pending.append((region_load, moments))
        return contacts

    def step(command):
        pending.clear()
        result = original_step(command)
        if len(pending) != SUBSTEPS + 1:
            raise RuntimeError("Unexpected native contact polling cadence")
        # The last observation is a forward-solve at the endpoint, without another physics step.
        load_steps, moment_steps = zip(*pending[:SUBSTEPS], strict=True)
        loads.append(load_steps)
        wrench.append(moment_steps)
        return result

    physics._read_contacts_backend = read_contacts
    env.batch.step = step
    return loads, wrench


def longest_run(mask):
    edges = np.diff(np.r_[False, mask, False].astype(int))
    starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    if not len(starts):
        return None
    index = int(np.argmax(ends - starts))
    return int(starts[index]), int(ends[index])


def segment_summary(select, active, clearance, load, direction):
    count = int(select.sum())
    if count == 0:
        return None
    substep_active = active[select]
    seen = substep_active.any(axis=1)
    return dict(
        observed_control_intervals=count, observed_physics_substeps=count * SUBSTEPS,
        control_step_contact=seen.sum(axis=0).tolist(),
        physics_substep_contact=substep_active.sum(axis=(0, 1)).tolist(),
        both_same_physics_substep=int(substep_active.all(axis=-1).sum()),
        left_only_control_steps=int((seen[:, 0] & ~seen[:, 1]).sum()),
        right_only_control_steps=int((~seen[:, 0] & seen[:, 1]).sum()),
        neither_control_steps=int((~seen.any(axis=1)).sum()),
        reference_within_2mm=(clearance["reference"][select] <= 2.).sum(axis=0).tolist(),
        reference_within_5mm=(clearance["reference"][select] <= 5.).sum(axis=0).tolist(),
        median_gap_mm={k: np.median(value[select], axis=0).tolist() for k, value in clearance.items()},
        median_peak_normal_load_n=np.median(load[select].sum(axis=-1).max(axis=1), axis=0).tolist(),
        absolute_projected_moment_nm_s=(np.abs(direction[select]).sum(axis=(0, 1)) * .002).tolist(),
        forward_projected_moment_nm_s=(np.maximum(direction[select], 0).sum(axis=(0, 1)) * .002).tolist(),
    )


def audit(library, qualification, checkpoint, directory):
    report = json.loads((directory / "review.json").read_text())
    asset = load_object_asset("cube1")
    model = asset.load_model()
    reference, _ = load_cube1_reference(library, model)
    starts = shared_starts(qualification, reference)
    env = make_env(model, reference, starts, 1, 1., device="cpu", reward_config=reward_settings(report["reward"]))
    if env.config.horizon != reference.control_intervals:
        import torch
        with torch.inference_mode():
            env.set_curriculum(reference.control_intervals, 1.)
    actor, _, payload = load_checkpoint_models(checkpoint, "cpu")
    if payload["update"] != report["update"] or payload["reference_sha256"] != reference.sha256:
        raise ValueError("Replay checkpoint and reference identity differ")
    loads, moments = instrument(env)
    trace, replay_info, _ = physical_case(env, 0, reference.control_intervals, actor)
    with np.load(directory / "native_full_ppo.npz", allow_pickle=False) as original:
        for field in ("frame_index", "actual_object_pose", "actual_wrist_pose", "actual_finger_q", "contact_fraction"):
            if not np.array_equal(trace[field], original[field]):
                raise ValueError(f"Measured replay failed to reproduce {field}")
    if replay_info["numerical_failure"] or replay_info["mid_episode_resets"]:
        raise RuntimeError("The physical trace has solver errors or resets")
    region_load = np.asarray(loads)
    active_regions = region_load > CONTACT_MIN_REGION_LOAD_N
    np.testing.assert_allclose(active_regions.mean(axis=1), trace["contact_fraction"], rtol=0, atol=3e-8)
    active = active_regions.any(axis=-1)
    ids = trace["frame_index"][1:]
    times = reference.timestamps[ids]
    real_hand = (trace["actual_finger_q"][1:], trace["actual_wrist_pose"][1:])
    ref_hand = (reference.q_ref[ids], reference.wrist_pose_ref[ids])
    real_cube, ref_cube = trace["actual_object_pose"][1:], reference.object_pose_ref[ids]
    configs = {
        "reference": (*ref_hand, ref_cube),
        "physical": (*real_hand, real_cube),
        "reference_hand_physical_cube": (*ref_hand, real_cube),
        "physical_hand_reference_cube": (*real_hand, ref_cube),
    }
    regional_gaps = {k: geometry(model, env.batch.layout, *x) for k, x in configs.items()}
    gaps = {k: v.min(axis=-1) for k, v in regional_gaps.items()}
    human = fingertips_to_box(reference.hand_points_human[ids], ref_cube)
    spin = reference.object_twist_ref[ids, 3:]
    spin_axis = spin / np.maximum(np.linalg.norm(spin, axis=-1, keepdims=True), 1e-9)
    torque_projection = np.einsum("tshi,ti->tsh", np.asarray(moments), spin_axis)
    selectors = dict(all=np.ones(len(ids), bool), seconds_2_to_7=(times > 2) & (times <= 7),
                     last_one_second=times > times[-1] - 1)
    sections = {k: segment_summary(v, active, gaps, region_load, torque_projection) for k, v in selectors.items()}
    right_away = ~active[:, :, 1].any(axis=1)
    paired = {
        "right_inactive_control_steps": int(right_away.sum()),
        "right_reference_within_2mm_in_inactive_steps": int((right_away & (gaps["reference"][:, 1] <= 2.)).sum()),
        "right_reference_within_5mm_in_inactive_steps": int((right_away & (gaps["reference"][:, 1] <= 5.)).sum()),
        "right_inactive_median_gap_mm": {k: float(np.median(v[right_away, 1])) for k, v in gaps.items()} if right_away.any() else None,
        "human_estimated_fingertip_to_box_median_mm": np.median(human.min(axis=-1), axis=0).tolist(),
    }
    longest = longest_run(right_away)
    if longest:
        begin, end = longest
        paired["right_longest_inactive_seconds"] = (end - begin) * .02
        paired["right_longest_inactive_frame_ids"] = [int(ids[begin]), int(ids[end - 1])]
    result = dict(update=report["update"], sides=SIDES, hand_regions=HAND_REGIONS, gravity_g=1.,
                  contact_criteria=dict(max_distance_m=CONTACT_MAX_DISTANCE_M, min_region_load_n=CONTACT_MIN_REGION_LOAD_N),
                  sections=sections, paired_geometry=paired, deterministic_replay_verified=True,
                  projected_moment="Impulse from point-force moment arms projected onto the reference spin axis")
    np.savez_compressed(directory / "contact_audit.npz", frame_index=ids, timestamps=times, regional_normal_load_n=region_load,
                        regional_loaded_contact=active_regions, torque_projection_nm=torque_projection,
                        human_fingertip_sdf_mm=human, **{f"{k}_regional_gap_mm": v for k, v in regional_gaps.items()})
    (directory / "contact_audit.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("library", "qualification", "checkpoint", "directory"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    audit(args.library, args.qualification, args.checkpoint, args.directory)
