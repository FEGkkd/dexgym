"""Backend parity, indexed reset and deterministic batched smoke checks."""

from dataclasses import fields
import os
import subprocess
from time import perf_counter

import numpy as np

from .criteria import CONTROL_DT, DT, LIMITS, SUBSTEPS, result
from .runtime_checks import pose_error


def gpu_allocated_mib():
    try:
        completed = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,used_gpu_memory", "--format=csv,noheader,nounits"],
            check=True, capture_output=True, text=True, timeout=5,
        )
        values = []
        for line in completed.stdout.splitlines():
            pid, memory = (chunk.strip() for chunk in line.split(","))
            if pid == str(os.getpid()):
                values.append(int(memory))
        return sum(values) if values else None
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def _delta(a, b):
    return float(np.max(np.abs(a - b)))


def _max_state_delta(a, b, ids):
    measured = {
        field.name: _delta(getattr(a, field.name)[ids], getattr(b, field.name)[ids])
        for field in fields(a)
        if isinstance(getattr(a, field.name), np.ndarray)
        and getattr(a, field.name).shape[0] == len(a.time)
    } if len(ids) else {}
    return max(measured.values(), default=0.), measured


def reset_and_smoke(physics, *, cycles, warp=False):
    from ..physics import InitialState

    limits = LIMITS["A12"]
    physics.reset()
    original = physics.read_state()
    ids = np.arange(physics.num_envs)
    wrist = original.wrist_pose.copy()
    wrist[:, :, 2] += ids[:, None] * 0.0005
    wrist[:, :, 0] += ((ids % 8) - 3)[:, None] * 0.0005
    fingers = original.finger_q.copy()
    fingers[ids, ids % 40] = 0.025 + ids * 0.0002
    physics.set_finger_targets(fingers)
    physics.set_wrist_targets(wrist)
    advanced = physics.step_control()
    subset = ids[::3]
    remainder = np.setdiff1d(ids, subset)
    cube_pose = original.cube_pose[subset].copy()
    cube_pose[:, 2] += 0.015
    cube_twist = np.tile(np.array([0.03, -0.01, 0.02, 0., 0., 0.]), (len(subset), 1))
    desired_wrist = original.wrist_pose[subset].copy()
    desired_wrist[:, 1, 1] += 0.003
    desired_fingers = original.finger_q[subset].copy()
    desired_fingers[:, 0] = 0.035
    desired_fingers[:, 20] = -0.02
    reset = InitialState(wrist_pose=desired_wrist, finger_q=desired_fingers,
                         cube_pose=cube_pose, cube_twist=cube_twist)
    physics.reset(env_ids=subset, initial_state=reset)
    after = physics.read_state()
    unaffected, isolation = _max_state_delta(advanced, after, remainder)
    selected = dict(
        wrist_pose=_delta(after.wrist_pose[subset], desired_wrist),
        fingertip_state=_delta(after.finger_q[subset], desired_fingers),
        fingertip_velocity=float(np.max(np.abs(after.finger_qd[subset]))),
        wrist_velocity=float(np.max(np.abs(after.wrist_twist[subset]))),
        cube_pose=_delta(after.cube_pose[subset], cube_pose),
        cube_twist=_delta(after.cube_twist[subset], cube_twist),
        pending_finger_command=_delta(after.requested_finger_command[subset], desired_fingers),
        pending_wrist_command=_delta(after.requested_wrist_pose[subset], desired_wrist),
        clock=float(np.max(np.abs(after.time[subset]))),
    )
    base = after
    bounds = dict(max_abs_cube_speed=0., max_abs_finger_speed=0.)
    finite, clocks = True, True
    peak_mib = gpu_allocated_mib() if warp else None
    started = perf_counter()
    for cycle in range(cycles):
        cmd = base.finger_q.copy()
        cmd[ids, (ids + cycle // 20) % 40] += (0.015 + ids * 0.0002) * np.sin(0.1 * (cycle + 1))
        pose = base.wrist_pose.copy()
        pose[:, :, 2] += np.sin(0.1 * cycle + ids[:, None] * 0.01) * 0.002
        physics.set_finger_targets(cmd)
        physics.set_wrist_targets(pose)
        step = physics.step_control()
        finite &= all(np.isfinite(getattr(step, field)).all()
                      for field in ("wrist_pose", "wrist_twist", "finger_q", "finger_qd", "cube_pose", "cube_twist",
                                    "actuator_force"))
        clocks &= np.all(step.physics_substeps == SUBSTEPS)
        bounds["max_abs_cube_speed"] = max(bounds["max_abs_cube_speed"], float(np.abs(step.cube_twist).max()))
        bounds["max_abs_finger_speed"] = max(bounds["max_abs_finger_speed"], float(np.abs(step.finger_qd).max()))
        if warp and cycle in {0, 249, 499}:
            measured = gpu_allocated_mib()
            if measured is not None:
                peak_mib = max(peak_mib or 0, measured)
    elapsed = perf_counter() - started
    final = physics.read_state()
    expected_clock = cycles * CONTROL_DT
    # MJWarp's float32 time accumulator error is bounded by one physics step over 5,000 additions.
    clocks &= np.allclose(final.time - base.time, expected_clock, atol=DT, rtol=0)
    counts = final.control_cycles - base.control_cycles
    wall_step_rate = (cycles * SUBSTEPS * physics.num_envs / elapsed) if elapsed else None
    measured = dict(
        num_envs=physics.num_envs, selected_ids=subset.tolist(), nonselected_ids=remainder.tolist(),
        selected_reset_max_errors=selected, unaffected_max_errors=isolation, max_isolation_error=unaffected,
        cycles=cycles, substeps_per_env=cycles * SUBSTEPS,
        wall_seconds=elapsed, worlds_physics_steps_per_second=wall_step_rate, sampled_process_vram_mib=peak_mib,
        counted_cycles=counts.tolist(), **bounds,
    )
    return result(
        "A12", dict(selected_reset=max(selected.values()) <= limits["reset_accuracy"],
                    no_reset_cross_talk=unaffected <= limits["isolation_accuracy"], finite=finite,
                    clock=clocks and np.all(counts == cycles),
                    enough_sustained_cycles=not (warp and physics.num_envs == 64) or cycles >= limits["smoke_cycles"]),
        measured,
    )


def backend_parity(cpu, warp):
    limits = LIMITS["A11"]
    c, w = cpu["fall_trace"], warp["fall_trace"]
    free_p, free_a = pose_error(np.stack([s.cube_pose for s in c]), np.stack([s.cube_pose for s in w]))
    no_contact_q = max(_delta(a, b) for a, b in zip(cpu["joints"], warp["joints"], strict=True))
    initial_tip_fk = float(np.linalg.norm(cpu["initial_tips"] - warp["initial_tips"], axis=-1).max())
    wrist_p = wrist_r = 0.
    cpu_wrist, warp_wrist = cpu["tests"]["A07"], warp["tests"]["A07"]
    for name, ref in cpu_wrist["measured"]["substep_trace"].items():
        actual = warp_wrist["measured"]["substep_trace"][name]
        p, r = pose_error(np.asarray([row["actual"] for row in ref]), np.asarray([row["actual"] for row in actual]))
        wrist_p, wrist_r = max(wrist_p, p), max(wrist_r, r)
    contacts = {}
    for name in ("left_palm", "right_palm", "bilateral_release"):
        cpu_trial, warp_trial = cpu["contacts"][name], warp["contacts"][name]
        ctr, wtr = cpu_trial["trace"], warp_trial["trace"]
        starts = [i for i, (a, b) in enumerate(zip(ctr, wtr, strict=True))
                  if a["contacts"] or b["contacts"]]
        index = min(starts, default=0)
        end = index + 10
        cpos = np.asarray([row["cube_pose"] for row in ctr[index:end]])
        wpos = np.asarray([row["cube_pose"] for row in wtr[index:end]])
        p, r = pose_error(cpos, wpos)
        cc = {row["category"] for substep in ctr[index:end] for row in substep["contacts"]}
        wc = {row["category"] for substep in wtr[index:end] for row in substep["contacts"]}
        expected = (
            {"left_palm_cube", "right_palm_cube"}
            if name == "bilateral_release"
            else {name + "_cube"}
        )
        initial_pos = cpos[0, :3]
        cdir, wdir = cpos[-1, :3] - initial_pos, wpos[-1, :3] - wpos[0, :3]
        direction = float(cdir @ wdir)
        contacts[name] = dict(position_m=p, angle_deg=r, cpu_categories=sorted(cc), warp_categories=sorted(wc),
                              expected_categories_match=expected <= cc and expected <= wc,
                              short_window_start_s=index * DT, short_window_steps=len(cpos),
                              position_response_dot_m2=direction,
                              peak_depth_m=max(cpu_trial["maximum_depth_m"], warp_trial["maximum_depth_m"]),
                              peak_cube_speed_mps=max(cpu_trial["maximum_speed_mps"], warp_trial["maximum_speed_mps"]))
    checks = dict(
        initial_fk=initial_tip_fk <= limits["fk_m"],
        finger_motion=no_contact_q <= limits["joint_rad"],
        free_fall=free_p <= limits["cube_m"] and free_a <= limits["cube_deg"],
        wrists=wrist_p <= limits["wrist_m"] and wrist_r <= limits["wrist_deg"],
        short_contact_motion=all(row["position_m"] <= limits["cube_m"] and row["angle_deg"] <= limits["cube_deg"]
                                 for row in contacts.values()),
        contact_categories=all(row["expected_categories_match"] for row in contacts.values()),
        contact_response=all(row["position_response_dot_m2"] > 0 and row["peak_depth_m"] <= limits["contact_overlap_m"]
                             and row["peak_cube_speed_mps"] <= limits["maximum_speed_mps"] for row in contacts.values()),
    )
    return result("A11", checks, dict(initial_tip_fk_m=initial_tip_fk, joint_rad=no_contact_q, wrist_m=wrist_p,
                                     wrist_deg=wrist_r, free_cube_m=free_p, free_cube_deg=free_a,
                                     contacts=contacts))
