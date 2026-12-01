"""Native-solver contact and momentum witnesses on the unmodified scene."""

from collections import Counter
from dataclasses import asdict

import numpy as np
from scipy.spatial.transform import Rotation

from .criteria import CONTROL_DT, LIMITS, result


OBJECT_CONTACTS = {"left_palm_cube", "right_palm_cube", "left_finger_cube", "right_finger_cube"}


def _reset(physics, wrist_pos, cube_pos, cube_rotation, wrist_rotation):
    from ..physics import InitialState

    poses = np.column_stack((wrist_pos, np.tile(wrist_rotation, (2, 1))))
    cube = np.r_[cube_pos, cube_rotation]
    physics.reset(initial_state=InitialState(wrist_pose=poses, cube_pose=cube))
    return poses


def _scenario(physics, name, wrist_pos, cube_pos, displacement, *, ticks=4, turns=None,
              released=False, finger=None, render=None, cube_rotation=(0., 0., 0., 1.),
              wrist_rotation=(0., 0., 0., 1.)):
    start = _reset(physics, wrist_pos, cube_pos, cube_rotation, wrist_rotation)
    initial = physics.read_state()
    observations, raw_contacts = [], []
    commands = range(ticks + (6 if released else 0))
    if finger:
        target = initial.finger_q.copy()
        for channel, value in finger.items():
            target[0, channel] = value
        physics.set_finger_targets(target)

    for k in commands:
        progress = (k + 1) / ticks if k < ticks else (0.0 if k >= ticks + 1 else 0.5)
        pose = start.copy()
        pose[:, :3] += displacement * progress
        if turns is not None:
            pose[:, 3:] = (Rotation.from_rotvec(turns * progress) * Rotation.from_quat(start[:, 3:])).as_quat()
        if released and k >= ticks + 2:
            # Move clear on the same native motion path used to approach, then let the cube fall.
            pose[0, 1] -= 0.012 * min(k - ticks - 1, 2)
            pose[1, 1] += 0.012 * min(k - ticks - 1, 2)
        physics.set_wrist_targets(pose[None])
        state = physics.step_control(capture_substeps=True)
        report = physics.read_contacts()
        for substate, contacts in zip(physics.last_substeps, report.substeps, strict=True):
            actual_contacts = [row for row in contacts[0] if row.distance <= 0]
            raw_contacts.append(actual_contacts)
            observations.append({
                "time_s": float(substate.time[0]),
                "wrist_pose": substate.wrist_pose[0].tolist(),
                "actual_wrist_twist": substate.wrist_twist[0].tolist(),
                "commanded_wrist_pose": pose.tolist(),
                "cube_pose": substate.cube_pose[0].tolist(),
                "cube_twist": substate.cube_twist[0].tolist(),
                "contacts": [asdict(row) for row in actual_contacts],
            })
        if render is not None:
            render(physics, name)

    events = [row for step in raw_contacts for row in step]
    types = Counter(row.category for row in events)
    return {
        "contacts": dict(types),
        "counts_by_substep": [dict(Counter(row.category for row in step)) for step in raw_contacts],
        "maximum_depth_m": max((-float(row.distance) for row in events), default=0.),
        "maximum_speed_mps": float(max(np.linalg.norm(row["cube_twist"][:3]) for row in observations)),
        "normal_unit_error": max((abs(float(np.linalg.norm(row.normal)) - 1.) for row in events), default=0.),
        "final_cube_velocity": state.cube_twist[0, :3].tolist(),
        "final_cube_twist": state.cube_twist[0].tolist(),
        "final_cube_pose": state.cube_pose[0].tolist(),
        "initial_cube_pose": initial.cube_pose[0].tolist(),
        "trace": observations,
    }


def run_contact_suite(physics, render=None):
    park = [[0., -0.26, 0.33], [0., 0.26, 0.33]]
    no_displacement = np.zeros((2, 3))
    scenarios = {
        "free_fall": _scenario(physics, "free_fall", park, [0., 0., 0.31], no_displacement,
                               ticks=6, render=render)
    }
    for i, side in enumerate(("left", "right")):
        sign = 1. - 2. * i
        wrist = np.array(park)
        wrist[i, 1] = -sign * 0.045
        direction = np.zeros((2, 3))
        direction[i, 1] = sign * 0.015
        scenarios[side + "_palm"] = _scenario(physics, side + "_palm", wrist, [-0.012, 0., 0.30],
                                              direction, ticks=3, render=render)
        reversed_axes = np.array([-1., -1., 1.])
        half_turn = (0., 0., 1., 0.)
        scenarios[side + "_palm_reverse"] = _scenario(
            physics, side + "_palm_reverse", wrist * reversed_axes, [0.012, 0., 0.30],
            direction * reversed_axes, ticks=3, wrist_rotation=half_turn, cube_rotation=half_turn,
        )
        wrist[i, 1] = -sign * 0.048
        scenarios[side + "_finger"] = _scenario(physics, side + "_finger", wrist, [0., 0., 0.165],
                                                direction, ticks=3)
        # Palm sweep starts about 0.5 mm outside the cube's near face.
        wrist[i, 1] = -sign * 0.044
        turns = np.zeros((2, 3))
        turns[i, 2] = -sign * np.deg2rad(20.)
        scenarios[side + "_rotate"] = _scenario(physics, side + "_rotate", wrist, [-0.025, 0., 0.30],
                                                no_displacement, ticks=3, turns=turns)
        scenarios[side + "_no_rotate"] = _scenario(physics, side + "_no_rotate", wrist, [-0.025, 0., 0.30],
                                                   no_displacement, ticks=3)
        wrist[i, 1] = -sign * 0.045
        direction[i, 0] = 0.021
        scenarios[side + "_tangent"] = _scenario(physics, side + "_tangent", wrist, [-0.012, 0., 0.30],
                                                 direction, ticks=3)

    start = [[0., -0.045, 0.33], [0., 0.045, 0.33]]
    squeeze = np.array([[0., 0.009, 0.], [0., -0.009, 0.]])
    scenarios["bilateral_release"] = _scenario(physics, "bilateral_release", start, [-0.012, 0., 0.30],
                                                squeeze, ticks=2, released=True, render=render)
    scenarios["hand_hand"] = _scenario(
        physics, "hand_hand", [[0., -0.024, 0.33], [0., 0.024, 0.33]],
        [0.40, 0., 0.32], squeeze, ticks=3,
    )
    names = [physics.model.joint(int(j)).name for j in physics.layout.joint_ids]
    indexing = [names.index(f"{side}_middle_finger_mcp_abd") for side in "lr"]
    scenarios["self_collision"] = _scenario(
        physics, "self_collision", park, [0., 0., 0.32], no_displacement, ticks=8,
        finger=dict.fromkeys(indexing, -0.30),
    )

    limits = LIMITS["A08"]
    polarity = scenarios["free_fall"]["contacts"]
    checks = {
        "no_contacts_when_separated": not polarity,
        "palm_finger_distinction": all(
            scenarios[f"{side}_{part}"]["contacts"].get(f"{side}_{part}_cube", 0) > 0
            and not (set(scenarios[f"{side}_{part}"]["contacts"]) & (OBJECT_CONTACTS - {f"{side}_{part}_cube"}))
            for side in ("left", "right") for part in ("palm", "finger")
        ),
        "both_hands_same_object": _bilateral_count(scenarios["bilateral_release"]) > 0,
        "hands_only": (scenarios["hand_hand"]["contacts"].get("hand_hand", 0) > 0
                       and not (scenarios["hand_hand"]["contacts"].keys() & OBJECT_CONTACTS)),
        "self_collision_both_sides": all(scenarios["self_collision"]["contacts"].get(side + "_self", 0) > 0
                                         for side in ("left", "right")),
        "valid_normals": max(v["normal_unit_error"] for v in scenarios.values()) <= limits["normal_unit_error"],
        "bounded_penetration": max(v["maximum_depth_m"] for v in scenarios.values()) <= limits["maximum_overlap_m"],
    }
    by_scenario = {name: {k: v for k, v in row.items() if k not in {"trace", "counts_by_substep"}}
                   for name, row in scenarios.items()}
    a08 = result("A08", checks, by_scenario)
    a09 = push_evidence(scenarios)
    a10 = bilateral_evidence(scenarios["bilateral_release"])
    return (a08, a09, a10), scenarios


def run_floor_fixture(physics):
    """Check the optional drop-test plane in a separate compiled scene."""
    trial = _scenario(physics, "optional_floor", [[0., -0.26, 0.33], [0., 0.26, 0.33]],
                      [0., 0., 0.075], np.zeros((2, 3)), ticks=7)
    contacts = [event for step in trial["trace"] for event in step["contacts"]]
    no_wrong_pair = all(event["category"] == "cube_ground" for event in contacts)
    floor_normals = [
        event["normal"][2] * (-1. if event["geom"][0] == "cube1_collision" else 1.)
        for event in contacts
        if event["category"] == "cube_ground"
    ]
    checks = dict(cube_ground_positive=bool(floor_normals), no_cross_classification=no_wrong_pair,
                  upward_normal=bool(floor_normals) and min(floor_normals) > 0.99,
                  negligible_overlap=trial["maximum_depth_m"] <= LIMITS["A08"]["maximum_overlap_m"])
    summary = dict(contact_count=len(contacts), contact_categories=trial["contacts"],
                   minimum_cube_normal_z=min(floor_normals, default=None),
                   maximum_depth_m=trial["maximum_depth_m"])
    return result("A08", checks, summary), trial


def _bilateral_count(scenario):
    return sum(
        any(key.startswith("left") and key in OBJECT_CONTACTS for key in counts)
        and any(key.startswith("right") and key in OBJECT_CONTACTS for key in counts)
        for counts in scenario["counts_by_substep"]
    )


def _cube_normal_toward_y(contact):
    sign = -1 if contact["geom"][0] == "cube1_collision" else 1
    return sign * contact["normal"][1]


def push_evidence(scenarios):
    limits = LIMITS["A09"]
    checks, measured = {}, {}
    no_contact = np.linalg.norm(scenarios["free_fall"]["final_cube_velocity"][:2])
    checks["no_contact_horizontal_velocity"] = no_contact <= limits["no_contact_mps"]
    measured["no_contact_horizontal_velocity_mps"] = float(no_contact)
    for side, sign in (("left", 1.), ("right", -1.)):
        still = scenarios[f"{side}_no_rotate"]
        still_speed = np.linalg.norm(still["final_cube_velocity"][:2])
        checks[f"{side}_no_rotation_no_push"] = still_speed <= limits["no_contact_mps"] and not still["contacts"]
        measured[f"{side}_no_rotation_control_mps"] = float(still_speed)
        for name, threshold in (("palm", "push_mps"), ("palm_reverse", "push_mps"),
                                ("rotate", "turn_mps"), ("tangent", "tangent_mps")):
            row = scenarios[f"{side}_{name}"]
            contacts = [event for substep in row["trace"] for event in substep["contacts"]
                        if event["category"] in OBJECT_CONTACTS]
            velocity = np.array(row["final_cube_velocity"])
            push_sign = -sign if name == "palm_reverse" else sign
            direction = velocity[0] if name == "tangent" else push_sign * velocity[1]
            supported = [np.linalg.norm(e["tangential_force"]) for e in contacts if e["tangential_force"] is not None]
            tangent = float(max(supported)) if supported else None
            normal = max((push_sign * _cube_normal_toward_y(e) for e in contacts), default=0.)
            checks[f"{side}_{name}"] = (
                bool(contacts) and direction >= limits[threshold]
                and normal > 0.3
                and row["maximum_depth_m"] <= limits["maximum_overlap_m"]
                and row["maximum_speed_mps"] <= limits["maximum_speed_mps"]
                and (name != "tangent" or tangent is None or tangent > 0)
            )
            measured[f"{side}_{name}"] = dict(
                direction_velocity_mps=float(direction), contacts=len(contacts), maximum_directional_normal_component=normal,
                peak_tangential_force_n=tangent, final_velocity_mps=velocity.tolist(),
                maximum_overlap_m=row["maximum_depth_m"], maximum_speed_mps=row["maximum_speed_mps"],
            )
    return result("A09", checks, measured)


def bilateral_evidence(trial):
    limits = LIMITS["A10"]
    trace = trial["trace"]
    last = trace[-1]
    bound = trace[-21]
    duration = last["time_s"] - bound["time_s"]
    speed_error = abs(last["cube_twist"][2] - bound["cube_twist"][2] + 9.81 * duration)
    simultaneous = _bilateral_count(trial)
    active_bilateral = sum(
        all(any(
            event["category"] in OBJECT_CONTACTS and event["category"].startswith(side)
            and event["normal_force"] is not None and event["normal_force"] > 0.
            for event in step["contacts"]
        ) for side in ("left", "right"))
        for step in trace
    )
    no_release_contact = all(not any(event["category"] in OBJECT_CONTACTS for event in step["contacts"])
                             for step in trace[-20:])
    return result(
        "A10",
        dict(bilateral_positive=simultaneous > 0, bilateral_solved_forces=active_bilateral > 0,
             released=no_release_contact,
             ballistic_release=speed_error <= limits["release_vz_error_mps"],
             bounded_overlap=trial["maximum_depth_m"] <= limits["maximum_overlap_m"],
             bounded_speed=trial["maximum_speed_mps"] <= limits["maximum_speed_mps"]),
        dict(bilateral_substeps=simultaneous, bilateral_solved_force_substeps=active_bilateral,
             released_gravity_speed_error_mps=speed_error,
             released_velocity_mps=last["cube_twist"][:3], maximum_overlap_m=trial["maximum_depth_m"],
             maximum_speed_mps=trial["maximum_speed_mps"]),
    )
