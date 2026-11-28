#!/usr/bin/env python3
"""Audit the signed MuJoCo runtime and the alternate Teleop model on 54 named axes."""

import argparse
from collections import Counter
import json
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from check_dcr009_frames import POSITION_M, ROTATION_RAD, common_probes, coordinate_table, pose, pose_error
from dexgym.tasks.direct.wholebody_s05.p02.model import FINGERS, SIDES, WRISTS, independent_frames
from dexgym.tasks.direct.wholebody_s05.v1.rmb.schema import file_sha, write_json
from dexgym.tasks.direct.wholebody_s05.v1.task.physics import ServoProfile, signature
from swept_live_guard import EXACT_MODEL_RECEIPT_SHA, LIVE_SHA, SIGNED_SHA, verified_robot


PROBE_RAD = .02
TREE_TOLERANCE = 1e-9
AXIS_TOLERANCE = 1e-8


def compiled_inventory(robot):
    m = robot.model
    contract = robot.contract()
    contract.pop("model")
    contract.pop("assets")
    contract["joint_compilation_order"] = [m.joint(i).name for i in range(m.njnt)]
    contract["actuator_compilation_order"] = [m.actuator(i).name for i in range(m.nu)]
    for row, joint, actuator in zip(contract["joints"], robot.joints, robot.actuators, strict=True):
        j, a = joint.id, actuator.id
        v = robot.v_indices[robot.names.index(joint.name)]
        row["actuator_config"] = {key: getattr(m, f"actuator_{key}")[a].tolist() for key in (
            "trntype", "trnid", "gear", "gaintype", "gainprm", "biastype", "biasprm", "dyntype", "dynprm",
            "ctrllimited", "forcelimited", "forcerange")}
        row["hinge_config"] = {"stiffness": float(m.jnt_stiffness[j]), "damping": float(m.dof_damping[v]),
                               "armature": float(m.dof_armature[v]), "frictionloss": float(m.dof_frictionloss[v])}
    contract["bodies"] = {m.body(i).name: {key: getattr(m, f"body_{key}")[i].tolist() for key in (
        "mass", "inertia", "ipos", "iquat", "pos", "quat", "gravcomp")}
        for i in range(m.nbody)}
    contract["equality_constraints"] = [{key: getattr(m, f"eq_{key}")[i].tolist() for key in (
        "type", "obj1id", "obj2id", "data")} for i in range(m.neq)]
    collision_ids = set(robot.geom_a) | set(robot.geom_b)
    labels = [m.geom(i).name or f"{m.body(int(m.geom_bodyid[i])).name}#geom{i}" for i in range(m.ngeom)]
    contract["geometry"] = {name: {
        "geometry_id": i, "body": m.body(int(m.geom_bodyid[i])).name,
        "mesh": m.mesh(int(m.geom_dataid[i])).name if m.geom_type[i] == mujoco.mjtGeom.mjGEOM_MESH else None,
        "configured_collision_pair_member": i in collision_ids,
        **{key: getattr(m, f"geom_{key}")[i].tolist() for key in (
            "type", "size", "pos", "quat", "contype", "conaffinity", "group", "rgba", "friction", "margin", "gap")},
    } for i, name in enumerate(labels)}
    contract["configured_collision_pairs"] = [[labels[a], labels[b]] for a, b in robot.collision_pairs]
    contract["score_and_tcp_sites"] = {name: {"body": m.body(int(m.site(name).bodyid[0])).name,
                                              "pos_m": m.site(name).pos.tolist(), "quat_wxyz": m.site(name).quat.tolist()}
                                       for name in (*WRISTS, *(m.site(i).name for i in robot.tip_ids))}
    def owners(geom_id):
        body = m.body(int(m.geom_bodyid[geom_id])).name
        for side in SIDES:
            for finger in FINGERS:
                if body.startswith(f"{side}_{finger}_"):
                    return side, finger
        return None

    checked = Counter()
    for a, b in robot.collision_pairs:
        first, second = owners(a), owners(b)
        if first is None or second is None:
            checked["OTHER_OR_FINGER_TO_NON_FINGER"] += 1
        elif first[0] != second[0]:
            checked["BIMANUAL_FINGER_PAIRS"] += 1
        elif first[1] == second[1]:
            checked["SAME_DIGIT"] += 1
        else:
            checked["SAME_HAND_DISTINCT_DIGITS"] += 1
            if {first[1], second[1]} == {"thumb", "index_finger"}:
                checked["SAME_HAND_THUMB_INDEX_SUBSET"] += 1
    contract["hand_collision_pair_classes"] = checked
    robot.set(robot.home, contacts=True)
    contract["home_mujoco_contacts"] = [{"geometries": [labels[c.geom1], labels[c.geom2]], "distance_m": float(c.dist)}
                                         for c in robot.data.contact]
    contract["fingertip_sensor_and_distal_geometries"] = {}
    for site_id in robot.tip_ids:
        site = m.site(site_id)
        body = int(site.bodyid[0])
        adjacent = {body, int(m.body_parentid[body])}
        contract["fingertip_sensor_and_distal_geometries"][site.name] = [{
            "geom": labels[geom], "belongs_to_collision_catalog": geom in collision_ids,
            "center_to_scoring_site_m": float(np.linalg.norm(robot.data.geom_xpos[geom] - robot.data.site(site_id).xpos)),
        } for geom in range(m.ngeom) if int(m.geom_bodyid[geom]) in adjacent]
    return contract


def observed_frame(robot, key):
    kind, name = key
    data = robot.data
    if kind == "joint":
        body = data.body(int(robot.model.joint(name).bodyid[0]))
        return data.joint(name).xanchor, body.xmat.reshape(3, 3)
    view = getattr(data, kind)(name)
    return view.xpos, view.xmat.reshape(3, 3)


def axis_observation(robot, q, base, index):
    joint = robot.joints[index]
    body = int(joint.bodyid[0])
    robot.set(base)
    rotation_at_base = robot.data.body(body).xmat.reshape(3, 3).copy()
    axis = robot.data.joint(joint.name).xaxis.copy()
    robot.set(q)
    rotation = robot.data.body(body).xmat.reshape(3, 3)
    delta = float(q[index] - base[index])
    measured_axis = Rotation.from_matrix(rotation @ rotation_at_base.T).as_rotvec() / delta
    expected = independent_frames(robot, q)
    residuals = []
    for key, (p, r) in expected.items():
        op, rotation = observed_frame(robot, key)
        residuals.append((np.linalg.norm(p - op), Rotation.from_matrix(r.T @ rotation).magnitude()))
    position, rotation = np.max(residuals, axis=0)
    error = float(np.linalg.norm(measured_axis - axis))
    return {"positive_hinge_world_axis": axis.tolist(), "measured_world_axis": measured_axis.tolist(),
            "axis_error": error, "tree_position_error_m": float(position), "tree_rotation_error_rad": float(rotation),
            "passed": bool(error <= AXIS_TOLERANCE and max(position, rotation) <= TREE_TOLERANCE)}


def bridge_metrics(signed, live, q):
    a, b = signed.geometry(q), live.geometry(q)
    tcp_error = [pose_error(pose(ap, ar), pose(bp, br))
                 for ap, ar, bp, br in zip(a.wrists, a.rotations, b.wrists, b.rotations, strict=True)]
    palm_error = [pose_error(pose(ap, ar), pose(bp, br))
                  for ap, ar, bp, br in zip(a.palm, a.palm_rotation, b.palm, b.palm_rotation, strict=True)]
    local_error = np.linalg.norm(a.local - b.local, axis=-1)
    world_error = np.linalg.norm(a.landmarks - b.landmarks, axis=-1)
    return {"wrist_tcp_m_rad": tcp_error, "model_palm_m_rad": palm_error,
            "palm_local_landmark_error_m": local_error.tolist(), "world_landmark_error_m": world_error.tolist(),
            "wrist_bridge_mask_by_side": (np.asarray(tcp_error) <= [POSITION_M, ROTATION_RAD]).all(axis=1).tolist(),
            "hand_bridge_mask_by_side": ((local_error <= POSITION_M) & (world_error <= POSITION_M)).all(axis=(1, 2)).tolist()}


def audit_axes(signed, live):
    table = coordinate_table(live, signed)
    low, high = np.maximum(signed.bounds[:, 0], live.bounds[:, 0]), np.minimum(signed.bounds[:, 1], live.bounds[:, 1])
    if np.any(low >= high):
        raise ValueError("Empty common named-coordinate FK domain")
    base = np.clip(signed.home, low, high)
    for i, row in enumerate(table):
        row["probes"] = []
        for direction in (-1, 1):
            q = base.copy()
            q[i] = np.clip(q[i] + direction * PROBE_RAD, low[i], high[i])
            delta = float(q[i] - base[i])
            if abs(delta) <= 1e-8:
                continue
            row["probes"].append({"delta_rad": delta, "signed": axis_observation(signed, q, base, i),
                                  "teleop": axis_observation(live, q, base, i),
                                  "same_named_q_bridge": bridge_metrics(signed, live, q)})
    return base, table


def compare_inventories(signed, live):
    diffs = {}
    for key in ("bodies", "geometry", "score_and_tcp_sites"):
        diffs[key] = {"only_signed": sorted(signed[key].keys() - live[key].keys()),
                      "only_teleop": sorted(live[key].keys() - signed[key].keys()),
                      "different_named_entries": sorted(name for name in signed[key].keys() & live[key].keys()
                                                        if signed[key][name] != live[key][name])}
    for key in ("joint_compilation_order", "actuator_compilation_order", "equality_constraints", "J67"):
        diffs["same_" + key] = signed[key] == live[key]
    for key in ("actuator_config", "hinge_config", "model_range_rad", "drive_range_rad"):
        diffs["different_" + key] = [row["name"] for row, b in zip(signed["joints"], live["joints"], strict=True)
                                     if row[key] != b[key]]
    a, b = (set(tuple(sorted(pair)) for pair in inv["configured_collision_pairs"]) for inv in (signed, live))
    diffs["collision_pairs"] = {"only_signed": sorted(a - b), "only_teleop": sorted(b - a), "common": len(a & b)}
    return diffs


def main(args):
    if file_sha(args.frame_receipt) != EXACT_MODEL_RECEIPT_SHA:
        raise ValueError("Wrong audited exact-model closure receipt")
    identities = json.loads(args.frame_receipt.read_bytes())["model_identity"]
    signed = verified_robot(args.signed, SIGNED_SHA, identities["signed"])
    live = verified_robot(args.teleop, LIVE_SHA, identities["live"])
    provenance = args.signed.parent.parent / "provenance.json"
    provenance_data = json.loads(provenance.read_bytes())
    base, rows = audit_axes(signed, live)
    scopes = {label: sum(bool(row["probes"]) and all(probe[label]["passed"] for probe in row["probes"])
                         for row in rows) for label in ("signed", "teleop")}
    bridge = [p["same_named_q_bridge"] for row in rows for p in row["probes"]]
    mixed = {label: bridge_metrics(signed, live, q) for label, q in common_probes(live, signed)
             if label.startswith("mixed_")}
    inventory = {"signed": compiled_inventory(signed), "teleop": compiled_inventory(live)}
    write_json(args.out, {
        "scope": "SIMULATION_ONLY_MODEL_BRIDGE_AUDIT", "formal_coverage_credit": False,
        "wrist_convention": "WRIST_PROXY_ONLY", "physical_anatomical_calibration": "UNKNOWN",
        "signed_runtime": signature(signed, ServoProfile()),
        "teleop_runtime": signature(live, ServoProfile()),
        "runtime_servo_scope": "Canonical DexGym profile fingerprint on each asset. Native Teleop driver behavior has separate provenance.",
        "sha256": {"signed_xml": SIGNED_SHA, "teleop_xml": LIVE_SHA, "frame_receipt": EXACT_MODEL_RECEIPT_SHA,
                   "signed_hand_asset_provenance": file_sha(provenance), "script": file_sha(Path(__file__))},
        "signed_hand_asset_version": "Wuji Hand 2.2", "signed_hand_asset_source_commit": provenance_data["hand_source_commit"],
        "collision_scope": {"score_sites": "Named FK sites", "collision_geometry": "Configured compiled MuJoCo geometry and pairs",
                            "physical_contact_surface": "UNKNOWN_NO_EXTERNAL_PAD_MEASUREMENT",
                            "mujoco_contact_state": "Static model Home contacts in home_constraints. No physics steps executed."},
        "inventories": inventory, "inventory_differences": compare_inventories(inventory["signed"], inventory["teleop"]),
        "common_probe_base_q_rad": base.tolist(), "nominal_probe_delta_rad": PROBE_RAD,
        "probed_axes_passing": scopes, "probe_count_by_sign": Counter("positive" if p["delta_rad"] > 0 else "negative"
                                                                        for row in rows for p in row["probes"]),
        "all_named_coordinate_tables_identical": all(row["same_local_coordinates"] for row in rows),
        "same_named_q_bridge_at_common_home": bridge_metrics(signed, live, base),
        "bridge_thresholds": {"position_m": POSITION_M, "rotation_rad": ROTATION_RAD},
        "max_wrist_tcp_delta_m_rad": np.max([p["wrist_tcp_m_rad"] for p in bridge], axis=0).tolist(),
        "max_palm_local_landmark_delta_m": np.max([p["palm_local_landmark_error_m"] for p in bridge], axis=(0, 2, 3)).tolist(),
        "bridge_masks_pass_all_probes": {name: np.all([p[name] for p in bridge], axis=0).tolist()
                                          for name in ("wrist_bridge_mask_by_side", "hand_bridge_mask_by_side")},
        "mixed_state_probes": mixed,
        "max_mixed_local_score_tip_delta_m_by_side": np.max(
            [np.asarray(p["palm_local_landmark_error_m"])[:, :, -1] for p in mixed.values()], axis=(0, 2)).tolist(),
        "axis_status": rows,
    })
    if scopes != {"signed": 54, "teleop": 54}:
        raise SystemExit(3)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("signed", "teleop", "frame-receipt", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    main(parser.parse_args())
