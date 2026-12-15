"""Compiled asset checks for Cube1 and the complete floating Hand2.2 assembly."""

import json
from hashlib import sha256
from itertools import product

import mujoco
import numpy as np

from .build_assets import ACTUATOR_BINDINGS, SIDES, SOURCE_XML, _inputs, joint_manifest, load_model


DIMENSION_LIMIT_M = 1e-6
INERTIA_LIMIT_REL = 1e-4
COM_LIMIT_M = 1e-6
HAND_FK_LIMIT_M = 1e-4
HAND_PROPERTY_LIMIT = 1e-10
FK_SEED = 1247
FK_SAMPLES = 8


def _maximum_error(a, b):
    return float(np.max(np.abs(np.asarray(a, dtype=float) - np.asarray(b, dtype=float))))


def _result(result, **measurements):
    return {"status": "PASS" if result else "FAIL", **measurements}


def _object_properties(model, data, config, stl):
    body = model.body("cube1")
    collision = model.geom("cube1_collision")
    visual = model.geom("cube1_visual")
    joint = model.joint("cube1_free")
    free = (
        int(joint.type[0]) == mujoco.mjtJoint.mjJNT_FREE
        and int(joint.bodyid[0]) == body.id
        and int(body.parentid[0]) == 0
    )
    cube_r = data.body("cube1").xmat.reshape(3, 3)
    cube_p = data.body("cube1").xpos
    mesh = int(visual.dataid[0])
    start = model.mesh_vertadr[mesh]
    vertices = np.asarray(model.mesh_vert[start:start + model.mesh_vertnum[mesh]])
    visual_data = data.geom("cube1_visual")
    world_vertices = vertices @ visual_data.xmat.reshape(3, 3).T + visual_data.xpos
    local_vertices = (world_vertices - cube_p) @ cube_r
    halfsize = np.asarray(config["collision_half_size_m"])
    corners = np.asarray(list(product((-1, 1), repeat=3))) * halfsize
    nearest = np.linalg.norm(local_vertices[:, None, :] - corners, axis=-1)
    align_error = max(float(nearest.min(axis=0).max()), float(nearest.min(axis=1).max()))
    box_size_error = _maximum_error(2 * collision.size, config["dimensions_m"])
    visual_size_error = _maximum_error(np.ptp(local_vertices, axis=0), config["dimensions_m"])
    box_position_error = float(np.linalg.norm(data.geom("cube1_collision").xpos - cube_p))
    box_rotation_error = _maximum_error(data.geom("cube1_collision").xmat.reshape(3, 3), cube_r)
    geometry_types_pass = (
        int(collision.type[0]) == mujoco.mjtGeom.mjGEOM_BOX
        and int(visual.type[0]) == mujoco.mjtGeom.mjGEOM_MESH
        and int(visual.contype[0]) == 0 and int(visual.conaffinity[0]) == 0
        and int(collision.contype[0]) == 1 and int(collision.conaffinity[0]) == 1
    )
    a01 = _result(
        geometry_types_pass and align_error <= DIMENSION_LIMIT_M
        and box_size_error <= DIMENSION_LIMIT_M and visual_size_error <= DIMENSION_LIMIT_M
        and box_position_error <= DIMENSION_LIMIT_M and box_rotation_error <= HAND_PROPERTY_LIMIT,
        stl=stl, dimensions_m=(2 * collision.size).tolist(), compiled_visual_vertices=len(vertices),
        visual_dimensions_m=np.ptp(local_vertices, axis=0).tolist(), dimension_limit_m=DIMENSION_LIMIT_M,
        compiled_box_size_error_m=box_size_error, compiled_visual_size_error_m=visual_size_error,
        visual_box_corner_error_m=align_error, collision_origin_error_m=box_position_error,
        collision_axis_rotation_matrix_error=box_rotation_error, primitive_and_mask_check=bool(geometry_types_pass),
    )

    actual_mass = float(body.mass[0])
    com = body.ipos
    principal = body.inertia
    axes = np.zeros(9)
    expected_axes = np.zeros(9)
    mujoco.mju_quat2Mat(axes, body.iquat)
    mujoco.mju_quat2Mat(expected_axes, np.asarray(config["principal_axes_wxyz"], dtype=float))
    basis = axes.reshape(3, 3)
    expected = expected_axes.reshape(3, 3)
    tensor = (basis * principal) @ basis.T
    expected_tensor = (expected * np.asarray(config["principal_inertia_kg_m2"])) @ expected.T
    mass_error = abs(actual_mass / config["mass_kg"] - 1)
    com_error = float(np.linalg.norm(com - config["com_m"]))
    inertia_error = float(np.linalg.norm(tensor - expected_tensor, ord=2) / np.linalg.eigvalsh(expected_tensor).min())
    a02 = _result(
        free and mass_error <= INERTIA_LIMIT_REL and com_error <= COM_LIMIT_M
        and inertia_error <= INERTIA_LIMIT_REL and bool(np.all(principal > 0)),
        dynamic_free_joint=bool(free), compiled_mass_kg=actual_mass, compiled_com_m=com.tolist(),
        compiled_principal_inertia_kg_m2=principal.tolist(), compiled_inertia_tensor_kg_m2=tensor.tolist(),
        mass_rel_error=mass_error, com_error_m=com_error, inertia_tensor_rel_error=inertia_error,
        positive_definite=bool(np.all(principal > 0)), limits=dict(rel=INERTIA_LIMIT_REL, com_m=COM_LIMIT_M),
        compiled_collision_friction=model.geom_friction[collision.id].tolist(),
        compiled_collision_condim=int(model.geom_condim[collision.id]),
        compiled_collision_priority=int(model.geom_priority[collision.id]),
        compiled_collision_solref=model.geom_solref[collision.id].tolist(),
        compiled_collision_solimp=model.geom_solimp[collision.id].tolist(),
        compiled_collision_margin_m=float(model.geom_margin[collision.id]),
        compiled_collision_gap_m=float(model.geom_gap[collision.id]),
        real_hardware_measurements="pending", configured_parameter_sources=config,
    )
    return a01, a02


def _hand_properties(model, data, manifest):
    template = _inputs()[0]
    filenames = [node.get("file") for node in template.findall("asset/mesh")]
    meshes = {name: (SOURCE_XML.parent / "meshes" / name).read_bytes() for name in filenames}
    source = mujoco.MjModel.from_xml_string(SOURCE_XML.read_text(encoding="utf-8"), meshes)
    from .build_assets import RESPONSE_JSON, RESPONSE_SHA, response_profile

    if response_profile() != "legacy":
        raw = RESPONSE_JSON.read_bytes()
        if sha256(raw).hexdigest() != RESPONSE_SHA:
            raise ValueError("Calibration hash mismatch")
        table = json.loads(raw)
        for _, _, _, joint, act in ACTUATOR_BINDINGS:
            i, j = source.actuator(act).id, table["joint_names"].index(joint)
            source.actuator_gainprm[i, 0] = table["kp"][j]
            source.actuator_biasprm[i, 1:3] = -table["kp"][j], -table["kd"][j]
        for i in range(1, source.nbody):
            source.body_gravcomp[i] = 1.
    reference = mujoco.MjData(source)
    joints = [(model.joint(j).id, source.joint(j).id) for _, _, _, j, _ in ACTUATOR_BINDINGS]
    acts = [(model.actuator(a).id, source.actuator(a).id) for _, _, _, _, a in ACTUATOR_BINDINGS]
    wrists = {f"{side}_wrist": f"{short}_wrist" for short, side in SIDES}
    hand_bodies = {model.body(i).name for i in range(1, model.nbody)} - {"cube1"}
    hand_geoms = [model.geom(i).name for i in range(model.ngeom) if model.geom(i).name.startswith(("l_", "r_"))]
    body_ids = [(model.body(n).id, source.body(wrists.get(n, n)).id) for n in sorted(hand_bodies)]
    geom_ids = [(model.geom(n).id, source.geom(n).id) for n in hand_geoms]
    joint_ids, source_joints = map(np.asarray, zip(*joints, strict=True))
    dof_ids = model.jnt_dofadr[joint_ids]
    source_dofs = source.jnt_dofadr[source_joints]
    properties = (
        (joints, ("jnt_axis", "jnt_pos", "jnt_range", "jnt_type", "jnt_limited", "jnt_solref", "jnt_solimp")),
        (list(zip(dof_ids, source_dofs, strict=True)),
         ("dof_armature", "dof_damping", "dof_frictionloss", "dof_solref", "dof_solimp")),
        (acts, ("actuator_gainprm", "actuator_biasprm", "actuator_gear", "actuator_forcelimited",
                "actuator_forcerange", "actuator_ctrllimited", "actuator_ctrlrange")),
        (body_ids, ("body_mass", "body_inertia", "body_iquat", "body_ipos", "body_gravcomp")),
        (geom_ids, ("geom_type", "geom_pos", "geom_quat", "geom_size", "geom_contype", "geom_conaffinity",
                    "geom_condim", "geom_priority", "geom_friction", "geom_margin", "geom_gap",
                    "geom_solref", "geom_solimp")),
    )
    errors = {}
    for id_pairs, attrs in properties:
        actual_ids, source_ids = map(np.asarray, zip(*id_pairs, strict=True))
        for attr in attrs:
            a = getattr(model, attr)[actual_ids]
            b = getattr(source, attr)[source_ids]
            errors[attr] = _maximum_error(a, b)
    mesh_provenance = _check_hand_meshes(model, source)

    rng = np.random.default_rng(FK_SEED)
    lo, hi = model.jnt_range[joint_ids].T
    hand_pose_samples = [np.zeros(len(joint_ids))]
    hand_pose_samples.extend(lo + rng.uniform(0.15, 0.7, len(lo)) * (hi - lo) for _ in range(FK_SAMPLES - 1))
    positions = []
    orientations = []
    for q in hand_pose_samples:
        data.qpos[model.jnt_qposadr[joint_ids]] = q
        reference.qpos[source.jnt_qposadr[source_joints]] = q
        mujoco.mj_kinematics(model, data)
        mujoco.mj_kinematics(source, reference)
        for short, side in SIDES:
            names = sorted(name for name in hand_bodies if name.startswith(short + "_"))
            actual_ids = [model.body(name).id for name in names]
            reference_ids = [source.body(name).id for name in names]
            wrist = data.body(f"{side}_wrist")
            wrist_ref = reference.body(f"{short}_wrist")
            r = wrist.xmat.reshape(3, 3)
            rr = wrist_ref.xmat.reshape(3, 3)
            p = (data.xpos[actual_ids] - wrist.xpos) @ r
            pr = (reference.xpos[reference_ids] - wrist_ref.xpos) @ rr
            positions.append(float(np.max(np.linalg.norm(p - pr, axis=-1))))
            local_rotation = r.T @ data.xmat[actual_ids].reshape(-1, 3, 3)
            local_rotation_ref = rr.T @ reference.xmat[reference_ids].reshape(-1, 3, 3)
            orientations.append(_maximum_error(local_rotation, local_rotation_ref))
            site_ids = list(manifest["fingertips"][side].values())
            ref_sites = [source.site(model.site(i).name).id for i in site_ids]
            tip = (data.site_xpos[site_ids] - wrist.xpos) @ r
            tip_ref = (reference.site_xpos[ref_sites] - wrist_ref.xpos) @ rr
            positions.append(float(np.max(np.linalg.norm(tip - tip_ref, axis=-1))))
    expected_exclusions = []
    for short, side in SIDES:
        a, b = sorted((model.body(f"{side}_wrist").id, model.body(f"{short}_thumb_proximal_abd").id))
        expected_exclusions.append((a << 16) + b)
    exclusions = sorted(model.exclude_signature.tolist()) == sorted(expected_exclusions)
    wrist_virtual_armature = {
        side: model.dof_armature[
            int(model.joint(f"{side}_wrist_free").dofadr[0]):int(model.joint(f"{side}_wrist_free").dofadr[0]) + 6
        ].tolist()
        for _, side in SIDES
    }
    counts_match = (model.nq, model.nv, model.nu, model.nbody) == (61, 58, 40, 56)
    pure_hand = all(name in wrists or name.startswith(("l_", "r_")) for name in hand_bodies)
    parameter_pass = max(errors.values()) <= HAND_PROPERTY_LIMIT
    fk_pass = max(positions) <= HAND_FK_LIMIT_M and max(orientations) <= HAND_PROPERTY_LIMIT
    return _result(
        counts_match and pure_hand and exclusions and parameter_pass and fk_pass
        and all(record["match"] for record in mesh_provenance.values()),
        nq=model.nq, nv=model.nv, active_finger_actuators=model.nu, hand_body_count=len(hand_bodies),
        hand_geom_count=len(hand_geoms), plain_hand_and_cube_scene=pure_hand,
        excludes_count=model.nexclude, source_self_collision_exclusions_retained=exclusions,
        max_compiled_parameter_abs_error=errors, compiled_parameter_limit=HAND_PROPERTY_LIMIT,
        max_wrist_local_landmark_error_m=max(positions), landmark_limit_m=HAND_FK_LIMIT_M,
        max_wrist_local_rotation_matrix_error=max(orientations), fk_seed=FK_SEED, fk_samples=FK_SAMPLES,
        wrist_virtual_armature_kg_and_kg_m2=wrist_virtual_armature,
        hand_mesh_provenance=mesh_provenance,
    )


def _check_hand_meshes(model, source):
    hand_root = SOURCE_XML.parent.parent
    cube_root = hand_root.parent.parent / "wuji_hand2_cube"
    official_dirs = {"l": hand_root / "official/meshes/left", "r": cube_root / "official/meshes/right"}
    source_provenance = json.loads((hand_root / "provenance.json").read_text(encoding="utf-8"))
    left_sha = source_provenance["left_files_sha256"]
    checks = {}
    for short, directory in official_dirs.items():
        names = sorted(model.mesh(i).name for i in range(model.nmesh) if model.mesh(i).name.startswith(short + "_"))
        failures = []
        for name in names:
            filename = f"{name}.STL"
            official = (directory / filename).read_bytes()
            generated = (SOURCE_XML.parent / "meshes" / filename).read_bytes()
            same_source = official == generated
            if short == "l":
                digest = sha256(official).hexdigest()
                same_source &= digest == left_sha[f"official/meshes/left/{filename}"]
            a, b = model.mesh(name).id, source.mesh(name).id
            v_start, vf_start = model.mesh_vertadr[a], source.mesh_vertadr[b]
            verts = model.mesh_vert[v_start:v_start + model.mesh_vertnum[a]]
            verts_ref = source.mesh_vert[vf_start:vf_start + source.mesh_vertnum[b]]
            f_start, ff_start = model.mesh_faceadr[a], source.mesh_faceadr[b]
            faces = model.mesh_face[f_start:f_start + model.mesh_facenum[a]]
            faces_ref = source.mesh_face[ff_start:ff_start + source.mesh_facenum[b]]
            if not same_source or not np.array_equal(verts, verts_ref) or not np.array_equal(faces, faces_ref):
                failures.append(name)
        checks[short] = dict(meshes=len(names), failing=failures, match=len(names) == 27 and not failures)
    right_xml = (cube_root / "official/mjcf/right.xml").read_bytes().replace(b"\r\n", b"\n")
    checks["official_right_xml"] = dict(
        match=sha256(right_xml).hexdigest() == source_provenance["cube_right_xml_sha256"],
    )
    return checks


def validate_assets(model=None):
    """Return the A01, A02 and A04 evidence from actual compiled data."""
    model = load_model() if model is None else model
    _, config, _, _, stl = _inputs()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    a01, a02 = _object_properties(model, data, config, stl)
    manifest = joint_manifest(model)
    a04 = _hand_properties(model, data, manifest)
    return dict(A01=a01, A02=a02, A04=a04, joint_manifest=manifest, mujoco=mujoco.__version__)
