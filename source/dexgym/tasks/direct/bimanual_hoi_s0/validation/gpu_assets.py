"""Validate physical properties read back from the actual MJWarp CUDA model."""

import json
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from .criteria import LIMITS, SEED, result


def _host(value):
    return np.asarray(value.numpy() if hasattr(value, "numpy") else value)


def _asset_config():
    path = Path(__file__).resolve().parents[1] / "assets" / "cube1_physics.json"
    return json.loads(path.read_text(encoding="utf-8"))


def _array_checks(model, sim, fields):
    result = {}
    for name in fields:
        native, warp = model, sim
        for part in name.split("."):
            native = getattr(native, part, None)
            warp = getattr(warp, part, None)
        if native is None or warp is None:
            result[name] = dict(available=False, missing_in="CPU model" if native is None else "CUDA model")
            continue
        expected, actual = _host(native), _host(warp)
        try:
            expected = np.broadcast_to(expected, actual.shape)
        except ValueError:
            result[name] = dict(available=True, matches=False, cpu_shape=list(expected.shape),
                                cuda_shape=list(actual.shape), reason="incompatible physical field dimensions")
            continue
        error = float(np.max(np.abs(actual.astype(float) - expected.astype(float)), initial=0.))
        result[name] = dict(available=True, matches=bool(np.array_equal(actual, expected.astype(actual.dtype))),
                            max_absolute_error_vs_cpu=error, cuda_dtype=str(actual.dtype),
                            cuda_shape=list(actual.shape))
    return result


def _composed(test, base, checks, measured):
    report = result(test, {"native_asset_verified": base["status"] == "PASS", **checks}, measured)
    unavailable = [field for field, test_result in measured["compiled_fields"].items()
                   if not test_result["available"]]
    if unavailable:
        report["unavailable_required_fields"] = unavailable
        # Missing access cannot hide a mismatch in fields the backend actually exposes.
        if report["status"] == "PASS":
            report["status"] = "BLOCKED"
    return report


def geometry(physics, base):
    fields = _array_checks(physics.model, physics.sim, [
        "geom_size", "geom_type", "geom_pos", "geom_quat", "geom_dataid",
        "mesh_vert", "geom_contype", "geom_conaffinity",
    ])
    cuda_size = None
    size_error = None
    if fields["geom_size"]["available"]:
        cuda_size = 2. * _host(physics.sim.geom_size)[..., physics.layout.cube_geom_id, :]
        size_error = float(np.max(np.abs(cuda_size - _asset_config()["dimensions_m"])))
    checks = dict(
        dimensions=size_error is None or size_error <= LIMITS["A01"]["geometry_m"],
        geometry=all(item.get("matches", True) for item in fields.values()),
    )
    evidence = dict(cuda_dimensions_m=cuda_size, dimension_error_m=size_error,
                    native_visual_to_box_alignment_m=base.get("visual_box_corner_error_m"),
                    compiled_fields=fields)
    return _composed("A01", base, checks, evidence)


def _inertia_tensor(quaternion_wxyz, principal):
    q = np.asarray(quaternion_wxyz)
    axes = Rotation.from_quat(q[..., [1, 2, 3, 0]]).as_matrix()
    return (axes * principal[..., None, :]) @ np.swapaxes(axes, -1, -2)


def mass_properties(physics):
    threshold = LIMITS["A02"]
    body = physics.layout.cube_body_id
    sim = physics.sim
    config = _asset_config()
    fields = _array_checks(physics.model, sim, ["body_mass", "body_inertia", "body_ipos", "body_iquat"])
    missing = [name for name, row in fields.items() if not row["available"]]
    if missing:
        return dict(status="BLOCKED", unavailable_required_fields=missing, compiled_fields=fields)
    mass = _host(sim.body_mass)[..., body].astype(np.float64)
    principal = _host(sim.body_inertia)[..., body, :]
    com = _host(sim.body_ipos)[..., body, :]
    axes = _host(sim.body_iquat)[..., body, :]
    principal_expected = np.asarray(config["principal_inertia_kg_m2"])
    expected = _inertia_tensor(config["principal_axes_wxyz"], principal_expected)
    inertia = _inertia_tensor(axes, principal)
    error_mass = float(np.max(np.abs(mass / config["mass_kg"] - 1.)))
    error_inertia = float(np.max(np.linalg.norm(inertia - expected, ord=2, axis=(-2, -1))) / principal_expected.min())
    error_com = float(np.max(np.linalg.norm(com - config["com_m"], axis=-1)))
    return result(
        "A02",
        dict(mass=error_mass <= threshold["relative_mass"],
             inertia=error_inertia <= threshold["relative_inertia"],
             center_of_mass=error_com <= threshold["com_m"], positive_inertia=(principal > 0.).all()),
        dict(mass_kg=mass, nominal_mass_kg=config["mass_kg"], inertia_kg_m2=inertia,
             nominal_inertia_kg_m2=expected, com_m=com, maximum_relative_mass_error=error_mass,
             maximum_relative_inertia_error=error_inertia, maximum_com_error_m=error_com,
             compiled_fields=fields),
    )


def hands_and_solver(physics, base):
    from ..physics import InitialState

    model, sim, layout = physics.model, physics.sim, physics.layout
    fields = _array_checks(model, sim, [
        "nq", "nv", "nu", "njnt", "jnt_type", "jnt_range", "jnt_limited", "jnt_axis", "jnt_pos",
        "jnt_qposadr", "jnt_dofadr", "body_mass", "body_inertia", "body_ipos", "body_iquat", "dof_armature",
        "dof_damping", "dof_frictionloss", "actuator_trnid", "actuator_gainprm", "actuator_biasprm",
        "actuator_ctrlrange", "actuator_forcerange", "actuator_ctrllimited", "actuator_forcelimited",
        "actuator_gear", "geom_size", "geom_pos", "geom_quat", "geom_type", "geom_friction", "geom_priority",
        "geom_condim", "geom_solref", "geom_solimp", "geom_margin", "geom_gap", "geom_contype", "geom_conaffinity",
        "exclude_signature", "opt.gravity", "opt.timestep",
    ])
    ref = mujoco.MjData(model)
    arrays = []
    for command in np.random.default_rng(SEED).uniform(-0.12, 0.12, size=(8, 40)):
        q = np.clip(model.qpos0[layout.finger_qpos] + command, layout.lower, layout.upper)
        physics.reset(initial_state=InitialState(finger_q=q))
        ref.qpos[:] = model.qpos0
        ref.qpos[layout.finger_qpos] = q
        mujoco.mj_forward(model, ref)
        delta = physics.read_state().fingertip_position[0] - ref.site_xpos[layout.tip_ids]
        arrays.append(float(np.linalg.norm(delta, axis=-1).max()))
    physics.reset()
    checks = dict(compiled_physical_fields=all(item.get("matches", True) for item in fields.values()),
                  cuda_fk=max(arrays) <= LIMITS["A04"]["tip_fk_m"])
    return _composed("A04", base, checks, dict(native_source_evidence=base, sample_count=len(arrays),
                                                cuda_native_fingertip_errors_m=arrays, compiled_fields=fields))
