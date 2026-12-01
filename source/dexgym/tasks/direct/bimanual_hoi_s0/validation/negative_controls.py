"""Independent, mutable fixture copies used to verify failure detection."""

from dataclasses import replace

import numpy as np

from ..assets import load_model, validate_assets
from ..physics import NativePhysics
from .contact_checks import run_contact_suite
from .runtime_checks import fall, joint_control, wrist_motion


def negative_controls():
    cases = {}

    def detect(name, report, test):
        cases[name] = dict(detected=report["status"] == "FAIL", targeted_test=test,
                           actual_status=report["status"], failed_checks=[
                               key for key, value in report.get("checks", {}).items() if not value
                           ])

    model = load_model()
    model.geom("cube1_collision").size[:] *= 1000.
    detect("stl_mm_si_scale_wrong", validate_assets(model)["A01"], "A01")
    model = load_model()
    model.body("cube1").mass[:] *= 1.4
    model.body("cube1").inertia[:] *= 0.5
    detect("cube_mass_and_inertia_wrong", validate_assets(model)["A02"], "A02")

    physics = NativePhysics(load_model(), num_envs=41)
    original_set = physics.set_finger_targets
    physics.set_finger_targets = lambda q: original_set(np.roll(q, 20, axis=-1))
    detect("left_right_control_channels_swapped", joint_control(physics)[0], "A05")

    physics = NativePhysics(load_model())
    original_set = physics.set_wrist_targets

    def wrong_quaternion(pose):
        swapped = pose.copy()
        swapped[..., 3:] = pose[..., [6, 3, 4, 5]]
        original_set(swapped)

    physics.set_wrist_targets = wrong_quaternion
    detect("wrist_quaternion_xyzw_as_wxyz", wrist_motion(physics), "A07")

    physics = NativePhysics(load_model())
    original_step = physics._step_backend

    def no_root_update(qpos, qvel):
        physical = np.stack([data.qpos[physics.layout.wrist_qpos] for data in physics.data])
        original_step(physical, np.zeros_like(qvel))

    physics._step_backend = no_root_update
    detect("wrist_command_proxy_only", wrist_motion(physics), "A07")

    physics = NativePhysics(load_model())
    original_step = physics._step_backend
    step_count = 0

    def drop_a_substep(qpos, qvel):
        nonlocal step_count
        step_count += 1
        if step_count % 10:
            original_step(qpos, qvel)

    physics._step_backend = drop_a_substep
    detect("one_wrist_substep_missing", wrist_motion(physics), "A07")

    model = load_model()
    geometry = model.geom("cube1_collision")
    geometry.contype[:] = 0
    geometry.conaffinity[:] = 0
    disabled = NativePhysics(model)
    detect("hand_object_collision_disabled", run_contact_suite(disabled)[0][0], "A08")

    physics = NativePhysics(load_model())
    true_classify = physics.layout.contact

    def misclassify(*args):
        event = true_classify(*args)
        return replace(event, category="left_finger_cube") if event.category == "hand_hand" else event

    physics.layout.contact = misclassify
    detect("hand_hand_mislabeled_as_hand_object", run_contact_suite(physics)[0][0], "A08")

    physics = NativePhysics(load_model())
    original_step = physics._step_backend

    def overwrite_cube(qpos, qvel):
        original_step(qpos, qvel)
        physics.data[0].qvel[physics.layout.cube_qvel] = 0.

    physics._step_backend = overwrite_cube
    detect("direct_cube_state_write", fall(physics)[0], "A03")
    return dict(status="PASS" if all(case["detected"] for case in cases.values()) else "FAIL", cases=cases)
