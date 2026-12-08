from dataclasses import asdict
from types import SimpleNamespace
import json

import numpy as np
import pytest

from dexgym.tasks.direct.bimanual_hoi_s0.supermimic import v1g_evaluate
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.v1g_evaluate import (
    _selected_collider_count,
    FULL_HORIZON, SUBSTEPS, _TrialAudit, _penetration_audit, _score_trial,
)


def test_reward_binding_keeps_baseline_and_continuation_distinct():
    baseline = v1g_evaluate.REWARD_CONFIG
    continuation = v1g_evaluate.R018_REWARD_CONFIG
    assert baseline.wrist_residual_weight == .012
    assert asdict(baseline) | {"wrist_residual_weight": .018} == asdict(continuation)
    assert v1g_evaluate._actor_reward(asdict(baseline)) is baseline
    assert v1g_evaluate._actor_reward(asdict(continuation)) is continuation
    with pytest.raises(ValueError, match="registered V1-G"):
        v1g_evaluate._actor_reward(asdict(baseline) | {"wrist_residual_weight": .02})


def test_historical_v1g_actors_keep_their_saved_reward_config():
    for config in v1g_evaluate.HISTORICAL_REWARDS:
        assert v1g_evaluate._actor_reward(asdict(config)) == config
    assert not v1g_evaluate.REWARD_CONFIG.penalizes_penetration


def _trace_depth_mm(depth_mm, *, substeps=True):
    depth = np.column_stack((np.asarray(depth_mm, dtype=np.float32) / 1000., np.zeros((len(depth_mm), 2))))
    result = {"penetration_m": depth}
    if substeps:
        swept = np.zeros((len(depth), SUBSTEPS, 3), dtype=np.float32)
        swept[:, 3, :] = depth
        result["penetration_substep_m"] = swept
    return result


def test_solved_depth_audit_uses_strict_boundaries_and_resets_at_three_mm():
    trace = _trace_depth_mm([2., 2.5, 5., 4., 3., 4., 4., 4.])
    report = _penetration_audit(trace, 8, native=True)
    assert report["valid_evidence"]
    assert report["immediate_stop_controls"] == []
    assert report["longest_run_above_3_mm"] == 3
    assert report["first_persistent_stop_control"] == 8
    assert report["hand_object_controls_by_grade"] == {
        "at_or_below_2_mm": 1, "above_2_through_3_mm": 2, "above_3_through_5_mm": 5, "above_5_mm": 0,
    }
    assert not report["pass"]


def test_immediate_violation_and_untrustworthy_native_trace():
    trace = _trace_depth_mm([5.01, 0.])
    report = _penetration_audit(trace, 2, native=True)
    assert report["immediate_stop_controls"] == [1]
    assert report["first_persistent_stop_control"] is None
    assert not report["pass"]
    trace["penetration_substep_m"][:] = 0
    assert not _penetration_audit(trace, 2, native=True)["valid_evidence"]
    reduced = _trace_depth_mm([3.2, 3.3, 2.1], substeps=False)
    assert not _penetration_audit(reduced, 3, native=True)["valid_evidence"]
    assert _penetration_audit(reduced, 3, native=False)["pass"]


def test_solver_count_is_measured_without_rounding_warp_clock():
    calls = []
    audit = _TrialAudit(calls.append)
    audit.reset(0)
    for tick in range(SUBSTEPS):
        audit.before_substep(tick)
        audit.after_substep(tick, overflow=False, solver_failure=False)
    assert calls == [0]
    assert audit.reset_calls == 1
    assert audit.completed_resets == 1
    assert audit.solver_substeps == SUBSTEPS
    with pytest.raises(RuntimeError, match="discontinuous"):
        audit.before_substep(1)


def test_complete_trace_requires_all_solver_substeps_and_no_hidden_reset():
    n = FULL_HORIZON
    trace = _trace_depth_mm(np.zeros(n))
    trace.update(
        frame_index=np.arange(n + 1), physical_time_s=np.linspace(0., 24.642698288, n + 1),
        gravity_g=np.asarray(1.), gravity_vector_m_s2=np.array([0., 0., -9.81]),
        reference_end=np.r_[np.zeros(n - 1, dtype=bool), True],
        actual_finger_q=np.zeros((n + 1, 40)), actual_wrist_pose=np.zeros((n + 1, 2, 7)),
        actual_wrist_twist=np.zeros((n + 1, 2, 6)), actual_object_pose=np.zeros((n + 1, 7)),
        actual_object_twist=np.zeros((n + 1, 6)), bounded_action=np.zeros((n, 52)),
        issued_finger_q=np.zeros((n, 40)),
    )
    reference = SimpleNamespace(q_ref=trace["actual_finger_q"], wrist_pose_ref=trace["actual_wrist_pose"],
                                wrist_twist_ref=trace["actual_wrist_twist"],
                                object_twist_ref=trace["actual_object_twist"])
    report = dict(complete=True, observed_control_intervals=n, clock_discontinuities=0,
                  measured_clock_max_error_s=.0027, physics_steps_from_clock=12321, mid_episode_resets=0,
                  unexpected_drops=0, numerical_failure=False, tracking_gate_pass=True)
    layout = SimpleNamespace(object_geom_ids=set(range(_selected_collider_count())))
    audit = SimpleNamespace(reset_calls=1, completed_resets=1, solver_substeps=n * SUBSTEPS)
    pose = trace["actual_object_pose"][0]
    assert _score_trial(trace, report, reference, layout, audit, n, pose, native=False)["pass"]
    audit.solver_substeps -= 1
    audit.reset_calls += 1
    failed = _score_trial(trace, report, reference, layout, audit, n, pose, native=False)
    assert not failed["pass"]
    assert not failed["gates"]["exact_solver_substeps"]
    assert not failed["gates"]["no_mid_episode_resets"]


@pytest.mark.parametrize("training_smoke,smoke_controls,missed,expected", [
    (False, None, False, "PASS"),
    (True, None, False, "INELIGIBLE_TRAINING_SMOKE"),
    (False, 2, False, "SMOKE"),
    (False, None, True, "FAIL"),
])
def test_formal_receipt_counts_all_nominal_and_separate_perturbations(
    tmp_path, monkeypatch, training_smoke, smoke_controls, missed, expected,
):
    metadata = dict(task_version="Task-V1-G", task_fingerprint="fingerprint",
                    actor_architecture={}, iteration=1, training_smoke=training_smoke)
    monkeypatch.setattr(v1g_evaluate, "load_v1g_actor", lambda _: (object(), metadata))
    asset = SimpleNamespace(asset_id="remote")
    reference = SimpleNamespace(object_pose_ref=[np.zeros(7)])
    monkeypatch.setattr(v1g_evaluate, "open_scene", lambda *_: (asset, object(), reference, [0]))
    revision_reward = v1g_evaluate.R018_REWARD_CONFIG
    action_config = v1g_evaluate.ACTION_SCALES
    monkeypatch.setattr(v1g_evaluate, "_bind_actor", lambda *_: ({}, revision_reward, action_config))
    monkeypatch.setattr(v1g_evaluate, "Layout", lambda *_, **__: object())
    monkeypatch.setattr(v1g_evaluate, "geometry_depth", lambda *_: 0.)
    monkeypatch.setattr(v1g_evaluate, "_cohort", lambda _: [
        dict(candidate_index=index, initial_pose_xyzw=[float(index)] * 7)
        for index in range(v1g_evaluate.PERTURBATION_TRIALS)
    ])
    attempts = []

    def attempt(model, reference, starts, actor, device, controls, destination, initial_pose=None, *,
                reward_config, action_config):
        assert reward_config is revision_reward
        assert action_config is v1g_evaluate.ACTION_SCALES
        attempts.append((device, controls, destination.name, initial_pose is None))
        initialized = not (missed and device == "cuda:0" and initial_pose is not None and initial_pose[0] == 0.)
        return dict(initialized=initialized, complete=initial_pose is None, gates={"tracking_precision": True},
                    **{"pass": initial_pose is None})

    monkeypatch.setattr(v1g_evaluate, "_attempt", attempt)
    actor_path = tmp_path / "actor.pt"
    actor_path.touch()
    output = tmp_path / "out"
    args = SimpleNamespace(actor=actor_path, reference=None, qualification=None, output=output,
                           backend="both", warp_device="cuda:0", smoke_controls=smoke_controls)
    record = v1g_evaluate.evaluate(args)
    assert json.loads((output / "acceptance.json").read_text(encoding="utf-8")) == record
    assert record["status"] == expected
    assert record["wrist_residual_weight"] == .018
    assert record["formal_acceptance"] == (expected == "PASS")
    assert len(attempts) == (2 if smoke_controls else 2 * (5 + v1g_evaluate.PERTURBATION_TRIALS))
    assert all(row[3] for row in attempts[:2 if smoke_controls else 10])
    if not smoke_controls:
        assert record["nominal_totals"]["warp"]["passed"] == 5
        assert record["perturbations"]["totals"]["warp"]["passed"] == 0
        assert record["perturbations"]["executed_all"] == (not missed)
