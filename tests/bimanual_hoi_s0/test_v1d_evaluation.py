"""Check failure denominators and shared time axes used by policy qualification."""

from dataclasses import dataclass
import json
from types import SimpleNamespace

import numpy as np
import pytest

from dexgym.tasks.direct.bimanual_hoi_s0 import ppo_evaluate
from dexgym.tasks.direct.bimanual_hoi_s0.ppo_evaluate import compare_traces, relative_pose, summarize


def trajectory(solved, planned=1232, error_m=0.):
    obj = np.zeros((planned + 1, 7))
    obj[:, 6] = 1.
    wrist = np.repeat(obj[:, None], 2, axis=1)
    reference = SimpleNamespace(object_pose_ref=obj, wrist_pose_ref=wrist, object_twist_ref=np.zeros((planned + 1, 6)),
                                q_ref=np.zeros((planned + 1, 40)))
    actual = obj[:solved + 1].copy()
    actual[1:, 0] += error_m
    trace = dict(frame_index=np.arange(solved + 1), physical_time_s=np.arange(solved + 1) * .02,
                 actual_object_pose=actual, actual_wrist_pose=wrist[:solved + 1], actual_object_twist=np.zeros((solved + 1, 6)),
                 actual_finger_q=np.zeros((solved + 1, 40)),
                 issued_wrist_pose=wrist[1:solved + 1], gravity_g=np.asarray(1.),
                 contact_fraction=np.zeros((solved, 2, 6)), target_contact=np.ones((solved, 2, 6), dtype=bool),
                 contact_peak_normal_n=np.zeros((solved, 2, 6)), penetration_m=np.zeros((solved, 3)),
                 bounded_action=np.zeros((solved, 52)), dropped=np.zeros(solved, dtype=bool))
    return trace, reference


def test_failure_prefix_cannot_report_full_axis_rmse_or_pass():
    trace, reference = trajectory(24, error_m=.001)
    result = summarize(trace, reference, 1232, dict(frame_index=24, dropped=True))
    assert result["observed_time_metrics"]["object"]["position_mm"]["rms"] == pytest.approx(1.)
    assert result["reference_coverage"] == pytest.approx(24 / 1232)
    assert result["full_time_metrics"] is None
    assert result["qualified_full_motion"] is False
    assert result["actual_duration_s"] == pytest.approx(.48)
    json.dumps(result, allow_nan=False)


def test_full_motion_uses_all_control_intervals_and_physical_time():
    trace, reference = trajectory(1232, error_m=.001)
    result = summarize(trace, reference, 1232)
    assert result["qualified_full_motion"]
    assert result["full_time_metrics"]["object"]["position_mm"]["samples"] == 1232
    assert result["actual_duration_s"] == pytest.approx(24.64)
    trace["physical_time_s"][-1] += .02
    assert not summarize(trace, reference, 1232)["qualified_full_motion"]


def test_paired_errors_use_shared_observed_frames_and_reject_shifted_timeline():
    before, reference = trajectory(24, error_m=.008)
    after, _ = trajectory(60, error_m=.003)
    lhs, rhs = summarize(before, reference, 1232), summarize(after, reference, 1232)
    metrics = compare_traces(before, after, lhs, rhs)
    assert metrics["matched_observed_intervals"] == 24
    assert metrics["matched_position_rmse_improvement_mm"] == pytest.approx(5.)
    after["frame_index"] += 1
    with pytest.raises(ValueError, match="identical reference frames"):
        compare_traces(before, after, lhs, rhs)


def test_relative_object_pose_in_each_hand_frame():
    anchor = np.array([[[1, 0, 0, 0, 0, 0, 1], [0, 2, 0, 0, 0, np.sqrt(.5), np.sqrt(.5)]]])
    target = np.array([[[2, 3, 0, 0, 0, 0, 1]]])
    np.testing.assert_allclose(relative_pose(anchor, target)[..., :3], [[[1., 3., 0.], [1., -2., 0.]]])


def test_fixed_windows_skip_unqualified_starts_and_pair_others(tmp_path, monkeypatch):
    @dataclass(frozen=True)
    class TestConfig:
        horizon: int = 10

    env = SimpleNamespace(config=TestConfig(), reference=SimpleNamespace(sha256="reference"))
    actor = object()
    checkpoint = tmp_path / "evidence_for_config.pt"
    checkpoint.write_bytes(b"fixture only")
    monkeypatch.setattr(ppo_evaluate, "prepare_evaluation", lambda args: (env, actor, {"update": 150}, np.array([1, 2])))
    ran = []

    def rollouts(_, start, horizon, policy):
        ran.append((start, policy))
        done = horizon if policy is actor else 5
        trace, reference = trajectory(done, planned=horizon, error_m=.005 if policy is actor else .025)
        return trace, summarize(trace, reference, horizon), None

    monkeypatch.setattr(ppo_evaluate, "physical_case", rollouts)
    result = ppo_evaluate.evaluate_windows(SimpleNamespace(horizon=10, checkpoint=checkpoint, suite=False,
                                                          output=tmp_path / "windows", fixed_starts=[1, 3, 2]))
    assert ran == [(1, None), (1, actor), (2, None), (2, actor)]
    assert result["attempted_starts"] == [1, 2] and result["skipped_windows"] == 1
    assert result["skipped_starts"][0]["start_frame"] == 3
    assert result["successful_by_policy"] == 2 and result["successful_by_zero"] == 0
    assert result["requested_window_success_fraction"] == pytest.approx(2 / 3)
