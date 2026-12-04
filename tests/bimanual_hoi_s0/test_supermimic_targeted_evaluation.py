import json

import numpy as np
import pytest
import torch

from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.basic_dynamics.targeted_evaluation import (
    POSE_CHANNELS, analyze, episode_interval, evaluate_finite_interventions, evaluate_motion, physical_groups,
)
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.basic_dynamics.targeted_video import select_cases


def _packed(count, horizon):
    result = np.zeros((count, horizon, 134), dtype=np.float32)
    result[..., 119:128] = np.eye(3).ravel()
    return result


def _tape():
    count, horizon = 7, 8
    starts = np.array([16, 16, 20, 20, 23, 31, 45])
    episode = np.array([7, 7, 7, 8, 9, 10, 11])
    source = np.array([1, 1, 0, 2, 3, 1, 1])
    modes = np.array([[3, 3, 2, 2], [3, 3, 2, 2], [2, 2, 0, 2], [2, 2, 2, 2],
                      [3, 3, 3, 3], [0, 1, 0, 1], [2, 2, 2, 2]], dtype=np.int8)
    mask = np.ones((count, horizon), dtype=bool)
    label = mask.copy()
    label[-1, 0] = False
    measured = _packed(count, horizon)
    measured[:, :, 128] = .03
    measured[:, :, 131] = .75
    return dict(mask=mask, run_id=np.zeros(count, dtype=int), episode_id=np.tile(episode[:, None], (1, horizon)),
                cursor=starts[:, None] + np.arange(horizon), current_contact_mode=np.tile(source[:, None], (1, horizon)),
                current_contact_known=mask.copy(), end_contact_mode=np.tile(modes, (1, 2)),
                contact_label_valid=label, initial=_packed(count, 1)[:, 0], measured=measured)


def test_interleaved_windows_cluster_by_true_episode():
    repeated = np.array([0] * 15 + [1])
    observed = np.array([0.] * 15 + [10.])
    result = episode_interval(observed, repeated, draws=300, seed=19, statistic=None, baseline=np.zeros(16))
    assert result["paired_windows"] == 16
    assert result["distinct_physical_episodes"] == 2
    assert result["estimate"] == 10. / 16
    assert result["ci95"] == [0., 10.]
    assert episode_interval(observed, repeated * 0, draws=300, seed=19)["ci95"] is None


def test_contact_onset_requires_endpoint_evidence_and_deduplicates():
    tape = _tape()
    forecast = tape["measured"].copy()
    forecast[..., 131] *= .5
    evaluation, archive = evaluate_motion(tape, {"baseline": forecast}, "baseline", draws=20, seed=20)
    group = evaluation["1"]["groups"]["right_onset_first"]
    assert group["observed_windows"] == 3
    assert group["scored_windows"] == 2
    assert group["distinct_physical_episodes"] == 1
    assert group["models"]["baseline"]["right_onset_delta_omega_rad_s"]["bias_prediction_minus_measured"]["estimate"] == -.375
    assert archive["row"].tolist() == [0, 2]
    h4 = evaluation["4"]["groups"]
    assert h4["load_transfer"]["scored_windows"] == 2
    assert h4["right_stable"]["scored_windows"] == 1
    intervals = dict(tape, contact_mode=tape["end_contact_mode"])
    del intervals["end_contact_mode"]
    groups, source = physical_groups(intervals, 1)
    assert source == "whole_interval_contact_proxy"
    assert "right_onset_first" not in groups
    assert groups["interval_proxy/right_onset_first"].sum() == 3
    tape["episode_id"][0, 2] = 123
    with pytest.raises(ValueError, match="crosses"):
        physical_groups(tape, 4)


def test_exact_intervention_pairing_and_effect_direction():
    tape = _tape()
    ids = np.array([0, 0, 3, 3])
    tape = {key: value[ids].copy() for key, value in tape.items()}
    tape["arm"] = np.array([2, 3, 2, 3])
    tape["source_case"] = np.array([0, 0, 1, 1])
    tape["direction_id"] = np.array([6, 6, 6, 6])
    tape["issued"] = np.zeros((4, 8, 64), dtype=np.float32)
    tape["issued"][::2, 0, 12] = .03
    tape["measured"][::2, :, 116] = .004
    tape["initial"][2, 0] = 1.  # Pair remains registered but wrong restored bytes exclude it.
    reverse = tape["measured"].copy()
    reverse[:, :, 116] *= -1
    responses = evaluate_finite_interventions(tape, {"baseline": reverse, "candidate": tape["measured"]}, None,
                                              "baseline", draws=20, seed=123)
    paired = responses["4"]["all"]["all"]["position_mm"]
    assert paired["registered_pairs"] == 2
    assert paired["mismatched_packed_start"] == 1
    assert paired["physical_pairs"] == 1
    assert paired["models"]["baseline"]["direction_agreement"]["estimate"] == 0.
    assert paired["models"]["candidate"]["paired_delta_direction_vs_baseline"]["estimate"] == 1.


def test_movie_uses_real_events_and_keeps_the_failure_witness():
    tape = _tape()
    forecast = tape["measured"].copy()
    forecast[5, 3, 116] = .03
    clips, counts = select_cases(tape, forecast, np.zeros(7, dtype=bool))
    events = {name: (row, tick) for name, row, tick in clips}
    assert counts["right_contact_establishment"] == 2
    assert events["right_stable_push"] == (3, 1)
    assert events["contact_switch_failure"] == (5, 1)
    assert len(events) == 5


def test_locked_tape_analysis_keeps_role_and_checkpoint_identity(tmp_path):
    source, output = tmp_path / "locked", tmp_path / "metrics"
    (source / "predictions").mkdir(parents=True)
    output.mkdir()
    tape = _tape()
    torch.save({"continuous": {key: torch.from_numpy(value) for key, value in tape.items()}}, source / "physical_tapes.pt")
    torch.save({"continuous": torch.from_numpy(tape["measured"])}, source / "predictions" / "locked.pt")
    distributions = {str(h): {"predictors": {"all": {channel: {"p95": 0.} for channel in POSE_CHANNELS}}} for h in (1, 2, 4, 8)}
    (source / "qualification.json").write_text(json.dumps(dict(
        split="qualification", status="PASS", policy_updates=0, critic_updates=0, source_episodes={"continuous": 5},
        primary="locked", models={"locked": dict(status="COMPARED", update=3000, checkpoint_sha256="receipt",
                                                 predictions={"continuous": distributions})})), encoding="utf-8")
    result = analyze(source, "unseen_stage", {"E4 locked": "locked", "D0-14k": "d0_14k"}, "D0-14k", output, draws=20, seed=1)
    assert result["role"] == "unseen_stage"
    assert result["missing_models"] == ["D0-14k"]
    assert result["source_checkpoints"]["E4 locked"]["sha256"] == "receipt"
    assert result["matching_baseline"] is None
    with np.load(output / "onset_h1_unseen_stage_continuous.npz", allow_pickle=False) as data:
        np.testing.assert_array_equal(data["prediction/E4 locked"], data["measured_delta"])
    with pytest.raises(ValueError, match="split"):
        analyze(source, "development", {"E4 locked": "locked"}, "D0-14k", output, draws=20, seed=1)
