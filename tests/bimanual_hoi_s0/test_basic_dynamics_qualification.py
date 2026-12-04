"""Causal and split checks for the independent V1-E.3 evaluation path."""

import json
from types import SimpleNamespace

import pytest
import torch

from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.basic_dynamics import qualification as audit


def test_open_loop_consumes_one_measured_start_and_advances_issued_wrist_history():
    window = {
        "x": torch.full((2, 3, 134), 100.),
        "x1": torch.full((2, 3, 134), 200.),
        "aux": torch.full((2, 3, 24), 300.),
        "u": torch.zeros((2, 3, 64)),
        "sim": torch.zeros((2, 10)),
        "mask": torch.ones((2, 3), dtype=torch.bool),
    }
    window["x"][:, 0] = 0.
    window["aux"][:, 0] = 1.
    window["u"][..., 0] = 1.
    window["u"][:, :, 40] = torch.tensor([2., 3., 4.])

    def step(state, issued, previous, context):
        following = state.clone()
        following[:, 0] += issued[:, 0] + previous[:, 0] + context[:, 0]
        return following

    forecast = audit.open_loop(step, window, batch_size=1)
    assert forecast[:, :, 0].tolist() == [[2., 5., 9.], [2., 5., 9.]]
    window["x"][:, 1:] = torch.nan
    window["x1"].fill_(torch.nan)
    window["aux"][:, 1:] = torch.nan
    torch.testing.assert_close(audit.open_loop(step, window, batch_size=2), forecast)


def test_matched_windows_bind_real_arms_and_stop_before_following_reset():
    axes = torch.arange(4, dtype=torch.float32)
    n, horizon = 2, 8
    start = torch.zeros((n, 4, 134))
    start[..., 0] = axes
    commands = torch.zeros((n, horizon, 4, 64))
    commands[..., 0] = axes
    good = torch.zeros((n, horizon, 4, 5), dtype=torch.bool)
    good[..., 0] = True
    good[1, 2, 2, 1] = True
    points = torch.zeros((n, horizon, 4, 2, 6))
    points[0, :, :, 1, 0] = 1.
    branch = dict(start=start, state=start[:, None].expand(-1, horizon, -1, -1),
                  issued=commands, physical_flags=good, solver_match=torch.ones((n, 4), dtype=torch.bool),
                  initial_contact=points[:, 0, 0], contact=points,
                  auxiliary=torch.zeros((n, 4, 24)), direction_id=torch.arange(n),
                  episode=torch.tensor([102, 103]), start_frame=torch.tensor([31, 60]),
                  raw=torch.zeros((n, horizon, 4, 52)))
    result = audit._contact_window(branch, torch.zeros((1, 10)), (2, 3))
    assert result["arm"].tolist() == [2, 3, 2, 3]
    assert result["u"][:, 0, 0].tolist() == [2., 3., 2., 3.]
    assert result["current_contact_mode"][:, 0].tolist() == [2, 2, 0, 0]
    assert result["mask"].sum(-1).tolist() == [8, 8, 2, 8]
    assert result["cursor"][:, 1].tolist() == [32, 32, 61, 61]


def test_freeze_rejects_used_or_mismatched_artifact_paths(tmp_path):
    manifest = tmp_path / "split.json"
    manifest.write_text(json.dumps({"splits": {"qualification": {"reference_ranges": [[5, 80]]}}}))
    root = tmp_path / "replay"
    root.mkdir()
    metadata = dict(status="PASS", split="qualification", split_manifest_sha256=audit.digest(manifest),
                    reference_ranges=[[5, 80]], run_id=0, episode_prefix=audit.episode_prefix("qualification", 0))
    (root / "manifest.json").write_text(json.dumps(metadata))
    checkpoint = tmp_path / "model.pt"
    checkpoint.write_bytes(b"weights")
    checkpoint.with_suffix(".json").write_text(json.dumps({"checkpoint_sha256": audit.digest(checkpoint)}))
    params = SimpleNamespace(count=10, usefulness_cases=24, manifest=manifest, replay=[root], split="qualification",
                             candidate=[f"D0={checkpoint}"], cold_replay=[], primary=None, historical=[],
                             no_default_historical=True,
                             contact_data=None, registration=tmp_path / "registration.json", seed=49)
    registration = audit.freeze(params)
    assert registration["primary"] == "D0"
    assert registration["protocol"]["prediction_p95"]["4"]["object_rotation_deg"] == 5
    with pytest.raises(FileExistsError):
        audit.freeze(params)
    checkpoint.write_bytes(b"changed weights")
    with pytest.raises(ValueError, match="Frozen bytes changed"):
        audit._verified(registration["candidates"]["D0"]["checkpoint"])


def test_contact_switch_uses_measured_labels_and_keeps_unknown_initial_load_separate():
    window = dict(x=torch.zeros((3, 2, 134)), mask=torch.tensor([[1, 1], [1, 1], [1, 0]], dtype=torch.bool),
                  current_contact_mode=torch.tensor([[0, 0], [0, 0], [1, 1]]),
                  current_contact_known=torch.tensor([[0, 1], [1, 1], [1, 1]], dtype=torch.bool),
                  contact_mode=torch.tensor([[1, 1], [0, 2], [1, 0]]),
                  contact_label_valid=torch.tensor([[1, 1], [1, 1], [1, 0]], dtype=torch.bool))
    cohorts = audit._cohorts(window, 2)
    assert cohorts["initial_mode_unknown"].tolist() == [True, False, False]
    assert cohorts["contact_switch"].tolist() == [False, True, False]
    assert cohorts["last_interval_right"].tolist() == [False, True, False]
    assert not any(name.startswith("end_") for name in cohorts)


def test_cold_registration_allows_shared_held_out_intervals_and_rejects_namespace_reuse(tmp_path):
    manifest = tmp_path / "split.json"
    manifest.write_text(json.dumps({"splits": {"qualification": {"reference_ranges": [[5, 80]]}}}))
    releases = [tmp_path / name for name in ("mixed", "cold")]
    for run_id, path in enumerate(releases):
        path.mkdir()
        metadata = dict(status="PASS", split="qualification", split_manifest_sha256=audit.digest(manifest),
                        reference_ranges=[[5, 80]], run_id=run_id,
                        episode_prefix=audit.episode_prefix("qualification", run_id))
        (path / "manifest.json").write_text(json.dumps(metadata))
    checkpoint = tmp_path / "model.pt"
    checkpoint.write_bytes(b"weights")
    training = checkpoint.with_suffix(".json")
    training.write_text(json.dumps({"checkpoint_sha256": audit.digest(checkpoint),
                                   "identity": {"train": [{"manifest_sha256": "training-run",
                                                             "episode_prefix": audit.episode_prefix("train", 0)}],
                                                "development": []}}))
    args = SimpleNamespace(count=16, usefulness_cases=24, manifest=manifest, replay=releases[:1], split="qualification",
                           candidate=[f"D0={checkpoint}"], cold_replay=releases[1:], primary=None, historical=[],
                           no_default_historical=True, contact_data=None,
                           registration=tmp_path / "cold_registration.json", seed=49)
    frozen = audit.freeze(args)
    assert frozen["replay"][0]["path"] == str(releases[0] / "manifest.json")
    assert frozen["cold_replay"][0]["path"] == str(releases[1] / "manifest.json")
    args.cold_replay = releases[:1]
    with pytest.raises(ValueError, match="share a physical episode namespace"):
        audit.freeze(args)
    args.cold_replay = releases[1:]
    ancestry = dict(manifest_sha256="renamed-cold-release", episode_prefix=audit.episode_prefix("qualification", 1))
    training.write_text(json.dumps({"checkpoint_sha256": audit.digest(checkpoint),
                                   "identity": {"train": [ancestry], "development": []}}))
    with pytest.raises(ValueError, match="Candidate ancestor used an independent evaluation release"):
        audit.freeze(args)


def test_cold_checks_all_valid_rows_and_binds_actual_episode_namespace():
    prefix = audit.episode_prefix("qualification", 1)
    scene = dict(reference_sha256="reference", scene_sha256="scene", mesh_sha256={"mesh": "hash"},
                 teacher_sha256="teacher")
    run = SimpleNamespace(root="cold", sim=torch.ones((2, 10)),
                          meta=dict(scene, reference_ranges=[[5, 80]], episode_prefix=prefix, run_id=1),
                          data=dict(episode_id=torch.tensor([[prefix, prefix + 1], [prefix, prefix + 3]]),
                                    valid=torch.tensor([[True, True], [True, False]]),
                                    distribution=torch.tensor([[2, 2], [2, 0]])))
    audit._check_continuous_run(run, "qualification", [(5, 80)], scene, torch.ones(10), cold=True)
    run.data["distribution"][1, 0] = 0
    with pytest.raises(ValueError, match="valid non-cold control"):
        audit._check_continuous_run(run, "qualification", [(5, 80)], scene, torch.ones(10), cold=True)
    run.data["distribution"][1, 0] = 2
    run.data["episode_id"][1, 0] = audit.episode_prefix("qualification", 0)
    with pytest.raises(ValueError, match="outside its physical namespace"):
        audit._check_continuous_run(run, "qualification", [(5, 80)], scene, torch.ones(10), cold=True)


def test_supplemental_schedule_enumerates_single_and_coupled_axes():
    from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.basic_dynamics.qualification import (
        all_directions_diagnostic_schedule,
    )

    vectors = torch.zeros((60, 52))
    candidate = {"contact_fraction": torch.ones((32, 2, 6)), "source_world": torch.arange(32)}
    groups = [(0, None, candidate), (1, None, candidate)]
    visited = [(len(rows), axis) for _, rows, axis in all_directions_diagnostic_schedule(groups, vectors, 20)]
    assert all(0 < count <= 20 for count, _ in visited)
    assert torch.cat([axis for _, axis in visited]).tolist() == [i % 60 for i in range(64)]
