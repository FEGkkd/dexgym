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
                    reference_ranges=[[5, 80]])
    (root / "manifest.json").write_text(json.dumps(metadata))
    checkpoint = tmp_path / "model.pt"
    checkpoint.write_bytes(b"weights")
    checkpoint.with_suffix(".json").write_text(json.dumps({"checkpoint_sha256": audit.digest(checkpoint)}))
    params = SimpleNamespace(count=10, usefulness_cases=24, manifest=manifest, replay=[root], split="qualification",
                             candidate=[f"D0={checkpoint}"], primary=None, historical=[], no_default_historical=True,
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
