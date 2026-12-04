import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.basic_dynamics import figures, visualize


_PATH = (Path(__file__).resolve().parents[2] / "docs/bimanual_hoi_s0/v1e3/independent_review.py")
_SPEC = importlib.util.spec_from_file_location("v1e3_review", _PATH)
review = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(review)


def _states(rows, ticks):
    values = np.zeros((rows, ticks, 134), dtype=np.float32)
    values[..., 86:104] = np.tile(np.eye(3, dtype=np.float32).flatten(), 2)
    values[..., 119:128] = np.eye(3, dtype=np.float32).flatten()
    return values


def _synthetic_trace(rows=4):
    measured = _states(rows, 5)
    learned = measured.copy()
    learned[1, 4, 116] = .021
    commands = np.zeros((rows, 4, 64), dtype=np.float32)
    commands[..., 46:] = np.tile(np.eye(3, dtype=np.float32).flatten(), 2)
    mode = np.zeros((rows, 4), dtype=np.uint8)
    mode[0], mode[1] = 1, 2
    labels = np.zeros((rows, 4), dtype=np.int32)
    labels[0], labels[1] = 1 << visualize.EVENTS.index("rotation"), 1 << visualize.EVENTS.index("translation")
    labels[-1, 2] = 1 << visualize.EVENTS.index("release")
    return dict(actual_state=measured, predicted_state=learned, valid_mask=np.ones((rows, 4), dtype=bool),
                contact_label_valid=np.ones((rows, 4), dtype=bool), contact_mode=mode, contact_events=labels,
                run_id=np.ones(rows, dtype=np.int64), episode_id=np.arange(rows), start_id=np.arange(rows),
                cursor=np.arange(rows), issued_command=commands)


def test_curated_cases_include_worst_and_a_passing_case_and_label_missing_motion():
    data = _synthetic_trace()
    chosen, report = visualize.select_cases(data)
    cases = {label: row for label, row, _ in chosen}
    assert cases["worst_h4_failure"] == 1
    assert cases["left_only_push"] == 0
    assert cases["right_only_push"] == 1
    assert cases["release"] == 3
    assert cases["within_h4_limits"] != 1
    assert "establishment" in report["missing_categories"]
    assert report["observed_h4_failed"] == 1
    data["predicted_issued_command"] = data["issued_command"].copy()
    data["predicted_issued_command"][0, 0, 1] = 1.
    with pytest.raises(ValueError, match="different issued commands"):
        visualize.validate_trace(data)


def test_actual_forecast_reuses_only_initial_measurement_and_real_command_tape():
    raw = _synthetic_trace(24)
    obs = torch.from_numpy(raw["actual_state"][:, :-1].copy())
    obs[:, 1:, 116] = 5.
    prev = torch.zeros((24, 4, 24))
    commands = torch.from_numpy(raw["issued_command"])
    commands[0, :, 2] = .1
    batch = dict(x=obs, x1=torch.from_numpy(raw["actual_state"][:, 1:]), sim=torch.zeros((24, 10)),
                 aux=prev, mask=torch.from_numpy(raw["valid_mask"]), u=commands,
                 cursor=torch.arange(4).expand(24, -1), run_id=torch.from_numpy(raw["run_id"]),
                 episode_id=torch.arange(24)[:, None].expand(-1, 4), start_id=torch.arange(24),
                 contact_mode=torch.from_numpy(raw["contact_mode"]), contact_events=torch.from_numpy(raw["contact_events"]),
                 contact_label_valid=torch.from_numpy(raw["contact_label_valid"]))
    data = SimpleNamespace(split="qualification", fixed_windows=lambda *args: batch)

    class Delta(torch.nn.Module):
        def forward(self, current, issued, auxiliary, sim):
            following = current.clone()
            following[:, 116] = current[:, 116] + issued[:, 2]
            return following

    first = visualize.export_trace(Delta(), data, horizon=4, windows=24)
    obs[:, 1:, 116] = 25.
    prev[:, 1:] = 27.
    second = visualize.export_trace(Delta(), data, horizon=4, windows=24)
    assert np.array_equal(first["predicted_state"], second["predicted_state"])
    assert np.isclose(first["predicted_state"][0, -1, 116], .4)


def test_reviewer_computes_rotation_geodesic_and_rejects_wrong_denominators():
    raw = _synthetic_trace()
    unknown = np.zeros((4, 4), dtype=bool)
    tape = {"initial": raw["actual_state"][:, 0], "issued": raw["issued_command"], "mask": raw["valid_mask"],
            "measured": raw["actual_state"][:, 1:], "cursor": np.broadcast_to(np.arange(4), (4, 4)),
            "episode_id": np.broadcast_to(np.arange(4)[:, None], (4, 4)), "contact_label_valid": unknown,
            "current_contact_mode": np.zeros((4, 4)), "current_contact_known": unknown,
            "end_contact_mode": np.zeros((4, 4))}
    model = raw["predicted_state"][:, 1:]
    model[0, -1, 119:128] = np.diag((-1., -1., 1.)).flatten()
    length, angle = review._object_pose_errors(tape["measured"][:, -1], model[:, -1])
    assert np.isclose(length[1], 21.)
    assert angle[0] == 180.
    groups = review._cohort_masks(tape, 4)
    denoms = {name: int(mask.sum()) for name, mask in groups.items()}
    scores = {name: {"object_position_mm": review._summary(length[mask]),
                     "object_rotation_deg": review._summary(angle[mask])}
              for name, mask in groups.items()}
    row = {"denominators": denoms.copy(), "source_episodes": denoms.copy(), "predictors": scores, "pose_pass": False}
    measured = review.audit_prediction({"continuous": tape}, {"continuous": model}, {"continuous": {"4": row}})
    assert measured["continuous"]["4"]["object_rotation_deg"]["p95"] > 150.
    row["denominators"]["all"] += 1
    with pytest.raises(ValueError, match="wrong physical count"):
        review.audit_prediction({"continuous": tape}, {"continuous": model}, {"continuous": {"4": row}})


def test_plot_reads_actual_qualification_layout_and_preserves_missing_data():
    data = {"continuous": {"4": {"predictors": {"all": {"object_position_mm": {"p95": .75}}}}},
            "contact_stress": {"4": {"predictors": {"start_left": {"object_position_mm": {"p95": 2.}}}}}}
    assert figures._group_value(data, 4, "continuous", "all", "object_position_mm") == .75
    assert figures._group_value(data, 4, "stress", "start_left", "object_position_mm") == 2.
    assert figures._group_value(data, 4, "stress", "start_right", "object_position_mm") is None


def test_gradient_audit_proves_plus_minus_sign_from_persisted_states(tmp_path):
    from scipy.spatial.transform import Rotation

    rows = 3
    physical = _states(rows * 2, 1)
    physical[0::2, 0, 116] = .001
    physical[1::2, 0, 116] = -.001
    physical[0::2, 0, 119:128] = Rotation.from_rotvec([0., 0., .002]).as_matrix().flatten()
    physical[1::2, 0, 119:128] = Rotation.from_rotvec([0., 0., -.002]).as_matrix().flatten()
    truth = {"object_position": torch.tensor([[.02, 0., 0.]]).repeat(rows, 1),
             "object_rotation": torch.tensor([[0., 0., .04]]).repeat(rows, 1)}
    direction = torch.tensor([0, 20, 52])
    archive = dict(
        episode=torch.arange(rows), direction_id=direction, epsilon=torch.full((rows,), .05),
        raw_action_jvp={key: value[None] for key, value in truth.items()},
        horizons={"1": {
            "eligible": torch.ones(rows, dtype=torch.bool), "truth": truth,
            "strong": {key: torch.ones(rows, dtype=torch.bool) for key in truth},
            "noise": {key: torch.zeros_like(value) for key, value in truth.items()},
        }},
    )
    path = tmp_path / "gradients.pt"
    torch.save(archive, path)
    groups = {label: {key: dict(compared=rows if label == "all" else 1, direction_agreement=1., cosine_median=1.)
                      for key in truth} for label in ("all", "left", "right", "multi")}
    report = {"horizons": {"1": {"eligible": rows, "groups": groups, "pass": False}}}
    tape = {"contact_perturbed": dict(measured=physical, episode_id=np.repeat(np.arange(rows), 2)[:, None],
                                      source_case=np.repeat(np.arange(rows), 2), arm=np.tile((2, 3), rows))}
    result = review.audit_gradients(path, report, tape)
    assert result["1"]["channels"]["object_position"]["all"]["direction_agreement"] == 1.
    tape["contact_perturbed"]["measured"] = physical.reshape(rows, 2, 1, 134)[:, ::-1].reshape(rows * 2, 1, 134)
    with pytest.raises(ValueError, match="disagrees with measured plus/minus"):
        review.audit_gradients(path, report, tape)
