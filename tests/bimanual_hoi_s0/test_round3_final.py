"""Independent trajectory checks for the held-out long-run acceptance."""

import numpy as np

from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.round3_final import quality


def test_round3_full_trace_uses_measured_rmse_and_p95(tmp_path):
    path = tmp_path / "trial.npz"
    controls = 1232
    row = dict(trace=path.name, complete=True, survived=controls, numerical=False, drops=0)
    arrays = dict(frame_index=np.arange(controls + 1),
                  position_mm=np.r_[999., np.full(controls, 14.)], rotation_deg=np.r_[999., np.full(controls, 10.)],
                  penetration_m=np.zeros((controls, 3)), bounded_action=np.zeros((controls, 52)),
                  overflow=np.zeros(controls, dtype=bool), dropped=np.zeros(controls, dtype=bool))
    np.savez(path, **arrays)
    assert quality(tmp_path, row, controls)["passed"]
    arrays["rotation_deg"][1:] = 16.
    np.savez(path, **arrays)
    result = quality(tmp_path, row, controls)
    assert result["gates"]["complete"] and not result["gates"]["precision"]
    arrays["rotation_deg"][1:] = 10.
    arrays["penetration_m"][731:734, 0] = .0031
    np.savez(path, **arrays)
    result = quality(tmp_path, row, controls)
    assert result["gates"]["precision"] and not result["gates"]["penetration"]
