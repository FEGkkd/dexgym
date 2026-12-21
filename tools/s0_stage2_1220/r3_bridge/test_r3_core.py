"""Offline regression of the full measured-joints + camera -> R3 command path.

From ~/dexgym/tools/s0_stage2_1220 run
    bash cpu.sh r3_bridge/test_r3_core.py --steps 20
    bash cpu.sh r3_bridge/test_r3_core.py
"""
import argparse
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np


def replay(steps, diagnose=False):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from r3_core import Core, LAB, MODEL
    import mujoco as mj

    core = Core()
    data = LAB / "field_1000"
    # Cross-check named joints against the independent actuator transmissions.
    m = mj.MjModel.from_xml_path(str(MODEL))
    arm = [f"Joint{j}_{s}_position" for s in "LR" for j in range(1, 8)]
    hand = [f"{s}_{f}{j}" for s in "lr" for f in ("THJ", "FFJ", "MFJ", "RFJ", "LFJ") for j in range(4)]
    for actuators, names, cols in ((arm, core.arm_names, core.arm_qpos),
                                   (hand, core.hand_names, core.hand_qpos)):
        joints = [int(m.actuator_trnid[m.actuator(n).id, 0]) for n in actuators]
        if tuple(m.joint(j).name for j in joints) != names:
            raise AssertionError("Unexpected actuator map")
        np.testing.assert_array_equal(m.jnt_qposadr[joints], cols)
    print(json.dumps(dict(arm_qpos=core.arm_qpos.tolist(), hand_qpos=core.hand_qpos.tolist())), flush=True)
    with np.load(data / "motion.npz", allow_pickle=False) as z:
        # Camera.read captured q[k] before issuing action[k]. Drop the post-roll row.
        q = z["q"]
        if q.shape != (core.total + 1, m.nq):
            raise ValueError("Unexpected motion log")
        arms, hands = q[:steps, core.arm_qpos], q[:steps, core.hand_qpos]
        log_idx = z["k"]
        del q
    with np.load(data / "camera.npz", allow_pickle=False) as z:
        pc, idx = z["pc"], z["idx"]
    np.testing.assert_array_equal(idx, log_idx)
    if (pc.shape != (len(idx), 1024, 6) or pc.dtype != np.float32 or idx.ndim != 1
            or not len(idx) or idx[0] != 0 or np.any(np.diff(idx) <= 0) or idx[-1] >= core.total):
        raise ValueError("Unexpected camera log")
    packets = np.searchsorted(idx, np.arange(steps), side="right") - 1
    rows, ms = [], []
    for k, j in enumerate(packets):
        start = perf_counter()
        row = core.step(arms[k], hands[k], pc[j])
        ms.append(1000 * (perf_counter() - start))
        if row["step"] != k + 1 or row["wrist"].shape != (2, 7):
            raise AssertionError("Bad tick or wrist")
        rows.append(row)
    if steps == core.total:
        try:
            core.step(arms[-1], hands[-1], pc[-1])
        except RuntimeError:
            pass
        else:
            raise AssertionError("Unexpected step past end")
    # Confirm reference->TCP inversion and exercise the isolated analytic scan.
    expected_tcp = np.stack([core._bridge.fk(s, arms[0].reshape(2, 7)[s]) for s in range(2)])
    np.testing.assert_allclose(core.tcp_targets(core.wrists(arms[0])), expected_tcp, rtol=0, atol=1e-7)
    ik = core.check_ik(arms[0], rows[0]["cmd"][:14].reshape(2, 7))
    core.reset()
    again = core.step(arms[0], hands[0], pc[0])
    for key in rows[0]:
        np.testing.assert_array_equal(rows[0][key], again[key])

    # The original policy observations/actions are opened only after inference.
    errors, exact, first_diff = {}, {}, {}
    with np.load(data / "commands.npz", allow_pickle=False) as z:
        for key, width in (("x", 667), ("goal", 7), ("action", 52), ("cmd", 54)):
            actual = np.stack([row[key] for row in rows])
            expected = z[key][:steps]
            if actual.shape != (steps, width) or expected.shape != actual.shape:
                raise AssertionError(f"Bad shape for {key}")
            delta = abs(actual - expected)
            if not np.isfinite(delta).all():
                raise AssertionError(f"Nonfinite {key}")
            errors[key] = float(delta.max())
            exact[key] = bool(np.array_equal(actual, expected))
            if not exact[key]:
                k, col = np.argwhere(delta != 0)[0]
                first_diff[key] = dict(step=int(k + 1), col=int(col), delta=float(delta[k, col]))
        if diagnose:
            delta=np.abs(np.stack([r["x"] for r in rows])-z["x"][:steps])
            # Independent of the first pass. Feed recorded CPU inputs ONLY in the
            # second, numerical unit test, never in live/replay or timing.
            import torch
            core.reset()
            xs,goals=z['x'],z['goal']
            ref_acts=z['action'][:steps]
            matched=np.stack([core._net.step(torch.tensor(xs[i:i+1],dtype=torch.float32),
                       torch.tensor(goals[i:i+1],dtype=torch.float32),pc[j])[0].numpy()
                       for i,j in enumerate(packets)])
            where=np.unravel_index(delta.argmax(),delta.shape)
            # previous_control = 40 + 18 + 12 + 52 + 52, gravity last.
            print(json.dumps(dict(backend=core.backend,device=core.device,
                    max_input_delta={k:float(delta[:,a:b].max()) for k,a,b in
                    [('measured_ref_tracking',0,490),('prev_cmd',490,548),('prev_twist',548,560),
                     ('prev_actions',560,664),('gravity',664,667)]},
                    max_input_tick=int(where[0])+1,max_input_col=int(where[1]),
                    fields_above_1e_minus5=np.flatnonzero((delta>1.e-5).any(0)).tolist(),
                    ticks_above_1e_minus5=int((delta>1.e-5).any(1).sum()),
                    matched_input_action_max=float(np.max(np.abs(matched-ref_acts))),
                    gpu_peak_MiB=torch.cuda.max_memory_reserved()/2**20 if core.device!='cpu' else 0)),flush=True)
    print(json.dumps(dict(steps=steps, unique_packets=int(packets[-1] + 1), max_abs=errors,
                          exactly_equal=exact, first_diff=first_diff, reset_equal=True,
                          first_ik_ok=ik["ok"].tolist(), step_ms_p50_p95=np.percentile(ms, [50, 95]).tolist())),
          flush=True)
    if max(errors.values()) > 1e-5 or not ik["ok"].all():
        raise AssertionError("R3 parity or initial static IK check failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=944)
    parser.add_argument("--diagnose",action="store_true")
    args = parser.parse_args()
    if not 1 <= args.steps <= 944:
        parser.error("steps must be in [1,944]")
    replay(args.steps,args.diagnose)
