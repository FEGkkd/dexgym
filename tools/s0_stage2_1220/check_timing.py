"""CPU-only recorded-trace replay and analytic motion checks. Prints JSON."""
from pathlib import Path
import sys
import json
import numpy as np
import torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
from timing import make_clock, sample_window, sample_batch, OnlineBatch, OnlineHistory, PROFILES


def motion(t, n=4):
    """Closed form z rotation through 180 degrees and x translation in metres."""
    angle = t * .081
    c, s = angle.cos(), angle.sin()
    z = torch.zeros_like(c)
    p = torch.stack((.001 * t, z, z), -1)
    o = torch.cat((p, torch.stack((z, z, (.5*angle).sin(), (.5*angle).cos()), -1)), -1)
    r = torch.stack((c, -s, z, s, c, z, z, z, torch.ones_like(z)), -1)
    g = torch.cat((p, r), -1)[..., None, :].expand(*t.shape, n, 12)
    return g.contiguous(), o


def equivalent(a, b):
    for key in a:
        if not torch.allclose(a[key], b[key], atol=2e-6, rtol=0):
            raise AssertionError(key)


def expect_error(f):
    try:
        f()
    except (ValueError, IndexError):
        return
    raise AssertionError("an invalid window should be rejected")


def main():
    torch.set_num_threads(1)
    n = 944
    clocks = [make_clock(n, 1000, p) for p in PROFILES]
    root = Path(__file__).resolve().parent.parent / "s0_d435_1218"
    cfg = json.loads((root / "d435.json").read_text())
    out = {}
    for p, clock in zip(PROFILES, clocks):
        with np.load(root / cfg['traces'][p], allow_pickle=False) as z:
            arr, d, c = (z[k] for k in ('arrival', 'depth', 'color'))
        # Independent "latest eligible" oracle for the original 50 Hz replay.
        t = np.arange(n) * 20.
        f = np.array([np.flatnonzero(arr <= clock.start_ms + k)[-1] for k in t])
        assert np.array_equal(f, clock.frame)
        assert np.allclose(d[f] - clock.start_ms, clock.depth_ms)
        assert np.allclose(c[f] - clock.start_ms, clock.rgb_ms)
        assert (clock.arrival_ms <= t + 1e-6).all()
        assert not clock.overrun.any() and clock.cold[0]
        assert (clock.repeat[1:] == (f[1:] == f[:-1])).all()
        # Worst possible age just before the next recorded arrival, all phases.
        max_age = float(np.max(arr[1:] - np.minimum(d, c)[:-1]))
        assert max_age <= clock.history * 20.
        out[p] = dict(depth_ms_p50_p95=np.percentile(t-clock.depth_ms, [50,95]).round(3).tolist(),
                      rgb_ms_p50_p95=np.percentile(t-clock.rgb_ms, [50,95]).round(3).tolist(),
                      repeats=int(clock.repeat.sum()), cold=int(clock.cold.sum()),
                      overrun=int(clock.overrun.sum()), max_age_bound_ms=round(max_age, 3))
    t = torch.arange(n, dtype=torch.float32).expand(3, -1)
    g, o = motion(t)
    o[:, 1::2, 3:] *= -1  # same physical orientation with alternating quaternion signs
    full = sample_batch(g, o, clocks, [0]*3, n)
    for suffix, key in (("d", "depth_ms"), ("rgb", "rgb_ms")):
        x = (full[key] / 20).clamp_min(0)
        ge, ob = motion(x)
        ga, oa = full["geo_"+suffix], full["obj_"+suffix]
        assert (ga.double()-ge).abs().max() < 1.5e-5
        assert (oa[..., :3].double()-ob[..., :3]).abs().max() < 1e-6
        assert ((oa[..., 3:]*ob[..., 3:]).sum(-1).abs()-1).abs().max() < 1e-6
        repeat = full["repeat"][:, 1:]
        assert torch.equal(ga[:, 1:][repeat], ga[:, :-1][repeat])
        assert torch.equal(oa[:, 1:][repeat], oa[:, :-1][repeat])
    online = OnlineBatch(clocks)
    for k in range(n):
        step = online.push(g[:, k], o[:, k])
        equivalent(step, {key: v[:, k] for key, v in full.items()})
    for b, clock in enumerate(clocks):
        for start in (0, 8, 91, 239, 499, n-24):
            origin = max(0, start-20)
            cut = slice(origin, start+24)
            part = sample_window(g[b, cut], o[b, cut], clock, start, 24, origin)
            equivalent(part, {k: v[b, start:start+24] for k,v in full.items()})
    expect_error(lambda: sample_window(g[0, 90:], o[0, 90:], clocks[0], 90, 24, 90))
    expect_error(lambda: sample_window(g[0], o[0], clocks[0], n-23, 24))
    short = make_clock(n, 1000, "load", history=2)
    assert short.overrun.any()
    expect_error(lambda: sample_window(g[0], o[0], short))
    one = OnlineHistory(clocks[0])
    for k in range(30):
        one.push(g[0,k], o[0,k])
    one.reset(clocks[1])
    fresh_g, fresh_o = motion(torch.tensor(42.), n=4)
    new = one.push(fresh_g, fresh_o)
    assert torch.equal(new["geo_d"], fresh_g) and torch.equal(new["obj_rgb"], fresh_o)
    # Actual 54-link shape and independently sliced windows.
    starts = [0, 205, 504]
    origins = [0, 185, 484]
    g54, o54 = motion(torch.arange(44).float()[None] + torch.tensor(origins)[:, None], n=54)
    b = sample_batch(g54, o54, clocks, starts, 24, origins)
    assert b["geo_d"].shape == (3,24,54,12)
    for i, start in enumerate(starts):
        assert torch.allclose(b["geo_rgb"][i,:,0], full["geo_rgb"][i,start:start+24,0], atol=2e-6)
    print(json.dumps(dict(ok=True, steps=n, seed=1000, profiles=out,
                          online_steps=n*3, window_checks=18, reset=True,
                          missing_history_rejected=True, angular_motion=True,
                          frame_reuse=True, links=54), indent=2))


if __name__ == "__main__":
    main()
