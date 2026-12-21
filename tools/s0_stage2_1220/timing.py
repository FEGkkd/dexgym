"""Causal D435 replay for S0. One Clock per rollout, indexed by CONTROL step.

Only the current-cloud generator sees past geometry. Keep x, goal and action
labels at the current control step. Use one (episode, frame) noise key for
every occurrence of a camera frame, including the start of a sliced window.
All times are milliseconds relative to the first control step.
"""
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import json
import numpy as np
import torch

DT = 20.0
PROFILES = ("normal", "busy", "load")
DEFAULT_ROOT = Path(__file__).resolve().parent.parent / "s0_d435_1218"


@dataclass(frozen=True)
class Clock:
    profile: str
    start_ms: float
    history: int
    frame: np.ndarray
    depth_ms: np.ndarray
    rgb_ms: np.ndarray
    arrival_ms: np.ndarray
    repeat: np.ndarray
    cold: np.ndarray
    overrun: np.ndarray

    def __len__(self):
        return len(self.frame)


@lru_cache(maxsize=12)
def _trace(root, profile):
    cfg = json.loads((root / "d435.json").read_text())
    with np.load(root / cfg["traces"][profile], allow_pickle=False) as z:
        a, d, c = (z[key].astype(np.float64) for key in ("arrival", "depth", "color"))
    if a.ndim != 1 or not len(a) or a.shape != d.shape or a.shape != c.shape:
        raise ValueError("expected equally long nonempty arrival, depth and color arrays")
    if not np.isfinite([a, d, c]).all() or (np.diff(a) < 0).any():
        raise ValueError("invalid or unordered recorded arrivals")
    if (np.maximum(c, d) > a + 1e-6).any():
        raise ValueError("a camera timestamp follows its own arrival")
    return a, d, c


def make_clock(steps, seed=0, profile="normal", root=None, history=20, start_ms=None):
    """Reproduce sensor435.D435Clock. No trace looping or independent delay draws."""
    if steps < 1 or history < 0:
        raise ValueError("require steps >= 1 and history >= 0")
    rng = np.random.default_rng(int(seed) + 1435)
    if profile == "mix":
        profile = str(rng.choice(PROFILES))
    if profile not in PROFILES:
        raise ValueError(profile)
    a, d, c = _trace(Path(root or DEFAULT_ROOT).resolve(), profile)
    if start_ms is None:
        lo, hi = max(250., a[0]), a[-1] - steps * DT - 100.
        if hi < lo:
            raise ValueError("rollout too long for one continuous recorded trace")
        start_ms = rng.uniform(lo, hi)
    start_ms = float(start_ms)
    t = np.arange(steps) * DT
    if not np.isfinite(start_ms) or start_ms < a[0] or t[-1] + start_ms > a[-1]:
        raise ValueError("requested interval outside the measured trace")
    f = np.searchsorted(a, t + start_ms, side="right") - 1
    depth, rgb = d[f] - start_ms, c[f] - start_ms
    oldest = np.minimum(depth, rgb)
    return Clock(profile, start_ms, history, f, depth, rgb, a[f] - start_ms,
                 np.r_[False, f[1:] == f[:-1]], oldest < 0., t - oldest > history * DT + 1e-6)


def _unit(q):
    return q / q.norm(dim=-1, keepdim=True).clamp_min(1e-12)


def _as_xyzw(r):
    """Largest-component conversion, stable at 180 degrees."""
    a, b, c, d, e, f, g, h, i = r.unbind(-1)
    rows = torch.stack((
        torch.stack((1+a-e-i, b+d, c+g, h-f), -1),
        torch.stack((b+d, 1-a+e-i, f+h, c-g), -1),
        torch.stack((c+g, f+h, 1-a-e+i, d-b), -1),
        torch.stack((h-f, c-g, d-b, 1+a+e+i), -1)
    ), -2)
    best = rows.diagonal(dim1=-2, dim2=-1).argmax(-1)
    return _unit(rows.gather(-2, best[..., None, None].expand(*best.shape, 1, 4)).squeeze(-2))


def _as_matrix(q):
    x, y, z, w = q.unbind(-1)
    return torch.stack((1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w),
                        2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w),
                        2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)), -1)


def _slerp(q0, q1, t):
    dot = (q0 * q1).sum(-1, keepdim=True)
    q1 = torch.where(dot < 0, -q1, q1)
    theta = torch.acos(dot.abs().clamp_max(1.))
    # Common denominator sin(theta) cancels on normalization.
    arc = torch.sin(theta * (1 - t)) * q0 + torch.sin(theta * t) * q1
    return _unit(torch.where(dot.abs() > .9995, torch.lerp(q0, q1, t), arc))


def _interpolate(geo, obj, rows, left, right, frac):
    # Two exposures on the same clock, vectorized over [batch, window, depth/RGB].
    g0, g1 = geo[rows, left], geo[rows, right]
    o0, o1 = obj[rows, left], obj[rows, right]
    t = frac[..., None, None].to(g0.dtype)
    gxyz = torch.lerp(g0[..., :3], g1[..., :3], t)
    rot = _as_matrix(_slerp(_as_xyzw(g0[..., 3:]), _as_xyzw(g1[..., 3:]), t))
    g = torch.cat((gxyz, rot), -1)
    w = frac[..., None].to(o0.dtype)
    o = torch.cat((torch.lerp(o0[..., :3], o1[..., :3], w),
                   _slerp(_unit(o0[..., 3:]), _unit(o1[..., 3:]), w)), -1)
    return torch.where(t == 0, g0, g), torch.where(w == 0, o0, o)


def _sample(geo, obj, clocks, starts, length, origins, ring=False, slot_ids=None):
    b = len(clocks)
    if geo.ndim != 4 or (slot_ids is None and geo.shape[0] != b) or geo.shape[-1] != 12 or obj.shape != (*geo.shape[:2], 7):
        raise ValueError("expected [B,T,N,12] hand geometry and [B,T,7] xyz+xyzw object")
    if geo.device != obj.device or b == 0 or length < 1:
        raise ValueError("require nonempty colocated inputs")
    starts = np.broadcast_to(np.asarray(starts, dtype=np.int64), (b,))
    origins = np.broadcast_to(np.asarray(origins, dtype=np.int64), (b,))
    steps = starts[:, None] + np.arange(length)
    if (origins < 0).any() or (starts < origins).any() or any(
            s + length > len(c) for s, c in zip(starts, clocks)):
        raise IndexError("requested a window crossing segment boundaries")
    if not ring and (starts + length > origins + geo.shape[1]).any():
        raise IndexError("control window exceeds the supplied segment")

    def read(key):
        return np.stack([getattr(c, key)[s:s + length] for c, s in zip(clocks, starts)])

    depth, rgb = read("depth_ms"), read("rgb_ms")
    exposure = np.stack((depth, rgb), -1) / DT
    # No prior trajectory at a real reset. Hold its own first pose until the
    # first exposure. A window boundary inside a trajectory is NOT a reset.
    available = np.minimum(np.maximum(exposure, 0.), steps[..., None])
    lo = np.floor(available).astype(np.int64)
    hi = np.ceil(available).astype(np.int64)
    first = np.maximum(origins[:, None], steps - np.array([c.history for c in clocks])[:, None])
    if (lo < first[..., None]).any():
        raise IndexError("insufficient camera history; increase history or supply the segment prefix")
    index = (lambda x: x % geo.shape[1]) if ring else (lambda x: x - origins[:, None, None])
    dev = geo.device
    to = lambda x: torch.as_tensor(x, device=dev)
    rows = (torch.arange(b, device=dev) if slot_ids is None else slot_ids)[:, None, None]
    g, o = _interpolate(geo, obj, rows, to(index(lo)), to(index(hi)), to(available - lo))
    result = {name: to(read(name)) for name in ("frame", "repeat", "cold", "overrun", "arrival_ms")}
    result.update(geo_d=g[:, :, 0], obj_d=o[:, :, 0], geo_rgb=g[:, :, 1], obj_rgb=o[:, :, 1],
                  depth_ms=to(depth), rgb_ms=to(rgb), depth_age_ms=to(steps*DT - depth),
                  rgb_age_ms=to(steps*DT - rgb))
    return result


def sample_batch(geo, obj, clocks, starts, length, origins=None):
    """Each row is a single segment slice starting at origins[b], including pre-roll.

    For a loss window starting at s, gather [max(s-20,0), s+length) from that
    segment and pad on the RIGHT if required. Never borrow from another job.
    """
    return _sample(geo, obj, clocks, starts, length, 0 if origins is None else origins)


def sample_window(geo, obj, clock, start=0, length=None, origin=0):
    if length is None:
        length = len(geo) + origin - start
    result = sample_batch(geo[None], obj[None], [clock], start, length, origin)
    return {k: x[0] for k, x in result.items()}


class OnlineBatch:
    """Inference-only geometry ring. Use reset(slot, new_clock) before slot reuse."""
    def __init__(self, clocks):
        self.clocks = list(clocks)
        self.capacity = max(c.history for c in clocks) + 1
        self.steps = np.zeros(len(clocks), dtype=np.int64)
        self.geo = self.obj = None

    def reset(self, slot, clock):
        if clock.history >= self.capacity:
            raise ValueError("new clock exceeds allocated ring")
        self.steps[slot] = 0
        self.clocks[slot] = clock

    @torch.no_grad()
    def push(self, geo, obj, slots=None):
        ids = np.arange(len(self.clocks)) if slots is None else np.asarray(slots, dtype=np.int64)
        b = len(ids)
        if not b or len(np.unique(ids)) != b or min(ids) < 0 or max(ids) >= len(self.clocks):
            raise ValueError("invalid or repeated slot")
        if geo.shape[0] != b or obj.shape != (b, 7):
            raise ValueError("expected one row per environment")
        if self.geo is None:
            self.geo = geo.new_empty((len(self.clocks), self.capacity, *geo.shape[1:]))
            self.obj = obj.new_empty((len(self.clocks), self.capacity, 7))
        row = torch.as_tensor(ids, device=geo.device)
        slot = torch.as_tensor(self.steps[ids] % self.capacity, device=geo.device)
        self.geo[row, slot], self.obj[row, slot] = geo, obj
        result = _sample(self.geo, self.obj, [self.clocks[j] for j in ids],
                         self.steps[ids], 1, 0, ring=True, slot_ids=row)
        self.steps[ids] += 1
        return {k: x[:, 0] for k, x in result.items()}


class OnlineHistory:
    def __init__(self, clock):
        self.batch = OnlineBatch([clock])

    def reset(self, clock):
        self.batch.reset(0, clock)

    def push(self, geo, obj):
        return {k: x[0] for k, x in self.batch.push(geo[None], obj[None]).items()}
