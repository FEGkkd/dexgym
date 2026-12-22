"""Per-frame, per-hand engagement read from the reference: which hand works on the object, which one is free.

engagement (frames, 2) in [0, 1]: 1 while the hand touches the object, including short finger gaits, and 0 while it
is away for a sustained interval. It ramps inside the free interval, so a hand keeps its full contact objective until
the reference releases the object and regains it before the reference touches again. The same signal covers two-hand
manipulation, one hand leaving, one-hand manipulation and hand-to-hand transfer.
"""

from dataclasses import asdict, dataclass
import os

import numpy as np
import torch


@dataclass(frozen=True)
class EngagementConfig:
    touch_m: float = .012        # finger landmarks sit inside the finger, so a touch reads about one finger radius
    away_m: float = .025
    minimum_free_steps: int = 15  # shorter gaps are finger gaits or regrasps: the hand stays engaged
    ramp_steps: int = 10
    lifted_m: float = .010       # an object this far above the table is carried by a hand
    free_share: float = .3       # hand-tracking share of a free hand relative to an engaged one

    def to_dict(self):
        return asdict(self)


def engagement_from_distance(nearest, config=EngagementConfig()):
    """nearest: (frames, hands) distance from the closest finger landmark to the object surface."""
    nearest = np.asarray(nearest, np.float64)
    frames, hands = nearest.shape
    out = np.ones((frames, hands), np.float32)
    for h in range(hands):
        # Hysteresis: a hand becomes free beyond away_m, and that interval extends back/forward to the touch distance.
        off, away = nearest[:, h] > config.touch_m, nearest[:, h] > config.away_m
        edges = np.flatnonzero(np.diff(np.r_[False, off, False].astype(int)))
        for first, last in zip(edges[::2], edges[1::2]):  # [first, last)
            if last - first < config.minimum_free_steps or not away[first:last].any():
                continue
            i = np.arange(first, last)
            since = np.full(len(i), np.inf) if first == 0 else i - first + 1
            until = np.full(len(i), np.inf) if last == frames else last - i
            out[first:last, h] = 1. - np.minimum(np.minimum(since, until) / config.ramp_steps, 1.)
    return out


def carried_by_someone(engagement, nearest, lifted):
    """An object in the air has a carrier. Where no hand counts as engaged (it lies on an open palm, away from every
    finger landmark), the nearest hand is the one that carries it."""
    out = np.array(engagement, np.float32)
    rows = np.flatnonzero(np.asarray(lifted, bool) & (out.max(1) < 1.))
    out[rows, np.asarray(nearest)[rows].argmin(1)] = 1.
    return out


def height_above_table(geometry, pose, reach=.06, count=5):
    """(frames,) distance from the object to the table plane z = 0, probed on a grid below its centre."""
    line = torch.linspace(-reach, reach, count, device=pose.device, dtype=pose.dtype)
    x, y = torch.meshgrid(line, line, indexing="ij")
    grid = torch.stack((x, y, torch.zeros_like(x)), -1).reshape(-1, 3)
    points = grid + torch.cat((pose[:, None, :2], torch.zeros_like(pose[:, None, :1])), -1)
    return geometry.landmark_distances(points[:, None], pose)[:, 0].amin(-1)


def object_credit(engagement, reach=25):
    """(frames, 2): share of the object's result that teaches each hand = its largest engagement within `reach` frames
    before or after, so approach and departure count: a hand that knocks the object over while leaving is told."""
    pooled = torch.nn.functional.max_pool1d(engagement.T[None], 2 * reach + 1, stride=1, padding=reach)[0]
    return pooled.T


def near_work_share(engagement, free_share, reach=25):
    """(frames, 2): share of a free hand's own motion in the reward. Next to its work (`reach` frames before a touch or
    after a release) it counts in full, because a hand that opens late or arrives closed spoils what the other one holds."""
    return free_share + (1. - free_share) * object_credit(engagement, reach)


class HandEngagement:
    def __init__(self, geometry, reference, device, config=EngagementConfig()):
        points = torch.as_tensor(reference.hand_points_ref, dtype=torch.float32, device=device)
        pose = torch.as_tensor(reference.object_pose_ref, dtype=torch.float32, device=device)
        with torch.no_grad():
            nearest = geometry.landmark_distances(points, pose)[..., 1:].amin(-1).reshape(len(pose), 2)
            lifted = height_above_table(geometry, pose) > config.lifted_m
        self.config = config
        nearest = nearest.cpu().numpy()
        weight = carried_by_someone(engagement_from_distance(nearest, config), nearest, lifted.cpu().numpy())
        self.weight = torch.as_tensor(weight, device=device)
        # DEXGYM_NEAR_WORK_SHARE=1: arriving and leaving hands keep their full tracking share.
        self.free_share = (near_work_share(self.weight, config.free_share)
                           if os.environ.get("DEXGYM_NEAR_WORK_SHARE") == "1" else None)

    def at(self, cursor):
        return self.weight[cursor]

    def share_at(self, cursor):
        return self.config.free_share if self.free_share is None else self.free_share[cursor]

    def summary(self):
        w = self.weight > .5
        left, right = w[:, 0], w[:, 1]
        return dict(both=int((left & right).sum()), left_only=int((left & ~right).sum()),
                    right_only=int((right & ~left).sum()), neither=int((~left & ~right).sum()))


def hand_shares(engagement, free_share):
    share = free_share + (1. - free_share) * engagement
    return share / share.sum(-1, keepdim=True)
