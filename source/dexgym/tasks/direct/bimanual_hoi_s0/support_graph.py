"""Support graph of a demonstration: what carries the object at each frame, read from the reference alone.

A frame's supporters are the table (lowest object point near it) and every hand in contact with the object. Edges of
the graph are the frames where that set changes: a pick-up, a second hand joining, a hand leaving, a hand-to-hand
transfer, a put-down. The same graph decides which hand needs a grip that holds the object alone, when that grip is
reached and released, which hand is rewarded for contact, and how a reset may displace the object.
"""

from dataclasses import dataclass

import numpy as np

TABLE, LEFT, RIGHT = 1, 2, 4
NAMES = {0: "none", 1: "table", 2: "left", 3: "table+left", 4: "right", 5: "table+right", 6: "both", 7: "table+both"}


@dataclass(frozen=True)
class Segment:
    support: int
    first: int
    last: int  # inclusive

    @property
    def name(self):
        return NAMES[self.support]


def _runs(values):
    edges = np.flatnonzero(np.diff(values)) + 1
    return list(zip(np.r_[0, edges], np.r_[edges, len(values)] - 1))


def support_labels(engagement, resting, minimum=5):
    """engagement (frames, 2) in [0, 1]; resting (frames,) bool. Runs shorter than `minimum` join their neighbour."""
    label = (np.asarray(resting, bool) * TABLE + (np.asarray(engagement)[:, 0] > .5) * LEFT
             + (np.asarray(engagement)[:, 1] > .5) * RIGHT).astype(int)
    while True:
        runs = _runs(label)
        short = [(last - first, first, last) for first, last in runs if last - first + 1 < minimum]
        if not short or len(runs) == 1:
            return label
        _, first, last = min(short)
        label[first:last + 1] = label[first - 1] if first else label[last + 1]


def segments(label):
    return [Segment(int(label[first]), int(first), int(last)) for first, last in _runs(label)]


@dataclass(frozen=True)
class GripTiming:
    approach: int = 36   # frames (50 Hz) from the recorded path to the grip pose
    settle: int = 2
    close: int = 18
    lead: int = 4        # closing starts this many frames before the recorded touch
    open: int = 16
    leave: int = 28
    before_lift: int = 8  # the grip is closed this long before the object leaves the table


def grip_plan(label, lowest, timing=GripTiming(), near_table_m=.010, rest=()):
    """Timing of the one grip per hand that carries the object alone at some point. lowest: object height (frames,);
    rest: intervals in which the object lies still on the table (`rest_intervals`).

    Returns {"left"/"right": dict(carry=(first, last), reach=, close=, open=, leave=, table_frame=)}; a hand that never carries the
    object alone keeps its recorded motion.
    """
    label, n, plan = np.asarray(label), len(label), {}
    for bit, side in ((LEFT, "left"), (RIGHT, "right")):
        alone = np.flatnonzero(label == bit)
        if not len(alone):
            continue
        hold = next((a, b) for a, b in _runs(label & bit > 0) if label[a] & bit and a <= alone[0] <= b)
        if (alone > hold[1]).any():
            raise ValueError(f"The {side} hand carries the object alone in two separate holds: split the clip")
        touch, release = (int(x) for x in hold)
        lift = int(alone[0]) if label[:alone[0]].size and (label[touch:alone[0]] & TABLE).any() else None
        start = max(0, touch - timing.lead - timing.settle - timing.approach)
        reach = (start, max(touch - timing.lead - timing.settle, min(start + timing.approach - 4, touch + 16)))
        close = [reach[1] + timing.settle, reach[1] + timing.settle + timing.close]
        if lift is not None and close[1] > lift - timing.before_lift:  # little time on the table: approach faster
            shift = close[1] - (lift - timing.before_lift)
            reach = (start, max(start + 8, reach[1] - shift))
            close = [reach[1] + timing.settle, max(reach[1] + timing.settle + 6, lift - timing.before_lift)]
        entry = dict(carry=(int(alone[0]), int(alone[-1])), reach=tuple(int(x) for x in reach),
                     close=tuple(int(x) for x in close))
        low = np.flatnonzero(np.asarray(lowest[:release + 1]) > near_table_m)
        put_down = int(low[-1]) + 1 if len(low) and (label[low[-1]:release + 1] & TABLE).any() else None
        still = put_down
        if put_down is not None:
            # Set down by this hand: touching the table is not standing on it. An object that arrives tilted is still
            # turned upright on its edge by the grip, so follow the recorded fingers only once it lies still.
            still = min(max(put_down, next((int(first) for first, last in rest if last >= put_down), put_down)), n - 2)
            entry["leave"] = (still, min(n - 1, still + timing.leave - 4))
            entry["stand"] = still
        # The lowest place at which this grip still holds: at the lift, else where the object finally stands.
        entry["table_frame"] = touch if lift is not None else still
        if put_down is None and release < n - 1:
            # The other hand has the object: open completely while the wrist still moves with the object, and only then
            # leave. Fingers that lag, or sit elsewhere on the object than planned, would otherwise drag it along.
            other = np.flatnonzero(label[touch:release + 1] & (LEFT | RIGHT) == (LEFT | RIGHT))
            earliest = touch + int(other[0]) + timing.close if len(other) else release - timing.open - 2
            opened = int(release) - 2
            entry["open"] = (int(min(max(opened - timing.open, earliest), opened - 8)), opened)
            entry["leave"] = (opened, min(n - 1, opened + timing.leave))
        elif put_down is None:
            entry["leave"] = (n - 1, n)  # held to the end of the clip
        plan[side] = entry
    return plan


def rest_intervals(label, pose, minimum=10, position_m=.004, rotation_rad=.06):
    """Intervals in which the object lies still on the table (pose: XYZW object poses), not while it tips or slides."""
    on = (np.asarray(label) & TABLE).astype(int)
    out = []
    for first, last in _runs(on):
        if not on[first]:
            continue
        # The still part of a table interval touches the clip start (before a lift) or its end (after a put-down).
        anchor = first + 2 if first == 0 else last - 2
        dot = np.abs((pose[first:last + 1, 3:] * pose[anchor, 3:]).sum(-1)).clip(0, 1)
        still = ((np.linalg.norm(pose[first:last + 1, :3] - pose[anchor, :3], axis=-1) < position_m)
                 & (2 * np.arccos(dot) < rotation_rad))
        for a, b in _runs(still.astype(int)):
            if still[a] and a <= anchor - first <= b and b - a >= minimum:
                out.append([int(first + a), int(first + b)])
    return out


def load_frames(pose, candidates, count=3):
    """Frames whose gravity directions, seen from the object, spread widest: a fixed grip must hold in all of them."""
    candidates = np.asarray(candidates)
    x, y, z, w = np.asarray(pose, float)[candidates, 3:].T
    down = -np.stack((2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)), -1)
    chosen = [0]
    while len(chosen) < min(count, len(candidates)):
        chosen.append(int((down @ down[chosen].T).max(-1).argmin()))
    return sorted(int(candidates[i]) for i in dict.fromkeys(chosen))
