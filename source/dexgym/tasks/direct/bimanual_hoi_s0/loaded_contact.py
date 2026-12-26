"""Training-only bonus for fingers that really press the object, not only stand next to it (DEXGYM_LOADED_CONTACT).

The finger-contact bonus of the task pays for a finger within 10 mm of the object, whether it pushes or not.  On the robot (new1_fc@46000,
6 runs of 2026-12-25) a quarter fewer fingers press than in the simulation: the shape is there, the load is not, and a few mm of error lift
the finger off.  Here a hand earns the bonus for up to FINGERS of its fingers that press, whichever they are: the human's hand is another
hand, so the reference only says when a hand holds the object and with how many fingers at least (chris, 2026-12-25).  A finger presses when
  it is at the surface: its closest landmark is within REACH mm of it (landmarks sit inside the finger), and
  its command stands inside the object: with the finger at the commanded angles that distance would be DEPTH mm smaller.
  and, with EDGE, it stands on a face: the share falls to 0 linearly over the last EDGE mm before the block's edge.
The robot runs of new1_k8@22000 (7 of 9, 2026-12-25) press as many fingers as new1_fc@46000 (6 of 6) but nearer to the edges (half of the
touches within 5.3 mm against 7.4; around the third turn, where it failed, 4.3 against 8.6): there a small slip already loses the finger.
The second part is what makes a finger with springs push, and it is also the margin against a misplaced hand.  It does not grow beyond DEPTH.

DEXGYM_LOADED_CONTACT="WEIGHT,DEPTH[,FINGERS[,REACH[,EDGE]]]" (reward, mm, count, mm, mm; FINGERS 3, REACH 10, EDGE 0 = edges count like
faces; box objects only).  Off by default.  The simulator and the imagined rollouts use the same rule (angles and commands only, no measured
force); the policy is not told anything new.
"""

import os
from math import isfinite

import torch

from .extremes import smallest
from .supermimic.geometry import quat_to_matrix


class LoadedContactBonus:
    softness_m = .002

    def __init__(self, geometry, reference, weight, depth_mm, fingers=3., reach_mm=10., edge_mm=0.):
        if not (isfinite(weight) and weight >= 0. and depth_mm > 0. and reach_mm > 0. and 1. <= fingers <= 5. and isfinite(edge_mm) and edge_mm >= 0.):
            raise ValueError('DEXGYM_LOADED_CONTACT="WEIGHT,DEPTH[,FINGERS[,REACH[,EDGE]]]" needs WEIGHT >= 0, DEPTH > 0, 1 <= FINGERS <= 5, REACH > 0, EDGE >= 0')
        self.geometry, self.weight, self.depth, self.reach = geometry, weight, depth_mm / 1000., reach_mm / 1000.
        self.edge = edge_mm / 1000.
        if self.edge > 0. and getattr(geometry, "box_half_size", None) is None:
            raise ValueError("EDGE of DEXGYM_LOADED_CONTACT needs a box object")
        with torch.no_grad():  # (frames, 2): how many fingers have to press; none where the reference's hand is off the object
            touching = (self.nearest(reference["hand_points_ref"], reference["object_pose_ref"]) < self.reach).float()
            self.required = touching.sum(-1).clamp_max(fingers)
            self.asked, self.count = (self.required > 0.).float(), self.required.clamp_min(1.)

    def nearest(self, points, object_pose):
        return smallest(self.geometry.landmark_distances(points, object_pose)[..., 1:].unflatten(-1, (5, 4)))

    def way_to_edge(self, points, object_pose):
        """Per finger (..., 2, 5): how far its closest landmark, seen from the face it is at, stands from that face's nearest edge (m, >= 0)."""
        digits = points[..., 1:, :].unflatten(-2, (5, 4))
        closest = self.geometry.landmark_distances(points, object_pose)[..., 1:].unflatten(-1, (5, 4)).argmin(-1)
        point = digits.gather(-2, closest[..., None, None].expand(*closest.shape, 1, 3)).squeeze(-2)
        rotation = quat_to_matrix(object_pose[..., 3:])[..., None, None, :, :]
        local = ((point - object_pose[..., None, None, :3]).unsqueeze(-2) @ rotation).squeeze(-2)
        inside = self.geometry.box_half_size - (local - self.geometry.box_center).abs()
        return inside.sort(-1).values[..., 1].clamp_min(0.)

    def pressing(self, state, issued_finger, zero=None):
        """Share of the wanted press per finger, (worlds, 2, 5); zero = true minus read angle, the command is in read angles."""
        now = self.nearest(state.hand_points, state.object_pose)
        aim = issued_finger if zero is None else issued_finger + zero
        then = self.nearest(self.geometry.landmarks(aim, state.wrist_pose), state.object_pose)
        share = torch.sigmoid((self.reach - now) / self.softness_m) * ((now - then) / self.depth).clamp(0., 1.)
        return share if self.edge == 0. else share * (self.way_to_edge(state.hand_points, state.object_pose) / self.edge).clamp_max(1.)

    def __call__(self, state, issued_finger, frames, zero=None):
        share = (self.pressing(state, issued_finger, zero).sum(-1) / self.count[frames]).clamp_max(1.)
        return self.weight * (self.asked[frames] * share).mean(-1)


def loaded_contact_bonus(geometry, reference):
    """The bonus asked for by DEXGYM_LOADED_CONTACT, or None."""
    value = os.environ.get("DEXGYM_LOADED_CONTACT")
    return LoadedContactBonus(geometry, reference, *(float(x) for x in value.split(","))) if value else None
