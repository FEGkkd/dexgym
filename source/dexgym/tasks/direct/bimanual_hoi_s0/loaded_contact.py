"""Training-only bonus for fingers that really press the object, not only stand next to it (DEXGYM_LOADED_CONTACT).

The finger-contact bonus of the task pays for a finger within 10 mm of the object, whether it pushes or not.  On the robot (new1_fc@46000,
6 runs of 2026-12-25) a quarter fewer fingers press than in the simulation: the shape is there, the load is not, and a few mm of error lift
the finger off.  Here a hand earns the bonus for up to FINGERS of its fingers that press, whichever they are: the human's hand is another
hand, so the reference only says when a hand holds the object and with how many fingers at least (chris, 2026-12-25).  A finger presses when
  it is at the surface: its closest landmark is within REACH mm of it (landmarks sit inside the finger), and
  its command stands inside the object: with the finger at the commanded angles that distance would be DEPTH mm smaller.
The second part is what makes a finger with springs push, and it is also the margin against a misplaced hand.  It does not grow beyond DEPTH.

DEXGYM_LOADED_CONTACT="WEIGHT,DEPTH[,FINGERS[,REACH]]" (reward, mm, count, mm; FINGERS 3, REACH 10).  Off by default.  The simulator and the imagined rollouts use the
same rule (angles and commands only, no measured force); the policy is not told anything new.
"""

import os
from math import isfinite

import torch


class LoadedContactBonus:
    softness_m = .002

    def __init__(self, geometry, reference, weight, depth_mm, fingers=3., reach_mm=10.):
        if not (isfinite(weight) and weight >= 0. and depth_mm > 0. and reach_mm > 0. and 1. <= fingers <= 5.):
            raise ValueError('DEXGYM_LOADED_CONTACT="WEIGHT,DEPTH[,FINGERS[,REACH]]" needs WEIGHT >= 0, DEPTH > 0, 1 <= FINGERS <= 5 and REACH > 0')
        self.geometry, self.weight, self.depth, self.reach = geometry, weight, depth_mm / 1000., reach_mm / 1000.
        with torch.no_grad():  # (frames, 2): how many fingers have to press; none where the reference's hand is off the object
            touching = (self.nearest(reference["hand_points_ref"], reference["object_pose_ref"]) < self.reach).float()
            self.required = touching.sum(-1).clamp_max(fingers)
            self.asked, self.count = (self.required > 0.).float(), self.required.clamp_min(1.)

    def nearest(self, points, object_pose):
        return self.geometry.landmark_distances(points, object_pose)[..., 1:].unflatten(-1, (5, 4)).amin(-1)

    def pressing(self, state, issued_finger, zero=None):
        """Share of the wanted press per finger, (worlds, 2, 5); zero = true minus read angle, the command is in read angles."""
        now = self.nearest(state.hand_points, state.object_pose)
        aim = issued_finger if zero is None else issued_finger + zero
        then = self.nearest(self.geometry.landmarks(aim, state.wrist_pose), state.object_pose)
        return torch.sigmoid((self.reach - now) / self.softness_m) * ((now - then) / self.depth).clamp(0., 1.)

    def __call__(self, state, issued_finger, frames, zero=None):
        share = (self.pressing(state, issued_finger, zero).sum(-1) / self.count[frames]).clamp_max(1.)
        return self.weight * (self.asked[frames] * share).mean(-1)


def loaded_contact_bonus(geometry, reference):
    """The bonus asked for by DEXGYM_LOADED_CONTACT, or None."""
    value = os.environ.get("DEXGYM_LOADED_CONTACT")
    return LoadedContactBonus(geometry, reference, *(float(x) for x in value.split(","))) if value else None
