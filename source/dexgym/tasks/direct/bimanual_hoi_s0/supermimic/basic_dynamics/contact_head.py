"""Auxiliary per-region contact supervision for the D0 world model.

Each control interval of the physical replay carries, for the 2 x 6 hand regions of
``physics.contract`` (left then right; thumb, index, middle, ring, pinky, palm):

* ``contact_fraction``: the fraction of the 10 solver substeps in which the region was
  within 0.5 mm of the object and pushed with at least 0.05 N, and
* ``peak_normal_force``: the largest normal force of that region in the interval, in N.

The head reads the last hidden layer of the D0 trunk, i.e. the same features that predict
the state increment of that interval, and outputs 12 contact logits and 12 log1p(force)
values. It is supervised at every open-loop rollout step, so later steps see predicted
states. Its outputs are never fed back into the state, the actor or the reward: the head
only shapes the trunk's representation (as the contact heads of Dex-SuperMimic and
Sharpa SuperMimic do).
"""

import math
from dataclasses import asdict, dataclass

import torch
from torch.nn import functional as F

from ...physics.contract import HAND_REGIONS, SIDES

CONTACT_REGIONS = len(SIDES) * len(HAND_REGIONS)
CONTACT_FIELDS = ("contact_fraction", "peak_normal_force")
REGION_NAMES = tuple(f"{side}_{region}" for side in SIDES for region in HAND_REGIONS)


@dataclass(frozen=True)
class ContactHeadConfig:
    """Loss weights relative to the grouped state loss (whose groups are O(1) after scaling)."""

    contact_weight: float = .1
    force_weight: float = .05
    max_positive_weight: float = 5.
    force_huber_beta: float = 1.

    def to_dict(self):
        return asdict(self)


CONTACT_HEAD = ContactHeadConfig()


def contact_targets(batch):
    """Binary contact and log1p peak force labels, as float32 [..., 12]."""
    fraction = batch["contact_fraction"].float()
    force = batch["peak_normal_force"].float()
    if fraction.shape[-1] != CONTACT_REGIONS or force.shape != fraction.shape:
        raise ValueError("Contact labels must have 12 hand-region channels")
    return fraction.gt(0.).float(), torch.log1p(force.clamp_min(0.))


def positive_weight(positive_rate, config=CONTACT_HEAD):
    """Per-region BCE positive weight (1-p)/p, clipped to [1, max_positive_weight]."""
    rate = positive_rate.clamp(1e-6, 1.)
    return ((1. - rate) / rate).clamp(1., config.max_positive_weight)


def step_losses(logits, log_force, contact, target_force, valid, pos_weight, config=CONTACT_HEAD):
    """Per-row summed BCE and smooth-L1 terms for one rollout step (averaged over regions)."""
    bce = F.binary_cross_entropy_with_logits(logits, contact, pos_weight=pos_weight, reduction="none").mean(-1)
    force = F.smooth_l1_loss(log_force, target_force, beta=config.force_huber_beta, reduction="none").mean(-1)
    return torch.where(valid, bce, 0.).sum(), torch.where(valid, force, 0.).sum()


def _f1(tp, fp, fn):
    denominator = 2 * tp + fp + fn
    return torch.where(denominator > 0, 2 * tp / denominator.clamp_min(1), torch.nan)


@torch.no_grad()
def horizon_metrics(logits, log_force, batch, mask, horizons):
    """Per-region contact F1, onset recall and positive-force error at each rollout horizon.

    ``logits``/``log_force`` are B x T x 12 open-loop predictions, ``mask`` the B x T prefix
    of valid real intervals. An onset is a region that is in contact in interval t but was
    not in interval t-1 (t >= 1 within the same window).
    """
    contact, target_force = contact_targets(batch)
    predicted = logits.gt(0.)
    truth = contact.bool()
    result = {}
    for horizon in horizons:
        index = horizon - 1
        valid = mask[:, index]
        row = {"physical_windows": int(valid.sum())}
        if row["physical_windows"]:
            p, t = predicted[valid, index], truth[valid, index]
            tp, fp, fn = ((p & t).sum(0).double(), (p & ~t).sum(0).double(), (~p & t).sum(0).double())
            per_region = _f1(tp, fp, fn)
            pooled = _f1(tp.sum(), fp.sum(), fn.sum())
            row.update(
                contact_f1=float(pooled),
                contact_f1_by_region={name: (None if math.isnan(value) else float(value))
                                      for name, value in zip(REGION_NAMES, per_region.tolist(), strict=True)},
                contact_positive_rate=float(t.double().mean()),
                predicted_positive_rate=float(p.double().mean()),
            )
            if t.any():
                error = (log_force[valid, index] - target_force[valid, index]).abs()[t]
                row["positive_log1p_force_mae"] = float(error.mean())
            if index:
                previous = truth[valid, index - 1]
                onset = t & ~previous
                count = int(onset.sum())
                row["onsets"] = count
                if count:
                    row["onset_recall"] = float((p & onset).sum() / count)
        result[f"h{horizon}"] = row
    return result
