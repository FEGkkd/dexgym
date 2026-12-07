"""Reduce active Warp contacts into hand regions and depth classes."""

import torch
import warp as wp

from .mdp import CONTACT_MAX_DISTANCE_M


@wp.kernel
def _reduce(
    count: wp.array(dtype=wp.int32),
    world_ids: wp.array(dtype=wp.int32),
    pairs: wp.array(dtype=wp.vec2i),
    distance: wp.array(dtype=wp.float32),
    wrenches: wp.array(dtype=wp.spatial_vector),
    side: wp.array(dtype=wp.int32),
    region: wp.array(dtype=wp.int32),
    object_geom: wp.array(dtype=wp.bool),
    max_distance: float,
    peak: wp.array(dtype=wp.float32),
    load: wp.array(dtype=wp.float32),
    depth: wp.array(dtype=wp.float32),
    bad: wp.array(dtype=wp.int32),
):
    i = wp.tid()
    if i >= count[0]:
        return
    world = world_ids[i]
    a, b = pairs[i][0], pairs[i][1]
    if world < 0 or world >= bad.shape[0] or a < 0 or b < 0:
        return

    a, b = wp.min(a, side.shape[0] - 1), wp.min(b, side.shape[0] - 1)
    side_a, side_b = side[a], side[b]
    dist = distance[i]
    normal = wrenches[i][0]
    if not wp.isfinite(dist) or not wp.isfinite(normal):
        wp.atomic_max(bad, world, 1)
    if not wp.isfinite(dist):
        return

    overlap = wp.max(-dist, 0.0)
    if (object_geom[a] and side_b >= 0) or (object_geom[b] and side_a >= 0):
        wp.atomic_max(depth, world * 3, overlap)
        hand = b if object_geom[a] else a
        digit = region[hand]
        if digit >= 0 and dist <= max_distance and wp.isfinite(normal) and normal > 0.0:
            slot = world * 12 + side[hand] * 6 + digit
            wp.atomic_max(peak, slot, normal)
            wp.atomic_add(load, slot, normal)
    elif side_a >= 0 and side_b >= 0:
        category = 1 if side_a == side_b else 2
        wp.atomic_max(depth, world * 3 + category, overlap)


class WarpContactReduction:
    """Reduce active contact rows while retaining the full solver buffers."""

    def __init__(self, batch):
        self.batch = batch
        self.object_geom = wp.from_torch(batch._object_geoms, dtype=wp.bool)
        self.side = wp.array(batch.layout.hand_side, dtype=wp.int32, device=str(batch.device))
        self.region = wp.array(batch.layout.hand_region, dtype=wp.int32, device=str(batch.device))

    def __call__(self):
        batch = self.batch
        n = batch.num_envs
        contact = batch.data.contact
        batch.mjw.contact_force(batch._model, batch.data, batch._contact_ids, False, batch._force)
        peak = torch.zeros(n * 12, device=batch.device)
        load = torch.zeros_like(peak)
        depth = torch.zeros(n * 3, device=batch.device)
        bad = torch.zeros(n, dtype=torch.int32, device=batch.device)
        wp.launch(
            _reduce, dim=contact.dist.shape[0], stream=batch._stream,
            inputs=[batch.data.nacon, contact.worldid, contact.geom, contact.dist, batch._force,
                    self.side, self.region, self.object_geom, CONTACT_MAX_DISTANCE_M],
            outputs=[wp.from_torch(peak), wp.from_torch(load), wp.from_torch(depth), wp.from_torch(bad)],
        )
        overflow = (batch._overflow.reshape(n, -1) != 0).any(-1)
        return peak.reshape(n, 2, 6), load.reshape(n, 2, 6), depth.reshape(n, 3), overflow, bad.bool()
