"""Select the deepest active hand-object contact per hand on the query GPU stream."""
import warp as wp


@wp.func
def _slot(pair: wp.vec2i, world: int, owner: wp.array(dtype=int)):
    a = owner[wp.clamp(pair[0], 0, owner.shape[0] - 1)]
    b = owner[wp.clamp(pair[1], 0, owner.shape[0] - 1)]
    if a >= 0 and b == -2:
        return world * 2 + a // 21
    if b >= 0 and a == -2:
        return world * 2 + b // 21
    return -1


@wp.kernel
def max_depth(count: wp.array(dtype=int), worlds: wp.array(dtype=int), pairs: wp.array(dtype=wp.vec2i),
              dist: wp.array(dtype=float), owner: wp.array(dtype=int), peaks: wp.array(dtype=float)):
    i = wp.tid()
    if i < count[0] and dist[i] < 0.0:
        lane = _slot(pairs[i], wp.clamp(worlds[i], 0, peaks.shape[0] // 2 - 1), owner)
        if lane >= 0:
            wp.atomic_max(peaks, lane, -dist[i])


@wp.kernel
def first_witness(count: wp.array(dtype=int), worlds: wp.array(dtype=int), pairs: wp.array(dtype=wp.vec2i),
                  dist: wp.array(dtype=float), owner: wp.array(dtype=int), peaks: wp.array(dtype=float),
                  winners: wp.array(dtype=int)):
    i = wp.tid()
    if i < count[0] and dist[i] < 0.0:
        lane = _slot(pairs[i], wp.clamp(worlds[i], 0, peaks.shape[0] // 2 - 1), owner)
        if lane >= 0 and -dist[i] == peaks[lane]:
            wp.atomic_min(winners, lane, i)
