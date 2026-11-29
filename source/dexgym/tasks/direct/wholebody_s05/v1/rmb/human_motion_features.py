"""Direct MANUS and registered wrist motion in the engineering proxy convention."""

from itertools import combinations

import numpy as np
from scipy.spatial.transform import Rotation

from ...data.synchronize import STREAMS
from ...p02.intent import CHAINS, semantic_order
from .home_anchored_intent import _proper
from .schema import TICK_NS


FINGER_LANDMARKS = ("MCP", "PIP", "DIP", "TIP")
MANUS_NODE_NAMES = (("Hand", "Root"),) + tuple(
    (chain, joint)
    for chain in CHAINS
    for joint in (FINGER_LANDMARKS if chain == "Thumb" else ("MCP", "PIP", "IP", "DIP", "TIP"))
)
TIP_PAIRS = tuple(combinations(range(len(CHAINS)), 2))
_LEFT_TIP, _RIGHT_TIP = (list(indices) for indices in zip(*TIP_PAIRS, strict=True))
_LANDMARK_NODES = np.array([
    [MANUS_NODE_NAMES.index((chain, joint)) for joint in FINGER_LANDMARKS] for chain in CHAINS
])
_RAW_WRIST_STREAMS = tuple(STREAMS.index(f"tracker_{side}_raw") for side in ("left", "right"))
_REGISTERED_WRIST_STREAMS = tuple(STREAMS.index(f"tracker_{side}") for side in ("left", "right"))
_MIN_LENGTH = 1e-7  # m for physical landmarks
_DT_S = TICK_NS * 1e-9
_VECTOR_VELOCITIES = {
    "wrist_linear_velocity": "wrist_xyz",
    "local_landmark_velocity": "local_landmark_xyz",
    "local_landmark_normalized_velocity": "local_landmark_normalized_xyz",
    "world_tip_velocity": "world_tip_xyz",
    "pinch_normalized_velocity": "pinch_normalized_xyz",
    "cross_normalized_velocity": "cross_normalized_xyz",
    "relative_wrist_linear_velocity": "relative_wrist_xyz",
}
_ROTATION_VELOCITIES = {
    "wrist_angular_velocity": "wrist_rotation",
    "relative_wrist_angular_velocity": "relative_wrist_rotation",
}


def _backend(value):
    if isinstance(value, np.ndarray):
        return np
    import torch

    if not isinstance(value, torch.Tensor):
        raise TypeError("Geometry inputs must be NumPy arrays or Torch tensors")
    return torch


def _like(value, reference):
    xp = _backend(reference)
    if xp is np:
        return np.asarray(value, dtype=reference.dtype)
    return xp.as_tensor(value, dtype=reference.dtype, device=reference.device)


def _vector(rotation, value):
    return (rotation @ value[..., None])[..., 0]


def _cross(x, y, xp):
    return np.cross(x, y, axis=-1) if xp is np else xp.linalg.cross(x, y, dim=-1)


def _unit(value, xp):
    length = xp.linalg.norm(value, axis=-1)
    usable = length > _MIN_LENGTH
    return value / xp.where(usable, length, 1)[..., None], usable


def _valid_rotation(value, xp):
    def all_entries(value):
        return value.all(axis=-1).all(axis=-1)

    eye = _like(np.eye(3), value)
    gram = value.swapaxes(-1, -2) @ value
    x, y, z = value[..., 0], value[..., 1], value[..., 2]
    determinant = (_cross(x, y, xp) * z).sum(axis=-1)
    return all_entries(xp.isfinite(value)) & all_entries(abs(gram - eye) <= 1e-4) & (determinant > 0.)


def _supplied_mask(requested, finite, xp):
    if requested is None:
        return finite
    if requested.shape != finite.shape:
        raise ValueError(f"Expected validity mask {finite.shape}, got {requested.shape}")
    return xp.logical_and(finite, requested)


def _scale_array(hand_scale_m, pair_scale_m, reference):
    hand = _like(hand_scale_m, reference)
    pair = _like(pair_scale_m, reference)
    if hand.shape != (2,) or pair.ndim != 0:
        raise ValueError("Expected fixed [left, right] hand scales and one fixed pair scale")
    if isinstance(reference, np.ndarray) and (not np.isfinite(hand).all() or np.any(hand <= 0)
                                             or not np.isfinite(pair) or pair <= 0):
        raise ValueError("Feature length scales must be finite and strictly positive")
    return hand, pair


def _hand_basis(points, mask):
    """A proper palm basis with columns distal, thumbward, distal × thumbward."""
    knuckles = points[..., 1:, 0, :]
    distal, has_distal = _unit(knuckles.mean(axis=-2), np)
    across = knuckles[..., 0, :] - knuckles[..., -1, :]
    orthogonal = across - distal * (distal * across).sum(axis=-1, keepdims=True)
    thumbward, has_across = _unit(orthogonal, np)
    valid = mask[..., 1:, 0].all(axis=-1) & has_distal & has_across
    basis = np.stack((distal, thumbward, np.cross(distal, thumbward, axis=-1)), axis=-1)
    return np.where(valid[..., None, None], basis, np.eye(3)), valid


def landmark_basis(home_local):
    """Return the fixed canonical-to-model palm bases from signed Home landmarks."""
    points = np.asarray(home_local, dtype=np.float64)
    if points.shape != (2, 5, 4, 3) or not np.isfinite(points).all():
        raise ValueError("Expected finite signed Home landmarks ordered left/right, thumb-to-little")
    basis, valid = _hand_basis(points, np.ones(points.shape[:-1], dtype=bool))
    if not valid.all():
        raise ValueError("Signed Home palm basis is degenerate")
    return basis


def reference_scales(home_local, home_wrist_xyz):
    """Signed Home median long-finger chain length and wrist separation in m.

    Both human and robot features use these same constants on all ticks and roots.
    Recorded human geometry retains its original metric scale.
    """
    points = np.asarray(home_local, dtype=np.float64)
    wrists = np.asarray(home_wrist_xyz, dtype=np.float64)
    if points.shape != (2, 5, 4, 3) or wrists.shape != (2, 3):
        raise ValueError("Expected signed Home landmarks and engineering proxy pair")
    if not np.isfinite(points).all() or not np.isfinite(wrists).all():
        raise ValueError("Expected finite signed Home geometry")
    # A sum of segment lengths is invariant to the signed Home curl.
    chain_lengths = np.linalg.norm(np.diff(points[:, 1:], axis=-2), axis=-1).sum(axis=-1)
    hand = np.median(chain_lengths, axis=-1)
    pair = float(np.linalg.norm(wrists[1] - wrists[0]))
    if np.any(hand <= _MIN_LENGTH) or pair <= _MIN_LENGTH:
        raise ValueError("Signed Home comparison scales are degenerate")
    return hand, pair


def robot_proxy_wrist(model_palm_xyz, model_palm_rotation, proxy_from_model_palm):
    """Convert signed robot palm FK to the same fixed engineering proxy frame."""
    attachment = _like(proxy_from_model_palm, model_palm_xyz)
    if attachment.shape != (2, 4, 4):
        raise ValueError("Expected a fixed proxy-from-model-palm transform per side")
    world_from_proxy = model_palm_rotation @ attachment[..., :3, :3].swapaxes(-1, -2)
    proxy_position = model_palm_xyz - _vector(world_from_proxy, attachment[..., :3, 3])
    return proxy_position, world_from_proxy


def so3_distance(actual, target):
    """Shortest geodesic rotation discrepancy in radians, for proper SO(3) matrices."""
    xp = _backend(actual)
    relative = actual.swapaxes(-1, -2) @ target
    skew = relative - relative.swapaxes(-1, -2)
    axial = (skew[..., 2, 1], skew[..., 0, 2], skew[..., 1, 0])
    sine = 0.5 * xp.linalg.norm(xp.stack(axial, axis=-1), axis=-1)
    trace = relative[..., 0, 0] + relative[..., 1, 1] + relative[..., 2, 2]
    return xp.arctan2(sine, 0.5 * (trace - 1.))


def extract_motion_features(wrist_xyz, wrist_rotation, local_landmark_xyz, *, hand_scale_m, pair_scale_m,
                            wrist_xyz_mask=None, wrist_rotation_mask=None, landmark_mask=None,
                            world_tip_xyz=None, world_tip_mask=None, wrist_pair_mask=None, cross_pair_mask=None):
    """Compute equivalent batched NumPy/Torch geometry and dependency masks.

    Inputs share a batch prefix. Hand axis is left then right, finger axis thumb
    to little, and landmarks are MCP/PIP/DIP/TIP. Wrist poses and attached tips
    are world-space. Local landmarks are in each canonical palm basis. Signed
    vectors point from the first to the second endpoint and distances are in m
    unless normalized. Invalid vectors, scalars and matrices use finite zero or
    identity placeholders with a false mask.
    """
    xp = _backend(wrist_xyz)
    prefix = wrist_xyz.shape[:-2]
    if (wrist_xyz.shape != (*prefix, 2, 3) or wrist_rotation.shape != (*prefix, 2, 3, 3)
            or local_landmark_xyz.shape != (*prefix, 2, 5, 4, 3)):
        raise ValueError("Expected matching wrist and named landmark dimensions")
    hand, pair = _scale_array(hand_scale_m, pair_scale_m, wrist_xyz)
    result = {}

    def put(name, value, mask, fill=0):
        expanded = mask[(...,) + (None,) * (value.ndim - mask.ndim)]
        result[name] = xp.where(expanded, value, fill)
        result[f"{name}_mask"] = mask
        return result[name]

    position_ok = _supplied_mask(wrist_xyz_mask, xp.isfinite(wrist_xyz).all(axis=-1), xp)
    rotation_ok = _supplied_mask(wrist_rotation_mask, _valid_rotation(wrist_rotation, xp), xp)
    point_ok = _supplied_mask(landmark_mask, xp.isfinite(local_landmark_xyz).all(axis=-1), xp)
    eye = _like(np.eye(3), wrist_rotation)
    position = put("wrist_xyz", wrist_xyz, position_ok)
    rotation = put("wrist_rotation", wrist_rotation, rotation_ok, eye)
    points = put("local_landmark_xyz", local_landmark_xyz, point_ok)
    put("local_landmark_normalized_xyz", points / hand[:, None, None, None], point_ok)

    bones = points[..., 1:, :] - points[..., :-1, :]
    direction, has_length = _unit(bones, xp)
    bone_ok = point_ok[..., 1:] & point_ok[..., :-1] & has_length
    direction = put("finger_direction", direction, bone_ok)
    proximal, distal = direction[..., :-1, :], direction[..., 1:, :]
    bend_ok = bone_ok[..., :-1] & bone_ok[..., 1:]
    sine = xp.linalg.norm(_cross(proximal, distal, xp), axis=-1)
    cosine = xp.where(bend_ok, (proximal * distal).sum(axis=-1), 1.)
    put("joint_bend", xp.arctan2(sine, cosine), bend_ok)

    tips = points[..., -1, :]
    tip_ok = point_ok[..., -1]
    tip_pairs = tips[..., _RIGHT_TIP, :] - tips[..., _LEFT_TIP, :]
    tip_pair_ok = tip_ok[..., _RIGHT_TIP] & tip_ok[..., _LEFT_TIP]
    put("tip_pair_xyz", tip_pairs, tip_pair_ok)
    put("aperture", xp.linalg.norm(tip_pairs, axis=-1) / hand[:, None], tip_pair_ok)
    pinch = tip_pairs[..., :4, :]
    pinch_ok = tip_pair_ok[..., :4]
    put("pinch_xyz", pinch, pinch_ok)
    put("pinch_normalized_xyz", pinch / hand[:, None, None], pinch_ok)
    put("pinch_aperture", xp.linalg.norm(pinch, axis=-1) / hand[:, None], pinch_ok)

    if world_tip_xyz is None:
        if world_tip_mask is not None:
            raise ValueError("A world tip mask requires world tip locations")
        world_tip_xyz = xp.zeros_like(tips)
        world_ok = xp.zeros_like(tip_ok)
    else:
        if world_tip_xyz.shape != tips.shape:
            raise ValueError("Expected world tips ordered left/right and thumb-to-little")
        world_ok = _supplied_mask(world_tip_mask, xp.isfinite(world_tip_xyz).all(axis=-1), xp)
    attached = put("world_tip_xyz", world_tip_xyz, world_ok)
    cross = attached[..., 1, None, :, :] - attached[..., 0, :, None, :]
    cross_ok = world_ok[..., 0, :, None] & world_ok[..., 1, None, :]
    if cross_pair_mask is not None:
        if cross_pair_mask.shape != prefix:
            raise ValueError("Expected one cross-hand timing mask per batch item")
        cross_ok &= cross_pair_mask[..., None, None]
    put("cross_xyz", cross, cross_ok)
    put("cross_normalized_xyz", cross / pair, cross_ok)
    put("cross_aperture", xp.linalg.norm(cross, axis=-1) / pair, cross_ok)

    left_from_world = rotation[..., 0, :, :].swapaxes(-1, -2)
    separation = position[..., 1, :] - position[..., 0, :]
    separation_ok = _supplied_mask(wrist_pair_mask, position_ok.all(axis=-1), xp)
    relation_rotation_ok = _supplied_mask(wrist_pair_mask, rotation_ok.all(axis=-1), xp)
    put("wrist_separation", xp.linalg.norm(separation, axis=-1), separation_ok)
    relative_ok = separation_ok & rotation_ok[..., 0]
    relative = put("relative_wrist_xyz", _vector(left_from_world, separation), relative_ok)
    put("relative_wrist_normalized_xyz", relative / pair, relative_ok)
    put("relative_wrist_rotation", left_from_world @ rotation[..., 1, :, :], relation_rotation_ok, eye)
    return result


def robot_motion_features(wrist_xyz, wrist_rotation, local_landmark_xyz, world_tip_xyz, *,
                          model_palm_from_hand, hand_scale_m, pair_scale_m, wrist_xyz_mask=None,
                          wrist_rotation_mask=None, landmark_mask=None, world_tip_mask=None):
    """Use fixed model Home bases to express FK landmarks in the shared hand axes."""
    basis = _like(model_palm_from_hand, local_landmark_xyz)
    if basis.shape != (2, 3, 3):
        raise ValueError("Expected the two signed Home palm bases")
    local = _vector(basis.swapaxes(-1, -2)[:, None, None], local_landmark_xyz)
    return extract_motion_features(
        wrist_xyz, wrist_rotation, local, hand_scale_m=hand_scale_m, pair_scale_m=pair_scale_m,
        wrist_xyz_mask=wrist_xyz_mask, wrist_rotation_mask=wrist_rotation_mask, landmark_mask=landmark_mask,
        world_tip_xyz=world_tip_xyz, world_tip_mask=world_tip_mask,
    )


def _so3_log(rotation, xp):
    if xp is np:
        return Rotation.from_matrix(rotation.reshape(-1, 3, 3)).as_rotvec().reshape(*rotation.shape[:-2], 3)
    from ....hand2_cube_supermimic.rotations import so3_log

    return so3_log(rotation)


def motion_feature_velocity(current, previous, consecutive=True):
    """Backward motion on the 20 ms grid, valid only at two valid endpoints.

    ``consecutive`` is a scalar or a bool array with the shared batch prefix.
    Angular velocity is the SO(3) log of previous-transpose times current in
    rad/s. Other differences use the input feature frame and units per second.
    """
    xp = _backend(current["wrist_xyz"])
    prefix = current["wrist_xyz"].shape[:-2]
    contiguous = _like(consecutive, current["wrist_xyz_mask"])
    if contiguous.shape not in (prefix, ()):
        raise ValueError("Expected one transition validity mask per original row or batch item")
    result = {}

    def put(velocity, key, value):
        valid = current[f"{key}_mask"] & previous[f"{key}_mask"]
        valid &= contiguous[(...,) + (None,) * (valid.ndim - len(prefix))]
        result[velocity] = xp.where(valid[..., None], value / _DT_S, 0.)
        result[f"{velocity}_mask"] = valid

    for velocity, key in _VECTOR_VELOCITIES.items():
        put(velocity, key, current[key] - previous[key])
    for velocity, key in _ROTATION_VELOCITIES.items():
        relative = previous[key].swapaxes(-1, -2) @ current[key]
        put(velocity, key, _so3_log(relative, xp))
    return result


class CausalMotionHistory:
    """Retain one past HMB row while processing each root's storage partitions."""

    def __init__(self):
        self._previous = None
        self._last_tick_ns = None
        self._last_generation = None
        self._last_segment = None

    def extend(self, features, tick_ns, segment_id, generation_id, *, boundary_continues=False):
        """Append backward differences for one partition in original row order.

        A segment can span an HMB storage boundary only with explicit provenance
        from the caller. Generation labels must retain their root-level meaning
        across partitions. An elapsed time other than 20 ms invalidates a step.
        """
        tick = np.asarray(tick_ns)
        segment = np.asarray(segment_id)
        generation = np.asarray(generation_id)
        n = len(tick)
        if (tick.shape != (n,) or segment.shape != (n,) or generation.shape[0] != n or n == 0
                or features["wrist_xyz"].shape != (n, 2, 3)):
            raise ValueError("History needs one time, segment and generation identity per original nonempty row")
        if np.any(np.diff(tick) <= 0) or (self._last_tick_ns is not None and tick[0] <= self._last_tick_ns):
            raise ValueError("Motion history ticks must increase within one root")
        consecutive = np.zeros(n, dtype=bool)
        same_generation = (generation[1:] == generation[:-1]).reshape(n - 1, int(np.prod(generation.shape[1:])))
        consecutive[1:] = ((np.diff(tick) == TICK_NS) & (segment[1:] >= 0)
                           & (segment[1:] == segment[:-1]) & same_generation.all(axis=-1))
        if self._previous is not None and boundary_continues:
            consecutive[0] = (segment[0] >= 0 and self._last_segment >= 0
                              and tick[0] - self._last_tick_ns == TICK_NS
                              and np.array_equal(generation[0], self._last_generation))

        keys = (*_VECTOR_VELOCITIES.values(), *_ROTATION_VELOCITIES.values())
        current = {name: features[name] for key in keys for name in (key, f"{key}_mask")}
        earlier = current if self._previous is None else self._previous
        previous = {name: np.concatenate((earlier[name][:1], value[:-1]), axis=0) for name, value in current.items()}
        result = motion_feature_velocity(current, previous, consecutive)
        self._previous = {name: value[-1:].copy() for name, value in current.items()}
        self._last_tick_ns, self._last_segment = int(tick[-1]), int(segment[-1])
        self._last_generation = np.array(generation[-1], copy=True)
        return result


def _manus_order(topology):
    try:
        root, landmarks = semantic_order(topology)
        nodes = topology["joints"]
        names = {(node["chain_type"], node["joint_type"].upper()): node["original_order"] for node in nodes}
        order = np.asarray([root, *(names[name] for name in MANUS_NODE_NAMES[1:])], dtype=int)
        if set(order) != set(range(25)) or not np.array_equal(order[_LANDMARK_NODES], landmarks):
            raise ValueError("Node order differs from the named landmarks")
        by_index = {node["original_order"]: node for node in nodes}
        for name in CHAINS:
            previous = by_index[root]["node_id"]
            for chain, joint in MANUS_NODE_NAMES[1:]:
                if chain == name:
                    node = by_index[names[chain, joint]]
                    if node["parent_node_id"] != previous:
                        raise ValueError(f"MANUS {chain}/{joint} has the wrong parent")
                    previous = node["node_id"]
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("Unexpected named 25-node MANUS graph") from error
    return order


def _observation_pose(pose, mask):
    """Keep each observed component independently valid in its recorded frame."""
    xyz, quat = pose[..., :3], pose[..., 3:]
    xyz_ok = mask & np.isfinite(xyz).all(axis=-1)
    quat_ok = mask & np.isfinite(quat).all(axis=-1) & (abs(np.linalg.norm(quat, axis=-1) - 1.) <= 1e-5)
    return (np.where(xyz_ok[..., None], xyz, 0.), xyz_ok,
            np.where(quat_ok[..., None], quat, [0., 0., 0., 1.]), quat_ok)


def _rotation_from_xyzw(quat):
    if quat.size == 0:
        return np.empty((*quat.shape[:-1], 3, 3), dtype=quat.dtype)
    return Rotation.from_quat(quat.reshape(-1, 4)).as_matrix().reshape(*quat.shape[:-1], 3, 3)


class DirectHumanMotionPartition:
    """Read signed causal observations and use the supplied START rigid map.

    The source registered wrist describes an engineering proxy. The optional
    frozen proxy-from-canonical-hand attachment gives engineering world tips and
    bimanual vectors. Local finger geometry and raw observations do not depend
    on that attachment or on START. Physical anatomical calibration is unknown.
    """

    def __init__(self, data, metadata, sources, world_from_recording, *, hand_scale_m,
                 pair_scale_m, proxy_from_hand=None, start_active=None):
        if "cutoff_ns" not in data or "bracket_ns" in data:
            raise ValueError("Human motion features require the causal HMB stream")
        self.data = data
        self.sources = sources
        self.parameters = metadata.get("identity", {}).get("parameters", {})
        self.topologies = {}
        for item in metadata["topologies"]:
            key = item["stream"], item["version"]
            if key in self.topologies:
                raise ValueError("Repeated MANUS stream and topology version")
            self.topologies[key] = _manus_order(item)
        rows = len(data["tick_ns"])
        self.start_active = np.ones(rows, dtype=bool) if start_active is None else np.asarray(start_active, dtype=bool)
        if self.start_active.shape != (rows,):
            raise ValueError("Expected one START state per original HMB row")
        world = np.asarray(world_from_recording, dtype=np.float64)
        if world.shape == (4, 4):
            self.alignment = np.broadcast_to(_proper(world, (4, 4)), (rows, 4, 4)).copy()
        else:
            if world.shape != (rows, 4, 4):
                raise ValueError("Expected one rigid alignment or one per original HMB row")
            active_world = world[self.start_active]
            _proper(active_world, active_world.shape)
            self.alignment = np.where(self.start_active[:, None, None], world, np.eye(4))
        self.attachment = None if proxy_from_hand is None else _proper(proxy_from_hand, (2, 4, 4)).copy()
        self.hand_scale_m, self.pair_scale_m = _scale_array(hand_scale_m, pair_scale_m, self.alignment)

    def _source(self, tick, stream):
        if not self.data["pose_valid"][tick, stream]:
            return None
        i, second = self.data["source_index"][tick, stream]
        if not 0 <= i < len(self.sources) or second != -1:
            raise ValueError("Valid causal HMB observation must have one signed source")
        source = self.sources[i]
        if source["stream"] != STREAMS[stream]:
            raise ValueError("Causal source stream identity differs")
        if (not all(source.get(key, True) for key in ("source_eligible", "raw_valid", "fresh"))
                or source["capture_bounds_ns"][1] > self.data["tick_ns"][tick]
                or source["arrival_bounds_ns"][1] > self.data["cutoff_ns"][tick]):
            return None
        return source

    def _paired(self, left, right, parameter):
        # Signed HMB uses the union of the two capture intervals as its skew bound.
        if parameter not in self.parameters:
            return np.ones(len(self.start_active), dtype=bool)
        left_bounds = self.data["capture_bounds_ns"][:, left]
        right_bounds = self.data["capture_bounds_ns"][:, right]
        lower = np.minimum(left_bounds[:, 0], right_bounds[:, 0])
        upper = np.maximum(left_bounds[:, 1], right_bounds[:, 1])
        return upper - lower <= self.parameters[parameter]

    def _manus(self):
        n = len(self.start_active)
        poses = np.zeros((n, 2, 25, 7), dtype=np.float64)
        masks = np.zeros((n, 2, 25), dtype=bool)
        for row in range(n):
            for side in range(2):
                source = self._source(row, side)
                if source is None:
                    continue
                order = self.topologies[source["stream"], source["topology_id"]]
                poses[row, side] = self.data["pose"][row, side, order]
                masks[row, side] = self.data["node_mask"][row, side, order]
        return _observation_pose(poses, masks)

    def _trackers(self, streams):
        n = len(self.start_active)
        pose = np.zeros((n, 2, 7), dtype=np.float64)
        mask = np.zeros((n, 2), dtype=bool)
        for row in range(n):
            for side, stream in enumerate(streams):
                source = self._source(row, stream)
                if source is None or source["recorded_frame"] != "openvr_world":
                    continue
                pose[row, side] = self.data["pose"][row, stream, 0]
                mask[row, side] = self.data["node_mask"][row, stream, 0]
        return _observation_pose(pose, mask)

    def extract(self):
        """Return original row order with values and explicit field validity masks."""
        manus, manus_valid, manus_quat, manus_quat_valid = self._manus()
        points = manus[..., _LANDMARK_NODES, :] - manus[..., :1, None, :]
        point_mask = manus_valid[..., _LANDMARK_NODES] & manus_valid[..., :1, None]
        basis, basis_valid = _hand_basis(points, point_mask)
        canonical = _vector(basis.swapaxes(-1, -2)[..., None, None, :, :], points)
        canonical_mask = point_mask & basis_valid[..., None, None]

        registered, registered_valid, registered_quat, registered_quat_valid = self._trackers(_REGISTERED_WRIST_STREAMS)
        raw, raw_valid, raw_quat, raw_quat_valid = self._trackers(_RAW_WRIST_STREAMS)
        world_rotation = self.alignment[:, None, :3, :3]
        wrist = _vector(world_rotation, registered) + self.alignment[:, None, :3, 3]
        wrist_rotation = world_rotation @ _rotation_from_xyzw(registered_quat)
        wrist_valid = registered_valid & self.start_active[:, None]
        rotation_valid = registered_quat_valid & self.start_active[:, None]
        wrist_pair = self._paired(*_REGISTERED_WRIST_STREAMS, "left_right_skew_ns")
        manus_pair = self._paired(0, 1, "left_right_skew_ns")

        world_tip = world_tip_valid = None
        if self.attachment is not None:
            attached = _vector(self.attachment[:, None, :3, :3], canonical[..., -1, :])
            attached += self.attachment[:, None, :3, 3]
            world_tip = _vector(wrist_rotation[..., None, :, :], attached) + wrist[..., None, :]
            hand_wrist_pair = np.stack([
                self._paired(side, stream, "wrist_hand_skew_ns")
                for side, stream in enumerate(_REGISTERED_WRIST_STREAMS)
            ], axis=-1)
            world_tip_valid = canonical_mask[..., -1] & (wrist_valid & rotation_valid & hand_wrist_pair)[..., None]

        result = extract_motion_features(
            wrist, wrist_rotation, canonical, hand_scale_m=self.hand_scale_m, pair_scale_m=self.pair_scale_m,
            wrist_xyz_mask=wrist_valid, wrist_rotation_mask=rotation_valid, landmark_mask=canonical_mask,
            world_tip_xyz=world_tip, world_tip_mask=world_tip_valid, wrist_pair_mask=wrist_pair,
            cross_pair_mask=wrist_pair & manus_pair,
        )
        result.update(
            manus_node_xyz=manus, manus_node_xyz_mask=manus_valid,
            manus_node_xyzw=manus_quat, manus_node_xyzw_mask=manus_quat_valid,
            registered_wrist_xyz=registered, registered_wrist_xyz_mask=registered_valid,
            registered_wrist_xyzw=registered_quat, registered_wrist_xyzw_mask=registered_quat_valid,
            raw_tracker_xyz=raw, raw_tracker_xyz_mask=raw_valid,
            raw_tracker_xyzw=raw_quat, raw_tracker_xyzw_mask=raw_quat_valid,
        )
        return result
