"""Direct target identity, geometry, masks and causal history controls."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from dexgym.tasks.direct.wholebody_s05.data.synchronize import STREAMS
from dexgym.tasks.direct.wholebody_s05.v1.rmb.human_motion_features import (
    MANUS_NODE_NAMES,
    CausalMotionHistory,
    DirectHumanMotionPartition,
    extract_motion_features,
    landmark_basis,
    motion_feature_velocity,
    reference_scales,
    robot_motion_features,
    robot_proxy_wrist,
    so3_distance,
)
from dexgym.tasks.direct.wholebody_s05.v1.rmb.schema import TICK_NS


def _landmarks():
    knuckles = np.array([[.028, .050, -.013], [.064, .029, 0.], [.068, .010, .002],
                         [.062, -.013, -.001], [.057, -.034, 0.]])
    directions = np.array([[.009, .012, -.009], [.015, .001, 0.], [.019, 0., -.004],
                           [.015, -.001, 0.], [.013, -.003, 0.]])
    offsets = directions[:, None, :] * np.arange(4)[None, :, None]
    left = knuckles[:, None, :] + offsets
    left[0, -1, 2] -= .004
    return np.stack((left, left * [1., -1., 1.]))


def _partition(rows=3):
    rng = np.random.default_rng(499)
    landmarks = _landmarks()
    wrist = np.array([[.2, .3, .4], [.5, -.3, .38]])
    wrist_quat = Rotation.from_rotvec([[.21, -.19, .11], [.17, .07, -.24]]).as_quat()
    tick = np.arange(rows) * TICK_NS
    data = {
        "tick_ns": tick, "cutoff_ns": tick.copy(),
        "pose": np.zeros((rows, len(STREAMS), 25, 7)),
        "node_mask": np.zeros((rows, len(STREAMS), 25), dtype=bool),
        "pose_valid": np.ones((rows, len(STREAMS)), dtype=bool),
        "source_index": np.full((rows, len(STREAMS), 2), -1),
    }
    data["pose"][..., 6] = 1.
    topologies, sources, source_slots = [], [], []
    for side in range(2):
        permutation = rng.permutation(25)
        source_slots.append(np.argsort(permutation))
        finger_index = {chain: i for i, chain in enumerate(dict.fromkeys(c for c, _ in MANUS_NODE_NAMES[1:]))}
        joint_index = {joint: i for i, joint in enumerate(("MCP", "PIP", "DIP", "TIP"))}
        nodes = []
        points = [np.zeros(3)]
        for index, (chain, joint) in enumerate(MANUS_NODE_NAMES):
            identifier = 11 * index + 41
            parent = identifier - 11 if joint not in {"Root", "MCP"} else 41
            nodes.append(dict(chain_type=chain, joint_type=joint, node_id=identifier,
                              parent_node_id=parent, original_order=int(source_slots[side][index])))
            if joint == "Root":
                continue
            finger = landmarks[side, finger_index[chain]]
            points.append((finger[1] + finger[2]) * .5 if joint == "IP" else finger[joint_index[joint]])
        topology = {"stream": STREAMS[side], "version": f"manus-{side}", "joints": nodes[::-1]}
        topologies.append(topology)
        offset = np.array([.03, .02, -.04])
        data["pose"][:, side, :, :3] = (np.array(points) + offset)[permutation]
        data["node_mask"][:, side] = True
        for stream in (2 + side, 4 + side):
            data["pose"][:, stream, 0, :3] = wrist[side] + (.02 if stream >= 4 else 0.)
            data["pose"][:, stream, 0, 3:] = wrist_quat[side]
            data["node_mask"][:, stream, 0] = True
    for row, stamp in enumerate(tick):
        for stream, name in enumerate(STREAMS):
            data["source_index"][row, stream, 0] = len(sources)
            sources.append({"stream": name, "topology_id": f"manus-{stream}",
                            "capture_bounds_ns": [stamp - 2, stamp - 1],
                            "arrival_bounds_ns": [stamp, stamp], "recorded_frame": "openvr_world"})
    return data, {"topologies": topologies}, sources, source_slots


def _extract(data, meta, sources, **kwargs):
    alignment = kwargs.pop("world_from_recording", np.eye(4))
    return DirectHumanMotionPartition(
        data, meta, sources, alignment, hand_scale_m=[.07, .08], pair_scale_m=.5, **kwargs,
    ).extract()


def test_named_observations_and_engineering_proxy_are_independent_of_robot_references():
    data, meta, sources, slots = _partition()
    alignment = np.eye(4)
    alignment[:3, :3] = Rotation.from_euler("z", .52).as_matrix()
    alignment[:3, 3] = [.18, -.12, .23]
    attachment = np.stack((np.eye(4), np.eye(4)))
    attachment[0, :3, 3] = [.003, -.02, .02]
    start = [False, True, True]
    features = _extract(data, meta, sources, world_from_recording=alignment, proxy_from_hand=attachment,
                        start_active=start)
    wrist = data["pose"][1, 2:4, 0, :3]
    expected = (alignment[:3, :3] @ wrist.T).T + alignment[:3, 3]
    np.testing.assert_allclose(features["wrist_xyz"][1], expected)
    np.testing.assert_allclose(features["wrist_rotation"][1], alignment[:3, :3] @ Rotation.from_quat(
        data["pose"][1, 2:4, 0, 3:]).as_matrix())
    np.testing.assert_array_equal(features["registered_wrist_xyz"][0], wrist)
    assert not features["wrist_xyz_mask"][0].any()
    assert not features["cross_xyz_mask"][0].any()
    assert features["local_landmark_xyz_mask"][0].all()
    assert features["manus_node_xyz"].shape == (3, 2, 25, 3)
    assert features["world_tip_xyz"].shape == (3, 2, 5, 3)
    assert features["tip_pair_xyz"].shape == (3, 2, 10, 3)
    assert features["cross_xyz"].shape == (3, 5, 5, 3)

    raw = features["manus_node_xyz"][1, 0]
    np.testing.assert_equal(raw, data["pose"][1, 0, slots[0], :3])
    np.testing.assert_allclose(features["local_landmark_xyz"][1], np.einsum(
        "sij,sfki->sfkj", landmark_basis(_landmarks()), _landmarks()), atol=1e-16)
    tips = features["world_tip_xyz"][1]
    np.testing.assert_allclose(features["cross_xyz"][1, 1, 4], tips[1, 4] - tips[0, 1])
    np.testing.assert_allclose(features["cross_xyz"][1, 4, 1], tips[1, 1] - tips[0, 4])
    left_from_world = features["wrist_rotation"][1, 0].T
    np.testing.assert_allclose(features["relative_wrist_xyz"][1], left_from_world @ (expected[1] - expected[0]))
    np.testing.assert_allclose(features["relative_wrist_rotation"][1],
                               left_from_world @ features["wrist_rotation"][1, 1])
    np.testing.assert_allclose(features["wrist_separation"][1], np.linalg.norm(expected[1] - expected[0]))

    # Moving the IP that is present on the Index chain changes only raw nodes.
    ip = MANUS_NODE_NAMES.index(("Index", "IP"))
    data["pose"][1, 0, slots[0][ip], :3] += 1.
    data["q_nominal"] = data["q_measured"] = np.ones((3, 54)) * 9.
    changed = _extract(data, meta, sources, world_from_recording=alignment, proxy_from_hand=attachment,
                       start_active=start)
    assert np.linalg.norm(changed["manus_node_xyz"][1, 0, ip] - raw[ip]) > 1.
    for key in set(features) - {"manus_node_xyz"}:
        np.testing.assert_array_equal(features[key], changed[key], err_msg=key)


def test_a_source_swap_is_rejected_and_future_observations_are_masked():
    data, meta, sources, _ = _partition()
    right_wrist = data["source_index"][1, 3, 0]
    sources[right_wrist]["arrival_bounds_ns"][1] += 1.
    features = _extract(data, meta, sources, proxy_from_hand=np.broadcast_to(np.eye(4), (2, 4, 4)))
    assert features["wrist_xyz_mask"][1, 0]
    assert not features["wrist_xyz_mask"][1, 1]
    assert not features["relative_wrist_xyz_mask"][1]
    assert not features["cross_xyz_mask"][1].any()
    assert features["pinch_xyz_mask"][1].all()
    np.testing.assert_array_equal(features["wrist_xyz"][1, 1], np.zeros(3))
    data["source_index"][0, :2, 0] = data["source_index"][0, :2, 0][::-1]
    with pytest.raises(ValueError, match="stream identity"):
        _extract(data, meta, sources)


def test_named_joint_swap_and_partial_dependency_masks():
    data, meta, sources, slots = _partition()
    index_tip = MANUS_NODE_NAMES.index(("Index", "TIP"))
    data["node_mask"][1, 0, slots[0][index_tip]] = False
    data["pose"][1, 0, slots[0][index_tip], :3] = np.nan
    features = _extract(data, meta, sources)
    assert not features["world_tip_xyz_mask"].any()  # no engineering attachment
    np.testing.assert_array_equal(features["pinch_xyz_mask"][1, 0], [False, True, True, True])
    np.testing.assert_array_equal(features["finger_direction_mask"][1, 0, 1], [True, True, False])
    np.testing.assert_array_equal(features["joint_bend_mask"][1, 0, 1], [True, False])
    assert not features["manus_node_xyz_mask"][1, 0, index_tip]
    assert all(np.isfinite(value).all() for value in features.values())

    joints = {node["joint_type"]: node for node in meta["topologies"][0]["joints"] if node["chain_type"] == "Index"}
    joints["DIP"]["joint_type"], joints["TIP"]["joint_type"] = "TIP", "DIP"
    with pytest.raises(ValueError, match="named 25-node MANUS"):
        _extract(data, meta, sources)


def test_future_coordinate_changes_preserve_the_prefix_and_reflected_bases_are_masked():
    data, meta, sources, slots = _partition()
    earlier = _extract(data, meta, sources)
    data["pose"][2, 2:4, 0, :3] += .1
    data["pose"][2, 0, slots[0][-1], :3] += .03
    later = _extract(data, meta, sources)
    assert not np.array_equal(later["wrist_xyz"][2], earlier["wrist_xyz"][2])
    assert not np.array_equal(later["local_landmark_xyz"][2], earlier["local_landmark_xyz"][2])
    for key, expected in earlier.items():
        np.testing.assert_array_equal(later[key][:2], expected[:2], err_msg=key)

    reflection = np.broadcast_to(np.eye(3), (2, 3, 3)).copy()
    reflection[0, 0, 0] = -1.
    invalid = extract_motion_features(np.zeros((2, 3)), reflection, _landmarks(),
                                      hand_scale_m=[.07, .08], pair_scale_m=.5)
    np.testing.assert_array_equal(invalid["wrist_rotation_mask"], [False, True])
    assert invalid["wrist_xyz_mask"].all()
    assert not invalid["relative_wrist_xyz_mask"]
    np.testing.assert_array_equal(invalid["wrist_rotation"][0], np.eye(3))


def test_capture_interval_skew_masks_only_the_dependent_geometry():
    data, meta, sources, _ = _partition()
    data["capture_bounds_ns"] = np.array([source["capture_bounds_ns"] for source in sources]).reshape(3, 6, 2)
    meta["identity"] = {"parameters": {"left_right_skew_ns": 4, "wrist_hand_skew_ns": 5}}
    data["capture_bounds_ns"][1, 1, :] -= 6
    data["capture_bounds_ns"][2, 3, :] -= 7
    features = _extract(data, meta, sources, proxy_from_hand=np.broadcast_to(np.eye(4), (2, 4, 4)))
    np.testing.assert_array_equal(features["wrist_separation_mask"], [True, True, False])
    assert features["wrist_xyz_mask"].all()
    assert features["pinch_xyz_mask"].all()
    assert features["world_tip_xyz_mask"][0].all()
    assert features["world_tip_xyz_mask"][1:, 0].all()
    assert not features["world_tip_xyz_mask"][1:, 1].any()
    assert not features["cross_xyz_mask"][1:].any()


def test_robot_proxy_and_comparison_scales_are_fixed():
    palm = np.array([[.02, .29, .43], [.19, -.21, .45]])
    palm_rotation = Rotation.from_rotvec([[.1, -.21, .15], [.22, .35, -.11]]).as_matrix()
    attachment = np.broadcast_to(np.eye(4), (2, 4, 4)).copy()
    attachment[:, :3, :3] = Rotation.from_rotvec([[.3, .05, -.1], [-.12, .17, -.04]]).as_matrix()
    attachment[:, :3, 3] = [[.01, -.02, .03], [-.02, .03, -.01]]
    proxy, rotation = robot_proxy_wrist(palm, palm_rotation, attachment)
    np.testing.assert_allclose(rotation @ attachment[:, :3, :3], palm_rotation)
    np.testing.assert_allclose(proxy + np.einsum("sij,sj->si", rotation, attachment[:, :3, 3]), palm)
    points = _landmarks()
    scales, pair = reference_scales(points, proxy)
    basis = landmark_basis(points)
    tips = palm[:, None] + np.einsum("sij,sfj->sfi", palm_rotation, points[..., -1, :])
    features = robot_motion_features(proxy, rotation, points, tips, model_palm_from_hand=basis,
                                     hand_scale_m=scales, pair_scale_m=pair)
    np.testing.assert_allclose(features["world_tip_xyz"], tips)
    np.testing.assert_allclose(features["pinch_aperture"], np.linalg.norm(features["pinch_xyz"], axis=-1) / scales[:, None])
    np.testing.assert_allclose(features["cross_normalized_xyz"], features["cross_xyz"] / pair)


def test_backward_history_respects_grid_segment_generation_and_explicit_storage_boundary():
    positions = np.zeros((7, 2, 3))
    positions[:, :, 0] = np.arange(7)[:, None] * .01
    angles = np.repeat(np.arange(7), 2) * .04
    rotations = Rotation.from_rotvec(angles[:, None] * [0., 0., 1.]).as_matrix().reshape(7, 2, 3, 3)
    local = np.broadcast_to(_landmarks(), (7, 2, 5, 4, 3)).copy()
    landmarks_valid = np.ones(local.shape[:-1], dtype=bool)
    landmarks_valid[1, 0, 1, 3] = False
    features = extract_motion_features(positions, rotations, local, hand_scale_m=[.08, .07], pair_scale_m=.4,
                                       landmark_mask=landmarks_valid)
    history = CausalMotionHistory()
    ticks = np.array([3, 4, 5, 6, 7, 8, 10]) * TICK_NS

    def portion(lo, hi, segment, generation, **kwargs):
        return history.extend({key: value[lo:hi] for key, value in features.items()},
                              ticks[lo:hi], segment, generation, **kwargs)

    first = portion(0, 3, [1, 1, 1], [7, 7, 8])
    np.testing.assert_array_equal(first["wrist_linear_velocity_mask"][:, 0], [False, True, False])
    assert not first["local_landmark_velocity_mask"][1, 0, 1, 3]
    np.testing.assert_allclose(first["wrist_linear_velocity"][1, 0], [.5, 0., 0.])
    np.testing.assert_allclose(first["wrist_angular_velocity"][1, 0], [0., 0., 2.])
    second = portion(3, 7, [0, 1, 1, 1], [8, 8, 9, 9], boundary_continues=True)
    np.testing.assert_array_equal(second["wrist_linear_velocity_mask"][:, 0], [True, False, False, False])
    np.testing.assert_allclose(second["wrist_angular_velocity"][0, 0], [0., 0., 2.])
    with pytest.raises(ValueError, match="increase within one root"):
        portion(3, 7, [0, 1, 1, 1], [8, 8, 9, 9])


def test_numpy_torch_parity_and_finite_degenerate_gradients():
    torch = pytest.importorskip("torch")
    points = _landmarks()[None].copy()
    points[:, 0, 1, 1] = points[:, 0, 1, 0]
    points[:, 0, 0, -1] = points[:, 0, 1, -1]
    wrist = np.array([[[.2, .3, .4], [.5, -.3, .38]]])
    rot = Rotation.from_rotvec([[.0, .0, .0], [.17, .07, -.24]]).as_matrix()[None]
    tips = points[..., -1, :] + wrist[..., None, :]
    point_tensor, wrist_tensor, rot_tensor, tip_tensor = [
        torch.tensor(array, requires_grad=True) for array in (points, wrist, rot, tips)
    ]
    np_features = extract_motion_features(wrist, rot, points, hand_scale_m=[.07, .08], pair_scale_m=.5,
                                         world_tip_xyz=tips)
    features = extract_motion_features(wrist_tensor, rot_tensor, point_tensor, hand_scale_m=[.07, .08],
                                       pair_scale_m=.5, world_tip_xyz=tip_tensor)
    for key, value in features.items():
        np.testing.assert_allclose(value.detach().numpy(), np_features[key], atol=1e-12, err_msg=key)
    np_velocity = motion_feature_velocity(np_features, np_features)
    velocity = motion_feature_velocity(features, features)
    for key, value in velocity.items():
        np.testing.assert_allclose(value.detach().numpy(), np_velocity[key], atol=1e-12, err_msg=key)
    axis = Rotation.from_rotvec([np.pi - 1e-7, 0., 0.]).as_matrix()
    expected = so3_distance(np.eye(3), axis)
    np.testing.assert_allclose(expected, np.pi - 1e-7, atol=1e-12)
    target = torch.tensor(np.broadcast_to(axis, rot.shape).copy())
    objective = sum(value.square().sum() for key, value in (features | velocity).items() if not key.endswith("_mask"))
    objective += so3_distance(rot_tensor, target).sum()
    objective.backward()
    assert all(value.grad is not None and value.grad.isfinite().all()
               for value in (point_tensor, wrist_tensor, rot_tensor, tip_tensor))
