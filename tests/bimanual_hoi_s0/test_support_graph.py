"""The support graph finds pick-up, joint hold, transfer and put-down from contact and height alone."""
import numpy as np
import pytest

from dexgym.tasks.direct.bimanual_hoi_s0.support_graph import grip_plan, rest_intervals, segments, support_labels


def scene(n, left, right, table):
    engaged, resting = np.zeros((n, 2)), np.zeros(n, bool)
    for hand, spans in enumerate((left, right)):
        for a, b in spans:
            engaged[a:b, hand] = 1
    for a, b in table:
        resting[a:b] = True
    return engaged, resting, np.where(resting, 0., .1)


def test_transfer_gives_each_hand_one_grip():
    engaged, resting, low = scene(400, [(60, 260)], [(200, 400)], [(0, 90)])
    label = support_labels(engaged, resting)
    assert [s.name for s in segments(label)] == ["table", "table+left", "left", "both", "right"]
    plan = grip_plan(label, low)
    left, right = plan["left"], plan["right"]
    assert left["close"][1] <= 90 - 8 and left["reach"][1] < left["close"][0]   # closed before the lift
    assert left["open"][0] > 200 and left["open"][1] <= 260                      # opens once the other hand holds
    assert right["close"][0] < 200 < right["close"][1] < 260 - 10
    assert "open" not in right and right["leave"][0] >= 399                      # held to the end


def test_two_hand_clip_needs_no_grip():
    engaged, resting, low = scene(300, [(0, 300)], [(0, 300)], [])
    assert grip_plan(support_labels(engaged, resting), low) == {}


def test_one_hand_pick_and_place():
    engaged, resting, low = scene(300, [], [(50, 260)], [(0, 80), (230, 300)])
    plan = grip_plan(support_labels(engaged, resting), low)
    assert list(plan) == ["right"] and plan["right"]["leave"][0] == 230


def test_an_object_set_down_tilted_is_held_until_it_stands():
    engaged, resting, low = scene(300, [], [(50, 300)], [(0, 80), (200, 300)])
    label = support_labels(engaged, resting)
    plan = grip_plan(label, low, rest=[[0, 79], [240, 299]])["right"]
    assert plan["leave"] == (240, 264) and plan["table_frame"] == 50 and plan["stand"] == 240
    assert grip_plan(label, low, rest=[[0, 79]])["right"]["leave"][0] == 200


def test_two_separate_holds_are_reported():
    engaged, resting, low = scene(400, [(20, 100), (250, 380)], [(80, 270)], [])
    with pytest.raises(ValueError, match="two separate holds"):
        grip_plan(support_labels(engaged, resting), low)


def test_flicker_is_ignored_and_a_tipping_object_is_not_at_rest():
    engaged, resting, _ = scene(200, [(50, 200)], [], [(0, 100)])
    engaged[120:123, 0] = 0
    label = support_labels(engaged, resting)
    assert [s.name for s in segments(label)] == ["table", "table+left", "left"]
    pose = np.tile([0, 0, 0, 0, 0, 0, 1.], (200, 1))
    pose[70:, 0] = np.linspace(0, .2, 130)
    first, last = rest_intervals(label, pose)[0]
    assert first == 0 and 69 <= last < 76


def test_load_frames_cover_the_tilts_of_the_carry():
    from scipy.spatial.transform import Rotation

    from dexgym.tasks.direct.bimanual_hoi_s0.support_graph import load_frames

    angle = np.r_[np.zeros(40), np.linspace(0, 90, 41), np.full(19, 45)]
    pose = np.c_[np.zeros((100, 3)), Rotation.from_euler("x", angle[:, None], degrees=True).as_quat()]
    picked = load_frames(pose, range(100), 3)
    assert picked[0] == 0 and 80 in picked and any(abs(angle[f] - 45) < 2 for f in picked)
    turned = pose.copy()  # turning about the vertical does not change the load
    turned[:, 3:] = Rotation.from_euler("z", np.linspace(0, 180, 100)[:, None], degrees=True).as_quat()
    assert load_frames(turned, range(100), 2)
