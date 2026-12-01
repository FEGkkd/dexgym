"""Exercise V1-A on actual compiled geometry and deliberately invalid fixtures."""

import hashlib
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import pytest

from dexgym.tasks.direct.bimanual_hoi_s0.assets import build_scene, joint_manifest, load_model, validate_assets
from dexgym.tasks.direct.bimanual_hoi_s0.assets.build_assets import _assemble


def test_pin_and_compiled_assets():
    proof = validate_assets()
    assert all(proof[key]["status"] == "PASS" for key in ("A01", "A02", "A04"))
    manifest = proof["joint_manifest"]
    assert len(manifest["channels"]) == 40
    assert [ch["canonical_name"] for ch in manifest["channels"]][::20] == ["l_THJ0", "r_THJ0"]
    assert all(len(sites) == 5 for sites in manifest["fingertips"].values())


def test_build_is_portable_and_byte_reproducible(tmp_path):
    first = build_scene(tmp_path / "build_one")
    second = build_scene(tmp_path / "build_two")
    assert first.read_bytes() == second.read_bytes()
    manifest_name = "joint_manifest.json"
    assert (first.parent / manifest_name).read_bytes() == (second.parent / manifest_name).read_bytes()
    stl_sha = hashlib.sha256((first.parent / "meshes" / "cube1.stl").read_bytes()).hexdigest()
    assert stl_sha == "c37d677080ff64356d33d25db0428af9eba0234a11b79af968b1299ef0a6f6c7"
    m = mujoco.MjModel.from_xml_path(str(first))
    assert (m.nq, m.nv, m.nu) == (61, 58, 40)


@pytest.mark.parametrize(
    ("xpath", "attribute", "replacement", "case"),
    (
        ("asset/mesh[@name='cube1_mesh']", "scale", "0.01 0.01 0.01", "A01"),
        ("worldbody/body[@name='cube1']/inertial", "mass", "0.069", "A02"),
        ("worldbody/body[@name='cube1']/inertial", "diaginertia", "0.0001 0.0001 0.00004", "A02"),
    ),
)
def test_bad_object_inputs_detected(xpath, attribute, replacement, case):
    xml, meshes = _assemble(ground=False)
    tree = ET.fromstring(xml)
    tree.find(xpath).set(attribute, replacement)
    fixture = mujoco.MjModel.from_xml_string(ET.tostring(tree, encoding="unicode"), meshes)
    assert validate_assets(fixture)[case]["status"] == "FAIL"


def test_swapped_hand_channel_detected():
    fixture = load_model()
    left = fixture.actuator("l_THJ0").id
    right = fixture.actuator("r_THJ0").id
    row = fixture.actuator_trnid
    row[[left, right]] = row[[right, left]]
    with pytest.raises(ValueError, match="l_THJ0.*l_thumb_cmc_flex"):
        joint_manifest(fixture)


def test_floor_is_opt_in():
    floor = load_model(ground=True)
    assert np.allclose(floor.geom("ground").pos, 0)
    without_floor = load_model()
    with pytest.raises(KeyError):
        without_floor.geom("ground")
