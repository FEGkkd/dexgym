"""Extract the pinned Hand2.2 overlay and build one portable scene for both backends."""

import argparse
import hashlib
import json
import math
import os
import struct
import xml.etree.ElementTree as ET
from collections import Counter
from copy import deepcopy
from pathlib import Path


ROOT = Path(__file__).resolve().parent
SOURCE_XML = ROOT.parents[3] / "assets/marvin_wuji/hand2_2/generated/dual_arm_marvin.xml"
PHYSICS_JSON = ROOT / "cube1_physics.json"
PROVENANCE_JSON = ROOT / "provenance.json"
FINGERS = (
    ("THJ", "thumb", ("cmc_flex", "cmc_abd", "mcp", "ip")),
    ("FFJ", "index_finger", ("mcp_flex", "mcp_abd", "pip", "dip")),
    ("MFJ", "middle_finger", ("mcp_flex", "mcp_abd", "pip", "dip")),
    ("RFJ", "ring_finger", ("mcp_flex", "mcp_abd", "pip", "dip")),
    ("LFJ", "pinky", ("mcp_flex", "mcp_abd", "pip", "dip")),
)
SIDES = (("l", "left"), ("r", "right"))
ACTUATOR_BINDINGS = tuple(
    (s, side, f"{sdk}{index}", f"{s}_{finger}_{joint}", f"{s}_{sdk}{index}")
    for s, side in SIDES
    for sdk, finger, joints in FINGERS
    for index, joint in enumerate(joints)
)


def numbers(values):
    return " ".join(str(float(value)) for value in values)


def _sha256(payload):
    return hashlib.sha256(payload).hexdigest()


def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def _dot(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True))


def _subtract(a, b):
    return tuple(x - y for x, y in zip(a, b, strict=True))


def inspect_stl(payload):
    """Read the original binary STL and test topology, signed volume and face half-spaces."""
    if len(payload) < 84:
        raise ValueError("Truncated binary STL")
    triangle_count = struct.unpack_from("<I", payload, 80)[0]
    if triangle_count == 0 or len(payload) != 84 + 50 * triangle_count:
        raise ValueError("Invalid binary STL triangle count")
    triangles = []
    for i in range(triangle_count):
        data = struct.unpack_from("<12fH", payload, 84 + 50 * i)
        triangles.append(tuple(tuple(data[j:j + 3]) for j in (3, 6, 9)))
    vertices = set(vertex for triangle in triangles for vertex in triangle)
    if not all(math.isfinite(x) for vertex in vertices for x in vertex):
        raise ValueError("STL coordinates must be finite")
    edges = Counter((a, b) for triangle in triangles for a, b in zip(triangle, triangle[1:] + triangle[:1]))
    watertight = all(a != b and count == 1 and edges[b, a] == 1 for (a, b), count in edges.items())
    convex = True
    for a, b, c in triangles:
        normal = _cross(_subtract(b, a), _subtract(c, a))
        convex &= bool(_dot(normal, normal) and all(_dot(normal, _subtract(v, a)) <= 1e-8 for v in vertices))
    bounds = [[reduce_axis(v[k] for v in vertices) for k in range(3)] for reduce_axis in (min, max)]
    return dict(
        sha256=_sha256(payload), bounds_mm=bounds, vertex_count=len(vertices), triangle_count=triangle_count,
        volume_mm3=sum(_dot(a, _cross(b, c)) for a, b, c in triangles) / 6, watertight=watertight, convex=convex,
    )


def _inverse_mount(wrist):
    """Transform the original official mount into the now-top-level palm frame."""
    x, y, z = map(float, wrist.get("pos", "0 0 0").split())
    q = tuple(map(float, wrist.get("quat", "1 0 0 0").split()))
    norm = math.sqrt(_dot(q, q))
    w, i, j, k = (q[0] / norm, -q[1] / norm, -q[2] / norm, -q[3] / norm)
    vector = (i, j, k)
    position = (-x, -y, -z)
    cross = _cross(vector, position)
    double_cross = _cross(vector, cross)
    inverse_pos = tuple(p + 2.0 * (w * a + b) for p, a, b in zip(position, cross, double_cross, strict=True))
    return numbers(inverse_pos), numbers((w, i, j, k))


def _get(root, xpath):
    element = root.find(xpath)
    if element is None:
        raise ValueError(f"Pinned Hand2.2 overlay missing {xpath}")
    return element


def _inputs():
    config = json.loads(PHYSICS_JSON.read_text(encoding="utf-8"))
    provenance = json.loads(PROVENANCE_JSON.read_text(encoding="utf-8"))
    source = SOURCE_XML.read_bytes().replace(b"\r\n", b"\n")
    if _sha256(source) != provenance["hand_overlay_sha256_lf"]:
        raise ValueError(f"Hand2.2 source hash mismatch: {SOURCE_XML}")
    stl = (ROOT / config["stl"]["path"]).read_bytes()
    stl_checks = inspect_stl(stl)
    for name, value in stl_checks.items():
        if value != config["stl"][name]:
            raise ValueError(f"Cube1 STL {name} differs from pinned original: {value}")
    dims = [
        (b - a) * config["stl"]["scale_to_m"]
        for a, b in zip(*stl_checks["bounds_mm"], strict=True)
    ]
    if dims != config["dimensions_m"] or [2 * x for x in config["collision_half_size_m"]] != dims:
        raise ValueError("Cube1 visual and collision dimensions must match the original STL")
    return ET.fromstring(source), config, provenance, stl, stl_checks


def _hand(root, short, side, x, armature):
    original = _get(root, f".//body[@name='{short}_mount']")
    mount = deepcopy(original)
    wrist = _get(mount, f"body[@name='{short}_wrist']")
    mount.remove(wrist)
    position, quaternion = _inverse_mount(wrist)
    mount.set("pos", position)
    mount.set("quat", quaternion)
    wrist.set("name", f"{side}_wrist")
    wrist.set("pos", f"{x} 0 1.0")
    wrist.set("quat", "1 0 0 0")
    wrist.insert(1, ET.Element("joint", dict(
        name=f"{side}_wrist_free", type="free", limited="false", armature=str(armature),
    )))
    wrist.append(mount)
    return wrist


def _add_cube(world, asset, config):
    stl_config = config["stl"]
    ET.SubElement(asset, "mesh", {
        "name": "cube1_mesh", "file": stl_config["path"], "scale": numbers([stl_config["scale_to_m"]] * 3),
    })
    cube = ET.SubElement(world, "body", {"name": "cube1", "pos": "0 0 0.82"})
    ET.SubElement(cube, "freejoint", {"name": "cube1_free", "align": "false"})
    ET.SubElement(cube, "inertial", dict(
        pos=numbers(config["com_m"]), mass=str(config["mass_kg"]),
        quat=numbers(config["principal_axes_wxyz"]), diaginertia=numbers(config["principal_inertia_kg_m2"]),
    ))
    ET.SubElement(cube, "geom", dict(
        name="cube1_visual", type="mesh", mesh="cube1_mesh", contype="0", conaffinity="0",
        mass="0", group="1", rgba="0.34 0.54 0.79 1",
    ))
    contact = config["contact"]
    ET.SubElement(cube, "geom", dict(
        name="cube1_collision", type="box", size=numbers(config["collision_half_size_m"]), mass="0",
        rgba="0.34 0.54 0.79 0.25", group="2", friction=numbers(contact["friction"]),
        solref=numbers(contact["solref"]), solimp=numbers(contact["solimp"]), condim=str(contact["condim"]),
        priority=str(contact["priority"]), margin=str(contact["margin_m"]), gap=str(contact["gap_m"]),
        contype=str(contact["contype"]), conaffinity=str(contact["conaffinity"]),
    ))


RESPONSE_JSON = ROOT / "cube1_response_20261112.json"
RESPONSE_SHA = "ca15c190411606114fc51c7f5acd3b9a5b49da7eab01392008167d7805751036"


def response_profile():
    mode = os.environ.get("DEXGYM_CUBE1_RESPONSE", "legacy")
    if mode not in {"legacy", "nov12", "r17"}:
        raise ValueError("Invalid DEXGYM_CUBE1_RESPONSE")
    return mode


def apply_hand_response(root, *, compensate):
    """Fit for Hand 2.2 only. Leave force limits and all contact parameters intact."""
    payload = RESPONSE_JSON.read_bytes()
    if hashlib.sha256(payload).hexdigest() != RESPONSE_SHA:
        raise ValueError("Unexpected hand response calibration")
    cfg = json.loads(payload)
    gains = dict(zip(cfg["joint_names"], zip(cfg["kp"], cfg["kd"], strict=True), strict=True))
    for _, _, _, joint, name in ACTUATOR_BINDINGS:
        node = _get(root, f"actuator/*[@name='{name}']")
        if node.tag != "general" or node.get("joint") != joint or node.get("biastype") != "affine":
            raise ValueError(f"Unexpected Hand 2.2 servo {name}")
        kp, kd = gains[joint]
        node.set("gainprm", str(kp))
        node.set("biasprm", numbers([0, -kp, -kd]))
    if compensate:
        # The full teleop plant already supplies full bias. The floating native hands do not.
        for side in ("left", "right"):
            wrist = _get(root, f"worldbody/body[@name='{side}_wrist']")
            for body in wrist.iter("body"):
                body.set("gravcomp", "1")


def _add_library_object(world, assets, meshes, config, directory):
    """A registered rigid object: visual mesh, convex collision parts and asset.json mass properties.

    The free body and geom names stay those of the cube slot, so every consumer of the scene layout is unchanged.
    """
    record = json.loads((directory / "asset.json").read_text(encoding="utf-8"))
    parts = json.loads((directory / "collision.json").read_text(encoding="utf-8"))["geoms"]
    files = [("cube1_mesh", record["mesh"])]
    if not parts or any(part["type"] != "mesh" for part in parts):
        raise ValueError(f"{directory} needs convex mesh collision parts")
    files += [(f"object_part_{i:02d}", part["file"]) for i, part in enumerate(parts)]
    for name, relative in files:
        payload = (directory / relative).read_bytes()
        if name == "cube1_mesh" and _sha256(payload) != record["mesh_sha256"]:
            raise ValueError(f"{directory / relative} differs from the registered mesh")
        meshes[f"object_{Path(relative).name}"] = payload
        ET.SubElement(assets, "mesh", dict(name=name, file=f"object_{Path(relative).name}"))
    mass = float(record["mass_kg"])
    inertia = [[value * mass for value in row] for row in record["inertia_per_kg_m2"]]
    body = ET.SubElement(world, "body", {"name": "cube1", "pos": "0 0 0.82"})
    ET.SubElement(body, "freejoint", {"name": "cube1_free", "align": "false"})
    ET.SubElement(body, "inertial", dict(
        pos=numbers(record["center_of_mass_m"]), mass=str(mass),
        fullinertia=numbers([inertia[0][0], inertia[1][1], inertia[2][2], inertia[0][1], inertia[0][2],
                             inertia[1][2]])))
    ET.SubElement(body, "geom", dict(name="cube1_visual", type="mesh", mesh="cube1_mesh", contype="0", conaffinity="0",
                                     mass="0", group="1", rgba="0.34 0.54 0.79 1"))
    contact = config["contact"]  # same solver and friction settings as the cube
    for i in range(len(parts)):
        ET.SubElement(body, "geom", dict(
            name="cube1_collision" if i == 0 else f"object_collision_{i:02d}", type="mesh", mesh=f"object_part_{i:02d}",
            mass="0", rgba="0.34 0.54 0.79 0.25", group="2", friction=numbers(contact["friction"]),
            solref=numbers(contact["solref"]), solimp=numbers(contact["solimp"]), condim=str(contact["condim"]),
            priority=str(contact["priority"]), margin=str(contact["margin_m"]), gap=str(contact["gap_m"]),
            contype=str(contact["contype"]), conaffinity=str(contact["conaffinity"])))


def _assemble(*, ground, object_directory=None):
    template, config, provenance, stl, _ = _inputs()
    root = ET.Element("mujoco", {"model": "bimanual_hoi_s0_v1a"})
    compiler = deepcopy(_get(template, "compiler"))
    compiler.attrib.update(meshdir="meshes", alignfree="false", inertiafromgeom="false", balanceinertia="false")
    root.append(compiler)
    root.append(deepcopy(_get(template, "option")))
    root.append(deepcopy(_get(template, "visual")))
    root.append(deepcopy(_get(template, "default")))
    assets = ET.SubElement(root, "asset")
    world = ET.SubElement(root, "worldbody")
    ET.SubElement(world, "camera", dict(name="overview", pos="0 -0.85 1.22", xyaxes="1 0 0 0 0.42 0.9075"))
    ET.SubElement(world, "light", dict(name="key", pos="0 -0.35 1.9", dir="0 0 -1", directional="true"))
    armature = provenance["wrist_free_joint_virtual_armature"]["translation_kg"]
    for (short, side), x in zip(SIDES, (-0.26, 0.26), strict=True):
        world.append(_hand(template, short, side, x, armature))
    referenced = {(key, node.get(key)) for node in world.iter() for key in ("mesh", "material") if key in node.attrib}
    meshes = {}
    for node in _get(template, "asset"):
        ident = (node.tag, node.get("name"))
        if ident in referenced:
            assets.append(deepcopy(node))
            if node.tag == "mesh":
                filename = node.get("file")
                meshes[filename] = (SOURCE_XML.parent / "meshes" / filename).read_bytes()
            referenced.remove(ident)
    if referenced:
        raise ValueError(f"Missing referenced Hand2.2 assets: {sorted(referenced)}")
    if object_directory is None:
        _add_cube(world, assets, config)
        meshes[config["stl"]["path"]] = stl
    else:
        _add_library_object(world, assets, meshes, config, Path(object_directory))
    if ground:
        ET.SubElement(world, "geom", dict(
            name="ground", type="plane", pos="0 0 0", size="2 2 0.02", rgba="0.24 0.28 0.33 1",
            friction="0.6 0.005 0.0001", contype="1", conaffinity="1", condim="3",
        ))
    source_contacts = _get(template, "contact")
    contacts = ET.SubElement(root, "contact")
    body_names = {node.get("name") for node in world.iter("body")}
    names = {f"{short}_wrist": f"{side}_wrist" for short, side in SIDES}
    for node in source_contacts:
        body_keys = ("body1", "body2")
        mapped = {key: names.get(node.get(key), node.get(key)) for key in body_keys}
        if all(mapped[key] in body_names for key in body_keys):
            entry = deepcopy(node)
            entry.attrib.update(mapped)
            contacts.append(entry)
    actuators = ET.SubElement(root, "actuator")
    for _, _, _, joint, actuator in ACTUATOR_BINDINGS:
        node = deepcopy(_get(template, f"actuator/*[@name='{actuator}']"))
        if node.get("joint") != joint:
            raise ValueError(f"Source actuator {actuator} does not target {joint}")
        actuators.append(node)
    if response_profile() != "legacy":
        apply_hand_response(root, compensate=True)
    ET.indent(root)
    return ET.tostring(root, encoding="unicode") + "\n", meshes


def load_model(*, ground=False, object_directory=None):
    """Compile the shared scene from an in-memory MuJoCo virtual filesystem.

    ``object_directory`` puts a registered object (asset.json, mesh, convex parts) in place of the cube and
    ``ground`` adds the table: a plane at world z = 0.
    """
    import mujoco

    xml, payloads = _assemble(ground=ground, object_directory=object_directory)
    model = mujoco.MjModel.from_xml_string(xml, dict(payloads))
    return with_movable_center(model, xml, dict(payloads)) if float(os.environ.get("DEXGYM_BLOCK_COM") or 0.) else model


def with_movable_center(model, xml, payloads, body="cube1"):
    """The same scene, compiled so that the object's center of mass may be moved afterwards (body_ipos per world, DEXGYM_BLOCK_COM).

    A free body whose center of mass is its origin compiles as "simple": its mass matrix keeps the diagonal only, and a center of mass moved later turns
    the body in free fall (2 mm: 22 deg in 0.2 s).  Compiled 1e-6 m off it gets the full 6 x 6 block; the values themselves are then put back.
    """
    import mujoco
    import numpy as np

    spec = mujoco.MjSpec.from_string(xml, assets=payloads)
    node, b = spec.body(body), model.body(body).id
    node.explicitinertial = True
    node.mass, node.inertia, node.iquat = float(model.body_mass[b]), model.body_inertia[b].copy(), model.body_iquat[b].copy()
    node.ipos = model.body_ipos[b] + (1e-6, 0., 0.)
    full = spec.compile()
    dofs = slice(full.body_dofadr[b], full.body_dofadr[b] + 6)
    if full.body_simple[b] or full.M_rownnz[dofs].tolist() != [1, 2, 3, 4, 5, 6]:
        raise ValueError("The object still compiles as a simple body")
    full.body_ipos[b] = model.body_ipos[b]
    for name in ("body_mass", "body_inertia", "body_ipos", "body_iquat", "body_pos", "geom_size", "geom_pos", "geom_quat", "geom_friction", "geom_solref", "geom_solimp", "geom_condim",
                 "geom_priority", "geom_margin", "jnt_range", "jnt_stiffness", "qpos_spring", "dof_damping", "dof_armature", "dof_frictionloss", "actuator_gainprm", "actuator_biasprm",
                 "actuator_forcerange", "actuator_ctrlrange", "mesh_vert", "qpos0"):
        if not np.allclose(getattr(full, name), getattr(model, name), rtol=1e-6, atol=1e-9):
            raise ValueError(f"Compiled again, the scene differs in {name}")
    if full.names != model.names:
        raise ValueError("Compiled again, the scene has other names")
    return full


def joint_manifest(model):
    """Bind the verified SDK order to this compiled model's actual IDs and units."""
    channels = []
    for short, side, sdk, joint, actuator in ACTUATOR_BINDINGS:
        j = model.joint(joint)
        a = model.actuator(actuator)
        if int(model.actuator_trnid[a.id, 0]) != j.id:
            raise ValueError(f"Compiled actuator {actuator} does not target {joint}")
        lower, upper = j.range.tolist()
        channels.append(dict(
            side=side, channel=len(channels), canonical_name=f"{short}_{sdk}", sdk_firmware_name=sdk,
            mjcf_joint_name=joint, joint_id=j.id, actuator_name=actuator, actuator_id=a.id,
            direction_in_link_frame=j.axis.tolist(), firmware_command_to_joint_sign=1, joint_range_rad=[lower, upper],
            ctrl_range_rad=model.actuator_ctrlrange[a.id].tolist(),
        ))
    return dict(
        schema_version=1, order="left then right; THJ, FFJ, MFJ, RFJ, LFJ, joint index 0 to 3",
        position_unit="m", angle_unit="rad", velocity_units=["m/s", "rad/s"],
        wrist_and_cube_pose="world position and body-to-world quaternion, MuJoCo WXYZ",
        channels=channels,
        wrist_bodies={side: dict(name=f"{side}_wrist", id=model.body(f"{side}_wrist").id,
                                 frame="Official Wuji Hand 2.2 palm/wrist body frame") for _, side in SIDES},
        fingertips={side: {finger: model.site(f"{short}_{finger}_tip").id for _, finger, _ in FINGERS}
                    for short, side in SIDES},
        cube1=dict(body_id=model.body("cube1").id, free_joint_id=model.joint("cube1_free").id,
                   collision_geom_id=model.geom("cube1_collision").id, visual_geom_id=model.geom("cube1_visual").id),
    )


def build_scene(output_dir, *, ground=False):
    """Write a portable canonical MJCF and joint map with only required mesh assets."""
    import mujoco

    xml, payloads = _assemble(ground=ground)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    meshes = output / "meshes"
    meshes.mkdir(exist_ok=True)
    for name, payload in payloads.items():
        (meshes / name).write_bytes(payload)
    path = output / "bimanual_hoi_s0.xml"
    path.write_bytes(xml.encode("utf-8"))
    saved_meshes = {name: (meshes / name).read_bytes() for name in payloads}
    model = mujoco.MjModel.from_xml_string(path.read_text(encoding="utf-8"), saved_meshes)
    manifest = joint_manifest(model)
    if response_profile() != "legacy":
        manifest["cube1_response"] = dict(profile=response_profile(), sha256=RESPONSE_SHA)
    manifest["xml_sha256"] = _sha256(xml.encode("utf-8"))
    manifest["mesh_sha256"] = {name: _sha256(payload) for name, payload in sorted(payloads.items())}
    (output / "joint_manifest.json").write_bytes((json.dumps(manifest, indent=2) + "\n").encode())
    return path


def validate_assets(model=None):
    """Read the compiled scene and its independently compiled source control."""
    from .asset_validation import validate_assets as validate

    return validate(model)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ground", action="store_true", help="Add a floor at world Z=0 for drop tests")
    args = parser.parse_args()
    print(build_scene(args.output, ground=args.ground))


if __name__ == "__main__":
    main()
