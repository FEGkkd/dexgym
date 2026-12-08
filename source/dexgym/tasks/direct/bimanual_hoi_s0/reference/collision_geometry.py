"""Per-frame reference penetration on a collision-only variant of the reference object.

A solver-compatible reference archives ``native_geometry_peak_depth_m`` measured on the collision
model it was optimized against. A collision-only variant (for example the Remote Controller hard
shell) keeps the object's frame, inertia and visual mesh, so its kinematics are reused unchanged,
but RSI geometry screening must use depths measured on the variant's own colliders. Those depths
live next to the variant asset, keyed by the reference digest, so the reference file and every
digest guard on it stay unchanged.
"""

from dataclasses import replace
from pathlib import Path

import numpy as np

from .rsi import contact_depths


def geometry_path(asset, reference_sha256):
    return Path(asset.scene_path).parent / f"reference_geometry_{asset.asset_id}_{reference_sha256[:12]}.npz"


def measure(reference, physics):
    """Reset one world to every reference state and record object, self and two-hand depths."""
    depths = np.zeros((reference.num_states, 3))
    for frame in range(reference.num_states):
        physics.reset(initial_state=reference.initial_state(frame))
        depths[frame] = contact_depths(physics.read_contacts().end[0])
    return depths


def save(asset, reference, depths):
    path = geometry_path(asset, reference.sha256)
    np.savez_compressed(path, native_geometry_peak_depth_m=depths, reference_sha256=np.asarray(reference.sha256),
                        asset_id=np.asarray(asset.asset_id))
    return path


def apply(reference, asset):
    """Return the reference with geometry depths for the selected collision variant."""
    if asset.reference_asset_id is None:
        return reference
    path = geometry_path(asset, reference.sha256)
    if not path.is_file():
        raise FileNotFoundError(f"No {asset.asset_id} geometry for reference {reference.sha256}: build {path.name}")
    with np.load(path, allow_pickle=False) as archive:
        if str(archive["reference_sha256"]) != reference.sha256 or str(archive["asset_id"]) != asset.asset_id:
            raise ValueError("Collision-variant geometry belongs to another reference or asset")
        depths = archive["native_geometry_peak_depth_m"]
    if depths.shape != reference.native_geometry_peak_depth_m.shape:
        raise ValueError("Collision-variant geometry does not cover every reference state")
    depths.setflags(write=False)
    return replace(reference, native_geometry_peak_depth_m=depths)


def main():
    """Measure the selected Remote Controller variant's reference geometry and requalify RSI starts."""
    import argparse
    import json

    from ..assets import load_remote_control_asset
    from ..physics.contract import Layout
    from ..physics.native import NativePhysics
    from .loader import Reference
    from .rsi import layout_joint_names, qualify_rsi

    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--qualification-output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    asset = load_remote_control_asset()
    model = asset.load_model()
    reference = Reference.load(args.reference, model_joint_names=layout_joint_names(Layout(model, asset)))
    archived = reference.native_geometry_peak_depth_m
    native = NativePhysics(model, object_asset=asset)
    depths = measure(reference, native)
    summary = dict(asset_id=asset.asset_id, reference_sha256=reference.sha256,
                   archived_max_mm=(archived.max(0) * 1000).round(3).tolist(),
                   measured_max_mm=(depths.max(0) * 1000).round(3).tolist(),
                   measured_frames_over_2mm=int((depths > .002).any(-1).sum()),
                   max_abs_difference_mm=(np.abs(depths - archived).max(0) * 1000).round(3).tolist())
    print(json.dumps(summary), flush=True)
    if asset.reference_asset_id is not None:
        print("saved", save(asset, reference, depths), flush=True)
        reference = apply(reference, asset)
    from ..physics.warp import WarpPhysics

    report = {}
    for name, physics in (("native", NativePhysics(asset.load_model(), object_asset=asset)),
                          ("warp", WarpPhysics(asset.load_model(), device=args.device, object_asset=asset))):
        report[name] = qualify_rsi(reference, physics).report(reference)
        print(name, report[name]["status"], report[name]["physically_qualified_starts"], flush=True)
    report["collision_geometry"] = summary
    args.qualification_output.parent.mkdir(parents=True, exist_ok=True)
    args.qualification_output.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
