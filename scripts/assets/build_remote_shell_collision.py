"""Build the single hard-shell collision model of the BiHOI Remote Controller.

The visual mesh is a closed hollow shell (about 2 mm walls) with 14 raised buttons. The
collision model is one convex hull of its outer envelope with the buttons pressed flat to
a plane fitted to the top face, so the base plate, side walls and rounded corners collide
and the buttons are visual-only. Writes meshes/remote_shell.stl, the shell scene,
collision_model_shell.json and asset_manifest_shell.json next to the original asset.

Needs trimesh (for example the Isaac Sim python):
    python scripts/assets/build_remote_shell_collision.py
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parents[2] / "source/dexgym/tasks/direct/bimanual_hoi_s0/assets/remote_control"
LID_CLEARANCE_M = 1e-4
TOLERANCE_M = 3e-4


def top_heights(mesh, grid=(60, 140), inset=1e-3):
    v = mesh.vertices
    xs = np.linspace(v[:, 0].min() + inset, v[:, 0].max() - inset, grid[0])
    ys = np.linspace(v[:, 1].min() + inset, v[:, 1].max() - inset, grid[1])
    x, y = (a.ravel() for a in np.meshgrid(xs, ys))
    origins = np.c_[x, y, np.full(x.size, .05)]
    hits, rays, _ = mesh.ray.intersects_location(origins, np.tile([0., 0., -1.], (len(origins), 1)))
    top = np.full(len(origins), np.nan)
    np.fmax.at(top, rays, hits[:, 2])
    return x, y, top


def fit_lid(mesh):
    """Fit z = a + b x + c y to the flat top face, ignoring the raised buttons and rounded rim."""
    x, y, top = top_heights(mesh)
    flat = ~np.isnan(top) & (top > .0053) & (top < .00625)
    a = np.c_[np.ones(flat.sum()), x[flat], y[flat]]
    z = top[flat]
    keep = np.ones(len(z), bool)
    for _ in range(4):
        coef = np.linalg.lstsq(a[keep], z[keep], rcond=None)[0]
        residual = z - a @ coef
        keep = np.abs(residual) < 2.5 * residual[keep].std()
    return coef, float(residual[keep].std())


def greedy_hull(points, tolerance):
    """Fewest hull vertices (greedy) whose hull is within tolerance of the full hull."""
    chosen = list(np.unique(np.r_[points.argmin(0), points.argmax(0)]))
    chosen += list(np.random.default_rng(0).choice(len(points), 12, replace=False))
    while True:
        hull = trimesh.convex.convex_hull(points[chosen])
        outside = ((points[:, None] - hull.triangles[None, :, 0]) * hull.face_normals[None]).sum(-1).max(1)
        worst = int(outside.argmax())
        if outside[worst] <= tolerance:
            return hull, float(outside.max())
        chosen.append(worst)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tolerance-m", type=float, default=TOLERANCE_M)
    args = parser.parse_args()
    visual = trimesh.load(ROOT / "meshes/bihoi_mesh.stl")
    coef, residual = fit_lid(visual)
    points = visual.vertices.copy()
    lid = coef[0] + coef[1] * points[:, 0] + coef[2] * points[:, 1] + LID_CLEARANCE_M
    pressed = points[:, 2] > lid
    points[pressed, 2] = lid[pressed]
    full = trimesh.convex.convex_hull(points)
    shell, deviation = greedy_hull(full.vertices, args.tolerance_m)
    shell.export(ROOT / "meshes/remote_shell.stl")

    samples, _ = trimesh.sample.sample_surface(visual, 40000, seed=1)
    outside = -trimesh.proximity.signed_distance(shell, samples)
    button = samples[:, 2] > coef[0] + coef[1] * samples[:, 0] + coef[2] * samples[:, 1] + 3e-4

    scene = (ROOT / "bimanual_remote_control.xml").read_text(encoding="utf-8")
    lines, mesh_kept, geom_kept = [], False, False
    for line in scene.splitlines(keepends=True):
        if "remote_convex_" in line:
            if '<mesh name="remote_convex_000"' in line and not mesh_kept:
                lines.append(line.replace("remote_convex_000", "remote_shell"))
                mesh_kept = True
            elif 'name="cube1_collision"' in line and not geom_kept:
                lines.append(line.replace("remote_convex_000", "remote_shell"))
                geom_kept = True
            continue
        lines.append(line)
    if not (mesh_kept and geom_kept):
        raise ValueError("The source scene no longer has the expected first collider")
    scene_path = ROOT / "bimanual_remote_control_shell.xml"
    scene_path.write_text("".join(lines), encoding="utf-8")

    report = dict(
        version="shell-1",
        design="One convex hard shell of the outer envelope; 14 buttons pressed to the fitted top plane and "
               "kept visual-only. Penetration and contact are measured against this shell only.",
        source_mesh_sha256=sha(ROOT / "meshes/bihoi_mesh.stl"),
        replaces=dict(collision_model="collision_model.json", mesh_parts=165),
        top_plane_m=dict(a=float(coef[0]), b_x=float(coef[1]), c_y=float(coef[2]), fit_residual_std_m=residual),
        lid_clearance_m=LID_CLEARANCE_M, pressed_vertices=int(pressed.sum()),
        full_hull_vertices=int(len(full.vertices)), shell_vertices=int(len(shell.vertices)),
        shell_faces=int(len(shell.faces)), max_deviation_from_full_hull_m=deviation,
        shell_volume_cm3=float(shell.volume * 1e6), shell_extents_m=shell.extents.tolist(),
        visual_surface_outside_shell_m=dict(
            non_button_p99=float(np.percentile(outside[~button], 99)), non_button_max=float(outside[~button].max()),
            button_max=float(outside[button].max()), button_surface_fraction=float(button.mean())),
        mass_and_inertia="unchanged: explicit <inertial> of body cube1",
        scene_sha256=sha(scene_path),
    )
    (ROOT / "collision_model_shell.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")

    original = json.loads((ROOT / "asset_manifest.json").read_text(encoding="utf-8"))
    files = {name: digest for name, digest in original["files_sha256"].items()
             if "remote_convex_" not in name and name not in ("bimanual_remote_control.xml", "collision_model.json")}
    for name in ("bimanual_remote_control_shell.xml", "collision_model_shell.json", "meshes/remote_shell.stl"):
        files[name] = sha(ROOT / name)
    manifest = {key: value for key, value in original.items() if key not in ("files_sha256", "collision_geoms")}
    manifest.update(
        asset_id="remote_control_shell-" + report["scene_sha256"][:12], reference_asset_id=original["asset_id"],
        scene_sha256=report["scene_sha256"], collision_provenance_file="collision_model_shell.json",
        collision_geom_count=1, collision_geoms=["cube1_collision"],
        geometry_source="Hard-shell collision variant of " + original["asset_id"] + " (same frame, inertia and visual mesh)",
        files_sha256=dict(sorted(files.items())),
    )
    (ROOT / "asset_manifest_shell.json").write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=1))
    print("asset_id", manifest["asset_id"])


if __name__ == "__main__":
    main()
