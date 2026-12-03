"""Render the D1 collision geometry and actual short Native or Warp solves."""

import argparse
import colorsys
import json
from pathlib import Path
import shutil
import subprocess

import mujoco
import numpy as np

from ..assets import REMOTE_CONTROL_ASSET_ID, load_object_asset
from ..physics import CONTROL_DT, InitialState, Layout, NativePhysics
from .remote_control import REFERENCE, REFERENCE_SHA256, _sha256
from .render import _png


def _camera(target):
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.lookat[:] = target
    camera.distance = .38
    camera.azimuth = 128.
    camera.elevation = -31.
    return camera


def _collision_view(asset, output):
    model = asset.load_model()
    layout = Layout(model, asset)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    model.geom_rgba[:, 3] = 0.
    colliders = sorted(layout.object_geom_ids)
    for rank, geom in enumerate(colliders):
        model.geom_rgba[geom] = (*colorsys.hsv_to_rgb((rank * .618034) % 1, .55, .95), .94)
    option = mujoco.MjvOption()
    option.geomgroup[:] = 0
    option.geomgroup[model.geom_group[colliders]] = 1
    with mujoco.Renderer(model, height=480, width=640) as renderer:
        renderer.update_scene(data, camera=_camera(data.xpos[layout.object_body_id]), scene_option=option)
        output.write_bytes(_png(renderer.render()))


def _frames(physics, reference, count, output):
    frame = 25
    physics.reset(initial_state=InitialState(
        finger_q=reference["q_ref"][frame], finger_qd=reference["qd_ref"][frame],
        wrist_pose=reference["wrist_pose_ref"][frame], wrist_twist=reference["wrist_twist_ref"][frame],
        object_pose=reference["object_pose_ref"][frame], object_twist=reference["object_twist_ref"][frame],
    ))
    camera = _camera(reference["object_pose_ref"][frame, :3])
    model = physics.model
    display = mujoco.MjData(model)
    output.mkdir(parents=True, exist_ok=True)
    with mujoco.Renderer(model, height=480, width=640) as renderer:
        for i in range(count):
            next_frame = frame + i + 1
            physics.set_finger_targets(reference["q_ref"][next_frame])
            physics.set_wrist_targets(reference["wrist_pose_ref"][next_frame])
            state = physics.step_control()
            if isinstance(physics, NativePhysics):
                render_state = physics.data[0]
            else:
                # Copy the integrated Warp state into a visualization-only MjData.
                qpos, qvel, _, _, _ = physics._state_backend()
                display.qpos[:] = qpos[0]
                display.qvel[:] = qvel[0]
                display.time = state.time[0]
                mujoco.mj_forward(model, display)
                render_state = display
            renderer.update_scene(render_state, camera=camera)
            for hit in physics.read_contacts().end[0]:
                if hit.hand_side is None or hit.distance > 0 or renderer.scene.ngeom >= renderer.scene.maxgeom:
                    continue
                point = renderer.scene.geoms[renderer.scene.ngeom]
                tint = (1., .25, .2, 1.) if hit.hand_side == 0 else (.2, .65, 1., 1.)
                mujoco.mjv_initGeom(point, mujoco.mjtGeom.mjGEOM_SPHERE, np.full(3, .0015), np.asarray(hit.position),
                                    np.eye(3).ravel(), np.array(tint, dtype=np.float32))
                renderer.scene.ngeom += 1
            (output / f"frame_{i:04d}.png").write_bytes(_png(renderer.render()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=REFERENCE)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--backend", choices=("native", "warp", "both"), default="both")
    parser.add_argument("--cycles", type=int, default=25)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--ffmpeg", default=shutil.which("ffmpeg"))
    args = parser.parse_args()
    if _sha256(args.reference) != REFERENCE_SHA256:
        raise ValueError("D1 renders use the frozen reference")
    if not 1 <= args.cycles <= 1232 - 25:
        raise ValueError("D1 render length must fit the trajectory from frame 25")
    ffmpeg = args.ffmpeg
    if ffmpeg is None:
        from imageio_ffmpeg import get_ffmpeg_exe

        ffmpeg = get_ffmpeg_exe()
    asset = load_object_asset(REMOTE_CONTROL_ASSET_ID)
    args.output.mkdir(parents=True, exist_ok=True)
    videos = {}
    with np.load(args.reference, allow_pickle=False) as reference:
        collision_view = args.output / "compound_collision_geometry.png"
        _collision_view(asset, collision_view)
        for backend in ("native", "warp") if args.backend == "both" else (args.backend,):
            if backend == "native":
                physics = NativePhysics(object_asset=asset)
            else:
                from ..physics import WarpPhysics

                physics = WarpPhysics(object_asset=asset, device=args.device)
            frame_dir = args.output / f"{backend}_frames"
            _frames(physics, reference, args.cycles, frame_dir)
            path = args.output / f"{backend}_physical_probe.mp4"
            subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-framerate", str(round(1 / CONTROL_DT)),
                            "-i", str(frame_dir / "frame_%04d.png"), "-frames:v", str(args.cycles),
                            "-c:v", "libx264", "-pix_fmt", "yuv420p", str(path)], check=True)
            videos[backend] = {"filename": path.name, "sha256": _sha256(path), "bytes": path.stat().st_size,
                               "frames": args.cycles, "duration_s": args.cycles * CONTROL_DT,
                               "fixture_start_frame": 25}
    result = {"reference_sha256": REFERENCE_SHA256, "collision_view": {"filename": collision_view.name,
              "sha256": _sha256(collision_view), "bytes": collision_view.stat().st_size}, "videos": videos}
    (args.output / "visual_manifest.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
