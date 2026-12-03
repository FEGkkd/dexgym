"""Render saved trajectories without advancing the solver or changing the source data."""

import argparse
from contextlib import contextmanager
from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

import mujoco
import numpy as np

from .assets import load_object_asset
from .env import ASSET_ID
from .physics.contract import Layout
from .physics.wrist_control import xyzw_to_wxyz


FPS = 50
WIDTH, HEIGHT = 640, 480
COLORS = (np.array([0.25, 0.9, 1.0, .72]), np.array([1.0, .6, 0.2, .72]))


def ffmpeg_path():
    path = shutil.which("ffmpeg")
    if path is None:
        from imageio_ffmpeg import get_ffmpeg_exe
        path = get_ffmpeg_exe()
    return path


@contextmanager
def encoder(path, title):
    args = [ffmpeg_path(), "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pixel_format", "rgb24",
            "-video_size", f"{WIDTH}x{HEIGHT}", "-framerate", str(FPS), "-i", "-", "-an", "-vcodec", "libx264",
            "-threads", "2", "-pix_fmt", "yuv420p", "-metadata", f"title={title}", str(path)]
    with subprocess.Popen(args, stdin=subprocess.PIPE) as process:
        try:
            yield process.stdin
        finally:
            process.stdin.close()
        if process.wait() != 0:
            raise RuntimeError(f"FFmpeg encoding failed for {path.name}")


def annotate(rgb, title, details, stopped):
    try:
        from PIL import Image, ImageDraw
    except ImportError:
        return rgb
    image = Image.fromarray(rgb)
    draw = ImageDraw.Draw(image)
    color = "orange" if stopped else "white"
    draw.rectangle((0, 0, WIDTH, 19 * (len(details) + 1) + 4), fill="black")
    draw.text((12, 5), title, fill=color)
    for i, line in enumerate(details, 1):
        draw.text((12, 5 + 19 * i), line, fill=color)
    return np.asarray(image)


def human_hands(scene, points):
    for side, color in zip(points, COLORS, strict=True):
        if not (side.shape == (21, 3) and np.isfinite(side).all()):
            continue
        bones = [(0, 1 + digit * 4) for digit in range(5)]
        bones.extend((1 + digit * 4 + node, 2 + digit * 4 + node) for digit in range(5) for node in range(3))
        for a, b in bones:
            if scene.ngeom >= scene.maxgeom or np.linalg.norm(side[a] - side[b]) < 1e-6:
                continue
            geom = scene.geoms[scene.ngeom]
            mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), np.eye(3).reshape(-1), color)
            mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_CAPSULE, .0012, side[a], side[b])
            scene.ngeom += 1


class MovieRenderer:
    def __init__(self, model, camera_center):
        self.model = model
        self.layout = Layout(model)
        self.data = mujoco.MjData(model)
        self.camera = mujoco.MjvCamera()
        self.camera.type = mujoco.mjtCamera.mjCAMERA_FREE
        self.camera.lookat[:] = camera_center
        self.camera.distance = .57
        self.camera.azimuth = 132.
        self.camera.elevation = -15.
        self.renderer = mujoco.Renderer(model, height=HEIGHT, width=WIDTH)

    def draw(self, trace, row):
        self.data.qpos[self.layout.finger_qpos] = trace["actual_finger_q"][row]
        self.data.qpos[self.layout.wrist_qpos] = xyzw_to_wxyz(trace["actual_wrist_pose"][row])
        self.data.qpos[self.layout.object_qpos] = xyzw_to_wxyz(trace["actual_object_pose"][row])
        mujoco.mj_kinematics(self.model, self.data)
        self.renderer.update_scene(self.data, camera=self.camera)
        if "actual_hand_points" in trace:
            human_hands(self.renderer.scene, trace["actual_hand_points"][row])
        return self.renderer.render().copy()

    def render(self, trace, path, title, begin=1, end=None):
        intervals = len(trace["trace_reference_indices"]) - 1
        end = intervals if end is None else end
        if not 1 <= begin <= end <= intervals:
            raise ValueError("Video range must select scheduled control intervals")
        valid = np.isfinite(trace["actual_object_pose"]).all(-1) & np.isfinite(trace["actual_finger_q"]).all(-1)
        valid &= np.isfinite(trace["actual_wrist_pose"]).all(axis=(1, 2))
        valid &= (np.linalg.norm(trace["actual_wrist_pose"][..., 3:], axis=-1) > 0).all(-1)
        valid &= np.linalg.norm(trace["actual_object_pose"][..., 3:], axis=-1) > 0
        observed = np.flatnonzero(valid)
        if not len(observed):
            raise ValueError("Trace has no drawable poses")
        previous = -1
        with encoder(path, title) as write:
            for index in range(begin, end + 1):
                candidate = observed[observed <= index]
                row = int(candidate[-1]) if len(candidate) else int(observed[0])
                if row != previous:
                    rgb = self.draw(trace, row)
                    previous = row
                stopped = index != row
                tick = int(trace["trace_reference_indices"][index])
                details = [f"Reference {tick:04d}   {tick / FPS:06.2f} s"]
                if stopped:
                    details.append(f"Unobserved interval | last physical state at frame {trace['frame_index'][row]:04d}")
                elif "position_mm" in trace:
                    details[0] += f"   Gravity {float(trace['gravity_g']):.2f} g"
                    details.append(f"Object {trace['position_mm'][row]:.1f} mm / {trace['rotation_deg'][row]:.1f} deg")
                    if row and "contact_fraction" in trace:
                        left, right = (trace["contact_fraction"][row - 1] > 0).sum(-1)
                        wrist = trace["wrist_command_residual_mm"][row]
                        details.append(f"Active regions L {left}/6 R {right}/6   Wrist residual L {wrist[0]:.1f} R {wrist[1]:.1f} mm")
                write.write(annotate(rgb, title, details, stopped).tobytes())
        return dict(frame_count=end - begin + 1, fps=FPS, video_duration_s=(end - begin + 1) / FPS,
                    first_reference_frame=int(trace["trace_reference_indices"][begin]),
                    last_reference_frame=int(trace["trace_reference_indices"][end]),
                    observed_intervals=len(trace["frame_index"]) - 1, scheduled_intervals=intervals)

    def close(self):
        self.renderer.close()


def stack(paths, output, title):
    args = [ffmpeg_path(), "-hide_banner", "-loglevel", "error", "-y"]
    for path in paths:
        args += ["-i", str(path)]
    args += ["-filter_complex", f"hstack=inputs={len(paths)}:shortest=1", "-an", "-vcodec", "libx264", "-threads", "2",
             "-pix_fmt", "yuv420p", "-metadata", f"title={title}", str(output)]
    subprocess.run(args, check=True)


def render(evaluation, output):
    evaluation, output = Path(evaluation), Path(output)
    report = json.loads((evaluation / "policy_evaluation.json").read_text(encoding="utf-8"))
    output.mkdir(parents=True, exist_ok=False)
    clips = []

    def record(path, metadata):
        clips.append(dict(file=path.name, size_bytes=path.stat().st_size, sha256=sha256(path.read_bytes()).hexdigest(), **metadata))

    def read(name):
        with np.load(evaluation / (name + ".npz"), allow_pickle=False) as trace:
            return dict(trace)

    target = read("e0_kinematic")
    render = MovieRenderer(load_object_asset(ASSET_ID).load_model(), np.median(target["actual_object_pose"][:, :3], axis=0))
    outputs = {}
    trace_metadata = {}
    try:
        roles = (("e0_kinematic", "E0 Kinematic reference + human landmarks"),
                 ("e1_zero", "E1 Zero-residual physical replay"), ("e2_policy", "E2 Deterministic PPO physical replay"))
        for name, title in roles:
            if name != "e0_kinematic" and name not in report["cases"]:
                continue
            path = output / (name + ".mp4")
            timings = render.render(read(name), path, title)
            trace_metadata[name] = timings
            record(path, dict(mode=name, **timings))
            outputs[name] = path
        if "e2_policy" in outputs:
            path = output / "reference_zero_ppo_sync.mp4"
            stack(list(outputs.values()), path, "Synchronized kinematic reference, zero residual, PPO")
            record(path, dict(mode="synchronized_main_comparison", fps=FPS,
                              frame_count=trace_metadata["e0_kinematic"]["frame_count"],
                              video_duration_s=trace_metadata["e0_kinematic"]["video_duration_s"]))
        with TemporaryDirectory() as directory:
            for kind in ("translation", "rotation"):
                pair = []
                timings = None
                for actor in ("zero", "policy"):
                    name = f"e3_{kind}_{actor}"
                    if name not in report["cases"]:
                        continue
                    path = Path(directory) / (name + ".mp4")
                    timings = render.render(read(name), path, f"E3 {kind} perturbation | {actor} physical replay")
                    pair.append(path)
                if len(pair) == 2:
                    path = output / f"e3_{kind}_recovery.mp4"
                    stack(pair, path, f"Matched {kind} perturbation, zero residual and PPO")
                    record(path, dict(mode="paired_perturbation", perturbation=kind, fps=FPS,
                                      frame_count=timings["frame_count"], video_duration_s=timings["video_duration_s"]))
        failed = next((name for name in ("e2_policy", "e1_zero") if report["cases"].get(name, {}).get("failure")), None)
        if failed is not None:
            bad = read(failed)
            arrived = len(bad["frame_index"]) - 1
            begin, end = max(1, arrived - FPS), min(len(bad["trace_reference_indices"]) - 1, arrived + FPS)
            diagnostic = output / "failure_diagnostic.mp4"
            record(diagnostic, dict(mode="failure_diagnostic", **render.render(
                bad, diagnostic, f"Failure timeline | {failed}", begin=begin, end=end)))
    finally:
        render.close()
    (output / "video_manifest.json").write_text(json.dumps(dict(modes=clips), indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    render(args.evaluation, args.output)


if __name__ == "__main__":
    main()
