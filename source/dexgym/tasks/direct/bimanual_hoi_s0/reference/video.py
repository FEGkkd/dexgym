"""Render distinct kinematic and actual solved-state replay videos."""

import shutil
import subprocess
from pathlib import Path

import mujoco
import numpy as np

from ..physics.wrist_control import xyzw_to_wxyz


class ReplayVideo:
    """Stream one real frame per reference tick to a 50 Hz MP4."""

    def __init__(self, model, reference, output, title):
        self.model = model
        self.reference = reference
        self.output = Path(output)
        self.title = title
        self.frame_count = 0
        self.readback = mujoco.MjData(model)
        self.camera = mujoco.MjvCamera()
        self.camera.type = mujoco.mjtCamera.mjCAMERA_FREE
        self.camera.lookat[:] = np.median(reference.object_pose_ref[:, :3], axis=0)
        self.camera.distance = .57
        self.camera.azimuth = 132.
        self.camera.elevation = -15.
        self.renderer = mujoco.Renderer(model, height=480, width=640)
        self.process = None

    def __enter__(self):
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg is None:
            from imageio_ffmpeg import get_ffmpeg_exe

            ffmpeg = get_ffmpeg_exe()
        self.output.parent.mkdir(parents=True, exist_ok=True)
        self.process = subprocess.Popen(
            [ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pixel_format", "rgb24",
             "-video_size", "640x480", "-framerate", str(int(self.reference.fps)), "-i", "-", "-an",
             "-vcodec", "libx264", "-threads", "2", "-pix_fmt", "yuv420p", str(self.output)],
            stdin=subprocess.PIPE,
        )
        return self

    def frame(self, data, index, actual_time_s):
        from PIL import Image, ImageDraw

        self.renderer.update_scene(data, camera=self.camera)
        image = Image.fromarray(self.renderer.render())
        draw = ImageDraw.Draw(image)
        draw.rectangle((0, 0, 640, 41), fill="black")
        draw.text((12, 6), self.title, fill="white")
        draw.text((12, 23), f"reference {index:04d} | replay {actual_time_s:.3f} s", fill="white")
        self.process.stdin.write(np.asarray(image).tobytes())
        self.frame_count += 1

    def physical_frame(self, physics, row):
        if isinstance(physics.data, tuple):
            data = physics.data[0]
        else:
            # Rendering receives a copy of the solved state and never steps either solver.
            data = self.readback
            data.qpos[:] = physics.data.qpos.numpy()[0]
            data.qvel[:] = physics.data.qvel.numpy()[0]
            mujoco.mj_forward(self.model, data)
        self.frame(data, row["frame_index"], row["time_s"])

    def kinematic(self, layout):
        data = self.readback
        reference = self.reference
        for frame in range(reference.num_states):
            data.qpos[layout.finger_qpos] = reference.q_ref[frame]
            data.qpos[layout.wrist_qpos] = xyzw_to_wxyz(reference.wrist_pose_ref[frame])
            data.qpos[layout.object_qpos] = xyzw_to_wxyz(reference.object_pose_ref[frame])
            mujoco.mj_forward(self.model, data)
            self.frame(data, frame, reference.timestamps[frame])

    def __exit__(self, exc_type, exc, traceback):
        try:
            if self.process is not None:
                self.process.stdin.close()
                result = self.process.wait()
                if result and exc_type is None:
                    raise RuntimeError(f"FFmpeg exited with status {result}")
        finally:
            self.renderer.close()
