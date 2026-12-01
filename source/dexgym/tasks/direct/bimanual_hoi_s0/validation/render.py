"""Render same-step native MuJoCo frames from the physical acceptance fixtures."""

from collections import Counter
from hashlib import sha256
from pathlib import Path
import struct
import zlib

import mujoco
import numpy as np


def _chunk(kind, payload):
    return struct.pack("!I", len(payload)) + kind + payload + struct.pack("!I", zlib.crc32(kind + payload))


def _png(rgb):
    height, width, channels = rgb.shape
    if channels != 3:
        raise ValueError("Expected a three-channel native render")
    header = struct.pack("!IIBBBBB", width, height, 8, 2, 0, 0, 0)
    data = b"".join(b"\x00" + row.tobytes() for row in rgb)
    return b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", header) + _chunk(b"IDAT", zlib.compress(data)) + _chunk(b"IEND", b"")


class PhysicalRenderer:
    def __init__(self, model, output):
        self.renderer = mujoco.Renderer(model, height=480, width=640)
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=True)
        self.counts = Counter()
        self.manifest = []

    def __call__(self, physics, name):
        # The test callback is supplied only to the CPU backend. Read the real MjData without
        # running a separate FK animation or changing any of the scene's dynamic state.
        data = physics.data[0]
        camera = mujoco.MjvCamera()
        camera.type = mujoco.mjtCamera.mjCAMERA_FREE
        if name.startswith("wrist_"):
            camera.lookat[:] = [0., 0., .91]
            camera.distance = 1.0
        else:
            camera.lookat[:] = [0., 0., .24]
            camera.distance = .75 if name in {"left_palm", "right_palm", "bilateral_release"} else 1.06
        camera.azimuth = 132.
        camera.elevation = -18.
        self.renderer.update_scene(data, camera=camera)
        for entry in physics.read_contacts().end[0]:
            if entry.distance > 0 or self.renderer.scene.ngeom >= self.renderer.scene.maxgeom:
                continue
            geom = self.renderer.scene.geoms[self.renderer.scene.ngeom]
            mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_SPHERE, np.full(3, 0.003),
                                np.asarray(entry.position), np.eye(3).ravel(), np.array([1., .16, .03, 1.], np.float32))
            self.renderer.scene.ngeom += 1
        image = self.renderer.render()
        count = self.counts[name]
        self.counts[name] += 1
        path = self.output / f"{name}_{count:03d}.png"
        raw = _png(image)
        path.write_bytes(raw)
        self.manifest.append(dict(path=path.name, sha256=sha256(raw).hexdigest(),
                                  physics_time_s=float(data.time), scenario=name))

    def close(self):
        self.renderer.close()
