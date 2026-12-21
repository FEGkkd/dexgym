"""Read-only D435 callbacks. Caller owns the node and spins it on one thread."""
from collections import deque
from functools import partial
import time

import numpy as np


_TOPICS = {
    "rgb": "/camera/camera/color/image_raw",
    "depth": "/camera/camera/depth/image_rect_raw",
    "rgb_info": "/camera/camera/color/camera_info",
    "depth_info": "/camera/camera/depth/camera_info",
    "ext": "/camera/camera/extrinsics/depth_to_color",
}


def _ros():
    from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
    from realsense2_camera_msgs.msg import Extrinsics
    from sensor_msgs.msg import CameraInfo, Image

    static = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                        durability=DurabilityPolicy.TRANSIENT_LOCAL)
    return Image, CameraInfo, Extrinsics, qos_profile_sensor_data, static


def _image(msg, depth):
    encoding, size = ("16UC1", 2) if depth else ("rgb8", 3)
    if msg.encoding != encoding or msg.is_bigendian not in (0, 1):
        raise ValueError("图像编码或字节序异常")
    if msg.step < msg.width * size or memoryview(msg.data).nbytes != msg.step * msg.height:
        raise ValueError("图像步长或长度异常")
    shape = (msg.height, msg.width)
    # The view retains the incoming buffer, including any per-row padding.
    if depth:
        dtype = ">u2" if msg.is_bigendian else "<u2"
        return np.ndarray(shape, dtype, msg.data, strides=(msg.step, 2)).astype(np.uint16, copy=False)
    return np.ndarray(shape + (3,), np.uint8, msg.data, strides=(msg.step, 3, 1))


class Camera:
    """Pair the latest already received RGB at depth arrival. Never backfill.

    snapshot(time.time_ns()) returns cloud or None, JSON metrics and blockers.
    hz measures paired depth stamps over at most 32 frames. dropped counts
    rejected inputs and discarded pairs, not DDS transport losses.
    """

    def __init__(self, node, adapter, cfg):
        self.node, self.adapter, self.cfg = node, adapter, cfg
        self._errors, self._stamps, self._k = {}, {}, {}
        self._rgb = self._pair = self._cached = None
        self._ext_ok = False
        self._times = deque(maxlen=32)
        self._dropped = 0
        self._invalid = None
        image, info, ext, sensor_qos, static_qos = _ros()
        self._subscriptions = []
        for key, topic in _TOPICS.items():
            msg = ext if key == "ext" else info if key.endswith("_info") else image
            qos = static_qos if key == "ext" else sensor_qos
            if key in ("depth","rgb") and hasattr(sensor_qos,"reliability"):
                from rclpy.qos import ReliabilityPolicy, QoSProfile
                qos=QoSProfile(depth=2,reliability=ReliabilityPolicy.RELIABLE)
            self._subscriptions.append(node.create_subscription(msg, topic, partial(self._receive, key), qos))

    def _receive(self, key, msg):
        try:
            if key == "ext":
                # The RealSense message uses column-major rotation, unlike cfg.
                r = np.asarray(msg.rotation, float).reshape(3, 3).T
                t = np.asarray(msg.translation, float)
                if (t.shape != (3,) or not np.allclose(r, self.cfg["ext"]["R"], rtol=0, atol=1e-5)
                        or not np.allclose(t, self.cfg["ext"]["t"], rtol=0, atol=1e-5)):
                    raise ValueError("深度到彩色外参与配置不符")
                self._ext_ok = True
            else:
                self._frame(key, msg)
            self._errors.pop(key, None)
        except (ValueError, TypeError, OverflowError, BufferError, AttributeError) as exc:
            self._errors[key] = f"相机 {key} 数据异常（{exc}）"
            self._dropped += 1
            self._pair = self._cached = None
            if key == "ext":
                self._ext_ok = False
            elif key.endswith("_info"):
                self._k.pop(key, None)
            elif key == "rgb":
                self._rgb = None

    def _frame(self, key, msg):
        depth = key.startswith("depth")
        spec = self.cfg["depth" if depth else "color"]
        if msg.header.frame_id != spec["frame"]:
            raise ValueError("光学坐标系不符")
        if (msg.height, msg.width) != (spec["height"], spec["width"]):
            raise ValueError("分辨率不符")
        if key.endswith("_info"):
            if msg.distortion_model != spec["model"] or np.any(msg.d):
                raise ValueError("畸变模型或系数不符")
            k = np.asarray(msg.k, float).reshape(3, 3)
            self.adapter.check_intrinsics(k if depth else self.adapter.kd,
                                          self.adapter.kc if depth else k)
            self._k[key] = k
            return

        ts = msg.header.stamp
        stamp = int(ts.sec) * 1_000_000_000 + int(ts.nanosec)
        if not 0 <= ts.nanosec < 1_000_000_000 or not 0 < stamp <= time.time_ns():
            raise ValueError("时间戳无效或超前")
        if stamp <= self._stamps.get(key, 0):
            raise ValueError("时间戳重复或乱序")
        data = _image(msg, depth)
        self._stamps[key] = stamp
        if not depth:
            self._rgb = stamp, data
            return
        self._cached = None
        if self._rgb is None:
            raise ValueError("深度到达前未收到彩色图像")
        rgb_stamp, rgb = self._rgb
        self._invalid = None
        self._pair = stamp, rgb_stamp, data, rgb
        if abs(stamp - rgb_stamp) > 100_000_000:
            raise ValueError("深度与彩色帧相差超过 100 ms")
        self._times.append(stamp)

    def snapshot(self, now_ns: int):
        blockers = list(self._errors.values())
        for key, topic in _TOPICS.items():
            count = self.node.count_publishers(topic)
            if key == "ext" and count == 0:
                self._ext_ok = False
            elif count != 1:
                blockers.append(f"相机 {key} 发布者数量为 {count}，要求唯一")
                if key == "ext":
                    self._ext_ok = False
                elif key.endswith("_info"):
                    self._k.pop(key, None)
                elif key == "rgb":
                    self._rgb = None
        for key in ("depth_info", "rgb_info"):
            if key not in self._k:
                blockers.append(f"缺少有效相机内参 {key}")
        if self._pair is None:
            blockers.append("等待新的深度和彩色配对帧")
            d, r = self._stamps.get("depth"), self._stamps.get("rgb")
        else:
            d, r, depth, rgb = self._pair
        depth_age = (now_ns - d) / 1e6 if d else None
        rgb_age = (now_ns - r) / 1e6 if r else None
        if d and not 0 <= depth_age <= 200:
            blockers.append("深度帧过期或时间超前")
        if r and not 0 <= rgb_age <= 250:
            blockers.append("彩色帧过期或时间超前")
        times = self._times
        hz = (len(times)-1) * 1e9 / (times[-1]-times[0]) if len(times) >= 2 else 0.
        metrics = dict(points=0, hz=hz if d and 0 <= depth_age <= 200 else 0.,
                       depth_stamp_ns=d, rgb_stamp_ns=r, depth_age_ms=depth_age,
                       rgb_age_ms=rgb_age, brightness=None, extrinsics_verified=self._ext_ok)
        if self._pair is not None:
            metrics['frame_luma']=float(np.median(rgb[::12,::12] @ [0.299,0.587,0.114]))
        if not blockers and self._cached is None and self._invalid is None:
            try:
                self._cached = self.adapter.convert(depth, rgb)
            except ValueError as exc:
                if hasattr(exc,'count'):
                    self._invalid=exc.count
                    self._dropped+=1
                else:
                    blockers.append(f"相机点云转换失败（{exc}）")
        if blockers:
            self._dropped += int(self._pair is not None)
            self._pair = self._cached = None
        if self._invalid is not None and self._pair is not None:
            metrics['valid_count']=self._invalid
            metrics['points']=self._invalid
            blockers.append('点云转换失败，工作区有效点少于 1024，未补点')
        if not self._ext_ok:
            blockers.append("未核验相机实时外参，固定外参仅供诊断")
        metrics["dropped"] = self._dropped
        if self._cached is None:
            return None, metrics, blockers
        points, diag = self._cached
        metrics.update(diag, points=len(points), brightness=diag["rgb_median_8bit"])
        return points, metrics, blockers
