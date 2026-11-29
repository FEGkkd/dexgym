#!/usr/bin/env python3
"""One-clip legacy reference upgrade with shared START and independent hand goals."""

import argparse
from collections import Counter
from hashlib import file_digest
import json
from pathlib import Path
import subprocess

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial.transform import Rotation

from build_native_rmb_root05 import NativeArmsAndStart
from dexgym.tasks.direct.wholebody_s0.retarget import run_hand_sdk
from dexgym.tasks.direct.wholebody_s05.v1.rmb.home_anchored_intent import (
    SimulationIntent, VIRTUAL_WORLD_FROM_OPENVR, _registered_pair, lock_registered_start,
)
from dexgym.tasks.direct.wholebody_s05.v1.rmb.teleop_native import TeleopNative
from functional_hand_intent_candidate import FunctionalFit, HandIntent, PAIRS, geometric_shape
from replay_home_anchored_pilot import palm_poses, read_frames
from swept_live_guard import LIVE_SHA, verified_robot


ANCHOR = 40
STOP = 360
FPS = 25
CANVAS = (1664, 560)
SIDES = ("left", "right")
COLORS = ("#1878a9", "#b85134")
INK, MUTED = "#20374d", "#526a7c"
BONE_CAMERA = np.array([[.80, -.08], [.60, .13], [0., .98]])


def sha(path):
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def archive(source):
    def arrays(name):
        with np.load(source / name, allow_pickle=False) as data:
            return {key: data[key] for key in data.files}

    aligned, parsed, reference = (arrays(name) for name in ("aligned.npz", "parsed.npz", "reference.npz"))
    if not np.array_equal(aligned["time_ns"], reference["time_ns"]) or len(reference["q_ref"]) != 4844:
        raise ValueError("Legacy reference and source grid do not match")
    return aligned, parsed, reference, *(json.loads((source / name).read_bytes())
                                        for name in ("quality.json", "configuration.json"))


def hands_at(aligned, parsed, quality, row):
    whole, four_landmarks = [], []
    for side in SIDES:
        stream = "manus_" + side
        index = int(aligned[stream + "_causal_index"][row])
        if index < 0 or not parsed[stream + "__valid"][index]:
            whole.append(None)
            four_landmarks.append(None)
            continue
        if parsed[stream + "__header_ns"][index] > aligned["time_ns"][row]:
            raise ValueError("Future MANUS frame in independent intent")
        graph = quality["streams"][stream]["topology"]
        root, = [i for i, item in enumerate(graph) if item[0] == item[1]]
        raw = parsed[stream + "__pose"][index, :, :3]
        relative = raw - raw[root]
        four = [[next(i for i, entry in enumerate(graph) if entry[2] == finger and entry[3] == joint)
                 for joint in ("MCP", "PIP", "DIP", "TIP")]
                for finger in ("Thumb", "Index", "Middle", "Ring", "Pinky")]
        whole.append(relative)
        four_landmarks.append(relative[four])
    return whole, four_landmarks


def target_pose(aligned, row):
    if not all(aligned["tracker_" + side + "_valid"][row] for side in SIDES) or not aligned["tracker_safety_valid"][row]:
        return None
    return _registered_pair([aligned["tracker_" + side + "_pose"][row] for side in SIDES])


def recorded_wrists(aligned, parsed, row):
    result = []
    for side in SIDES:
        stream = "tracker_" + side
        index = int(aligned[stream + "_causal_index"][row])
        if index < 0 or not parsed[stream + "__valid"][index]:
            result.append(None)
            continue
        if parsed[stream + "__header_ns"][index] > aligned["time_ns"][row]:
            raise ValueError("Future Tracker sample in raw visualization")
        result.append(_registered_pair([parsed[stream + "__pose"][index]] * 2)[0])
    return result


def transform_points(pose, local):
    return local @ pose[:3, :3].T + pose[:3, 3]


def fit_intent(robot, fit, mapper, registered, local):
    if registered is None or any(item is None for item in local):
        return None
    mapped = mapper.world_from_recording @ registered
    palms = mapped @ mapper.proxy_from_model_palm
    tcp = palms @ mapper.model_palm_from_scoring_tcp
    goals = {side: HandIntent.from_raw(local[side], fit.basis[side]) for side in range(2)}
    shape, outcome = [], []
    for side in range(2):
        fitted, log = fit.solve(goals, [side], robot.home, max_evaluations=20)
        shape.append(robot.geometry(fitted).local[side].copy())
        outcome.append(log)
    local_target = np.stack(shape)
    named = np.stack([transform_points(pose, goal) for pose, goal in zip(palms, local_target, strict=True)])
    tips = named[:, :, -1]
    return {"mapped": mapped, "tcp": tcp, "local": local_target, "world": named, "tip": tips,
            "pinch_local": local_target[:, 1:, -1] - local_target[:, :1, -1],
            "cross_world": tips[1][None, :, :] - tips[0][:, None, :],
            "source_pair_vectors": np.stack([goals[side].vectors for side in range(2)]),
            "source_apertures": np.stack([goals[side].apertures for side in range(2)]),
            "shape": [geometric_shape(side) for side in local_target], "static_fit": outcome}


def pose_error(actual, target):
    return np.linalg.norm(actual.wrists - target[:, :3, 3], axis=-1), Rotation.from_matrix(
        target[:, :3, :3].transpose(0, 2, 1) @ actual.rotations).magnitude()


def build(args, robot):
    aligned, parsed, old, quality, config = archive(args.source)
    # Use the existing mature raw-event Wuji processing and 50 Hz interpolation.
    hand_raw, hand_valid, hand_log = run_hand_sdk(parsed, aligned, quality["streams"], config, args.wuji)
    hand_q = np.clip(hand_raw, robot.bounds[14:, 0], robot.bounds[14:, 1]).astype(np.float32)
    frames = read_frames(args.frames)
    home = robot.geometry(robot.home)
    start = target_pose(aligned, ANCHOR)
    home_palms = palm_poses(home)
    frames[0] = lock_registered_start(start, home_palms, align_yaw=True)
    mapper = SimulationIntent(frames[0], home, proxy_from_model_palm=frames[3:5])
    start_registered = frames[0] @ start
    anchor_gap = float(np.linalg.norm(start[1, :3, 3] - start[0, :3, 3]))
    home_axis, actual_axis = np.diff(home_palms[:, :2, 3], axis=0)[0], np.diff(start_registered[:, :2, 3], axis=0)[0]
    mid_error = float(np.linalg.norm(start_registered[:, :3, 3].mean(0) - home_palms[:, :3, 3].mean(0)))
    np.testing.assert_allclose(np.linalg.norm(actual_axis / np.linalg.norm(actual_axis) -
                                               home_axis / np.linalg.norm(home_axis)), 0., atol=1e-10)
    np.testing.assert_allclose(mid_error, 0, atol=1e-10)
    fit = FunctionalFit(robot, None)
    nominal = robot.home.copy()
    both_locked = np.zeros(40, dtype=bool)
    first = 0 if args.full_recording else ANCHOR
    end = len(aligned["time_ns"]) if args.full_recording else STOP
    rows, steps, status_counts = [], Counter(), Counter()
    warmup = {}
    with TeleopNative(args.bridge, args.marvin_config, args.teleop) as kernel:
        adapter = NativeArmsAndStart(robot, kernel, frames)
        branch = adapter.reset(robot.home)

        def step(target):
            nonlocal nominal, branch
            current = adapter.propose(target, nominal, nominal, branch, hand_axes=both_locked)
            nominal[:14] = current.q_requested[:14]
            branch = current.q_branch
            return [int(code) for code in current.status[:2]]

        start_tcp = start_registered @ frames[3:5] @ mapper.model_palm_from_scoring_tcp
        for i in range(1500):
            codes = step(start)
            if i % 5 == 4:
                ep, er = pose_error(robot.geometry(nominal), start_tcp)
                if np.max(ep) <= .003 and np.max(er) <= np.deg2rad(3):
                    break
        warmup = {"nominal_elapsed_s": (i+1)*.004, "wrist_error_m": ep.tolist(), "wrist_error_rad": er.tolist(),
                  "last_status": codes, "reached_3mm_3deg": bool(np.max(ep) <= .003 and np.max(er) <= np.deg2rad(3))}
        for row in range(first, end):
            registered = target_pose(aligned, row)
            raw, raw_four = hands_at(aligned, parsed, quality, row)
            old_q = old["q_ref"][row]
            intent = None
            intent_error = None
            if row < ANCHOR:
                status = "PRE_START"
                latest = None
                nominal_row = None
            else:
                try:
                    intent = fit_intent(robot, fit, mapper, registered, raw_four)
                except ValueError as exc:
                    # Degenerate source geometry stays in the original time grid with its mask.
                    intent_error = str(exc)
                statuses = [step(registered) for _ in range(5)]
                for side in range(2):
                    ax = slice(14 + 20 * side, 34 + 20 * side)
                    proposed = hand_q[row, side*20:(side+1)*20]
                    if registered is not None and hand_valid[row, side] and np.isfinite(proposed).all():
                        nominal[ax] = proposed
                for substep in statuses:
                    steps.update(substep)
                latest = statuses[-1]
                if registered is None or not hand_valid[row].all():
                    status = "INPUT_HOLD"
                elif any(code not in (1, 2) for code in latest):
                    status = "ARM_HOLD_OR_FALLBACK"
                elif intent is None:
                    status = "INTENT_UNAVAILABLE"
                else:
                    status = "NOMINAL_AVAILABLE"
                nominal_row = nominal.copy()
            status_counts[status] += 1
            shown_wrists = recorded_wrists(aligned, parsed, row) if args.full_recording else (
                list(registered) if registered is not None else [None, None])
            entry = {"row": row, "time_ns": int(aligned["time_ns"][row]), "registered": registered,
                     "recorded_wrists": shown_wrists, "raw": raw, "status": status,
                     "intent": intent, "intent_error": intent_error, "arm_status": latest, "hand_valid": hand_valid[row].copy(),
                     "q_nominal": nominal_row, "q_old": old_q.copy(), "old_admitted": bool(old["in_library"][row])}
            if intent is not None:
                np.testing.assert_allclose(np.linalg.inv(intent["mapped"][0]) @ intent["mapped"][1],
                                           np.linalg.inv(registered[0]) @ registered[1], atol=1e-10)
                reference_geometry = robot.geometry(nominal_row)
                old_geometry = robot.geometry(old_q) if np.isfinite(old_q).all() else None
                entry["new_error"] = pose_error(reference_geometry, intent["tcp"])
                entry["new_tip_error_m"] = np.linalg.norm(reference_geometry.tips - intent["tip"], axis=-1)
                entry["new_pinch_error_m"] = np.linalg.norm(
                    reference_geometry.local[:, 1:, -1] - reference_geometry.local[:, :1, -1] - intent["pinch_local"], axis=-1)
                if old_geometry is not None:
                    entry["old_error"] = pose_error(old_geometry, intent["tcp"])
                    entry["old_tip_error_m"] = np.linalg.norm(old_geometry.tips - intent["tip"], axis=-1)
            rows.append(entry)
            if args.full_recording and (row + 1) % 500 == 0:
                print(f"REFERENCE_ROWS {row + 1}/{end}", flush=True)
    paired = [entry for entry in rows if "old_error" in entry]
    metrics = {"paired_rows": len(paired)}
    for label in ("new", "old"):
        metrics[label + "_wrist_position_p95_mm"] = (
            1000 * np.percentile([entry[label + "_error"][0] for entry in paired], 95, axis=0)).tolist()
        metrics[label + "_wrist_rotation_p95_deg"] = np.rad2deg(
            np.percentile([entry[label + "_error"][1] for entry in paired], 95, axis=0)).tolist()
        metrics[label + "_max_ten_tip_p95_mm"] = float(1000 * np.percentile(
            [entry[label + "_tip_error_m"].max() for entry in paired], 95))
    mask = np.isfinite(hand_q[ANCHOR:end]) & np.isfinite(old["q_ref"][ANCHOR:end, 14:])
    metrics["replayed_wuji_vs_archived_hand_max_abs_rad"] = float(
        np.max(np.abs(hand_q[ANCHOR:end] - old["q_ref"][ANCHOR:end, 14:])[mask]))
    yaw = Rotation.from_matrix(frames[0, :3, :3] @ VIRTUAL_WORLD_FROM_OPENVR.T).as_euler("xyz", degrees=True)[2]
    receipt = {"scope": "ONE_RECORDING_DIAGNOSTIC_ONLY" if args.full_recording else "ONE_SEGMENT_DIAGNOSTIC_ONLY",
               "source_id": quality["id"], "anchor_original_row": ANCHOR,
               "old_archive_anchor_original_row": json.loads((args.source/"retarget_quality.json").read_bytes())["anchor"]["frame"],
               "relative_start_seconds": (aligned["time_ns"][ANCHOR] - aligned["time_ns"][0]) * 1e-9,
               "first_video_recording_time_seconds": (aligned["time_ns"][first] - aligned["time_ns"][0]) * 1e-9,
               "original_recording_rows": len(aligned["time_ns"]), "video_ledger_rows": len(rows),
               "status_counts": dict(status_counts),
               "independent_intent_rows": sum(row["intent"] is not None for row in rows),
               "old_archive_timing_retained": True, "common_yaw_deg": float(yaw), "T_robot_from_openvr": frames[0].tolist(),
               "registered_wrist_gap_before_m": anchor_gap,
               "registered_wrist_gap_after_m": float(np.linalg.norm(np.diff(start_registered[:, :3, 3], axis=0))),
               "start_midpoint_error_m": mid_error, "warmup": warmup, "native_arm_codes_250hz": dict(steps),
               "hand_sdk": hand_log, "metrics": metrics, "full_body_dynamic_target_solved": False,
               "kinematic_reference_only": True, "wrist_palm_scope": "ENGINEERING_PROXY_ONLY"}
    return rows, receipt, quality


def font(size, bold=False):
    variant = "Bold" if bold else "Regular"
    return ImageFont.truetype(f"/usr/share/fonts/opentype/noto/NotoSansCJK-{variant}.ttc", size, index=2)


def bones(draw, hands, edges, center, pixel_center, scale):
    for side, (value, pairs) in enumerate(zip(hands, edges, strict=True)):
        if value is None:
            continue
        p = (value - center) @ BONE_CAMERA * [scale, -scale] + pixel_center
        for a, b in pairs:
            draw.line((tuple(p[a]), tuple(p[b])), fill=COLORS[side], width=3)
        for x, y in p[::4]:
            draw.ellipse((x-2, y-2, x+2, y+2), fill=COLORS[side])


def render(args, robot, rows, receipt, quality):
    title, label, small = font(27, True), font(18, True), font(13)
    rig = robot.model
    render_data = mujoco.MjData(rig)
    width, height = 378, 348
    rig.vis.global_.offwidth = max(rig.vis.global_.offwidth, width)
    rig.vis.global_.offheight = max(rig.vis.global_.offheight, height)
    graphs = [quality["streams"]["manus_" + side]["topology"] for side in SIDES]
    raw_edges = [[(node[1], node[0]) for node in graph if node[0] != node[1]] for graph in graphs]
    intent_edges = [[(0, i*4+1) for i in range(5)] + [(i*4+j, i*4+j+1)
                                                     for i in range(5) for j in range(1,4)]] * 2
    first = rows[0]
    anchor = next(row for row in rows if row["row"] == ANCHOR)
    world_start = np.mean(anchor["registered"][:, :3, 3], axis=0)
    T = np.array(receipt["T_robot_from_openvr"])
    target_center = T[:3, :3] @ world_start + T[:3, 3]
    target_basis = VIRTUAL_WORLD_FROM_OPENVR
    def raw_points(entry):
        return [None if points is None or pose is None else
                (transform_points(pose, points) - world_start) @ target_basis.T
                for pose, points in zip(entry["recorded_wrists"], entry["raw"], strict=True)]

    def intent_points(intent):
        return [np.vstack([intent["mapped"][side, :3, 3], intent["world"][side].reshape(-1, 3)])
                for side in range(2)]

    scale = 410.
    if args.full_recording:
        extent = np.zeros(2)
        for entry in rows:
            for p in raw_points(entry):
                if p is not None:
                    extent = np.maximum(extent, np.max(np.abs(p @ BONE_CAMERA), axis=0))
            if entry["intent"] is not None:
                for p in intent_points(entry["intent"]):
                    extent = np.maximum(extent, np.max(np.abs((p - target_center) @ BONE_CAMERA), axis=0))
        scale = min(scale, *(np.array([177., 155.]) / np.maximum(extent, 1e-9)))
    video = args.out / "s05-reference-upgrade.mp4"
    ffmpeg = ["ffmpeg", "-nostdin", "-v", "error", "-n", "-f", "rawvideo", "-pix_fmt", "rgb24",
              "-s", f"{CANVAS[0]}x{CANVAS[1]}", "-r", str(FPS), "-i", "-", "-an", "-threads", "2",
              "-c:v", "libx264", "-crf", "21", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(video)]
    with mujoco.Renderer(rig, height=height, width=width) as viewer, subprocess.Popen(ffmpeg, stdin=subprocess.PIPE) as pipe:
        for i, entry in enumerate(rows[::2]):
            image = Image.new("RGB", CANVAS, "#eef4f7")
            draw = ImageDraw.Draw(image)
            draw.text((16, 12), "第 5 根  ·  共享 START 与独立人体目标", font=title, fill=INK)
            time = (entry["time_ns"] - first["time_ns"]) * 1e-9 + receipt["first_video_recording_time_seconds"]
            draw.text((18, 63), f"录包时间 {time:.2f} 秒   |   蓝色左手   橙色右手   |   名义 Reference 对照",
                      font=small, fill=MUTED)
            offsets = (15, 429, 843, 1257)
            for x, header, info in zip(offsets, ("原始双手", "独立 Human Intent", "旧 Reference", "新 Reference"),
                                       ("MANUS 配录包腕姿态", "映射双腕与形态适配手型", "归档 54 维关节正运动学",
                                        "Marvin IK + 同一 Wuji 手部参考"), strict=True):
                draw.rounded_rectangle((x, 94, x+392, 507), 11, fill="white", outline="#d8e4eb")
                draw.text((x+12, 110), header, font=label, fill=INK)
                draw.text((x+12, 139), info, font=small, fill=MUTED)
            intent = entry["intent"]
            bones(draw, raw_points(entry), raw_edges, np.zeros(3), (209, 336), scale)
            if intent is not None:
                bones(draw, intent_points(intent), intent_edges, target_center, (623, 336), scale)
            else:
                draw.text((623, 332), "START 前" if entry["status"] == "PRE_START" else "当拍目标缺失",
                          font=label, fill=MUTED, anchor="mm")
            for x, name in zip(offsets[2:], ("q_old", "q_nominal"), strict=True):
                q = entry[name]
                if q is not None and np.isfinite(q).all():
                    render_data.qpos[robot.q_indices] = q
                    mujoco.mj_forward(rig, render_data)
                    viewer.update_scene(render_data, camera="home_front_top")
                    image.paste(Image.fromarray(viewer.render()), (x+7, 157))
                else:
                    draw.text((x + 196, 331), "START 前" if q is None else "归档关节缺失",
                              font=label, fill=MUTED, anchor="mm")
            draw.text((19, 524), "同一录包时轴。Human Intent 来自人手数据；机器人两栏是关节参考 FK。腕掌外参未知。",
                      font=small, fill=MUTED)
            notes = {"PRE_START": "START 前", "INPUT_HOLD": "输入缺失或部分保持",
                     "ARM_HOLD_OR_FALLBACK": "原生保持或回退", "INTENT_UNAVAILABLE": "独立目标缺失"}
            if entry["status"] in notes:
                draw.text((1230, 525), notes[entry["status"]], font=small, fill="#964323")
            if entry["row"] == ANCHOR + 64:
                image.save(args.out / "poster.png")
            pipe.stdin.write(image.tobytes())
            if args.full_recording and (i+1) % 600 == 0:
                print(f"VIDEO_FRAMES {i+1}/{(len(rows)+1)//2}", flush=True)
        pipe.stdin.close()
        if pipe.wait():
            raise RuntimeError("Video encoding failed")
    return video


def json_values(value):
    if isinstance(value, np.ndarray):
        return json_values(value.tolist())
    if isinstance(value, (np.floating, float)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, dict):
        return {key: json_values(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_values(item) for item in value]
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "model", "model-receipt", "frames", "teleop", "bridge", "marvin-config", "wuji", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--full-recording", action="store_true")
    args = parser.parse_args()
    assets = json.loads(args.model_receipt.read_bytes())["model_identity"]["live"]
    robot = verified_robot(args.model, LIVE_SHA, assets)
    args.out.mkdir(exist_ok=False)
    rows, receipt, quality = build(args, robot)
    ledger = args.out / "reference-and-intent.jsonl"
    with ledger.open("x", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(json_values(row), allow_nan=False, separators=(",", ":")) + "\n")
    print(json.dumps(receipt), flush=True)
    video = render(args, robot, rows, receipt, quality)
    receipt.update({"model_sha256": sha(args.model), "wuji_sha256": sha(args.wuji),
                    "native_bridge_sha256": sha(args.bridge), "reference_ledger_sha256": sha(ledger),
                    "video_sha256": sha(video), "poster_sha256": sha(args.out / "poster.png"),
                    "source_sha256": {key: sha(args.source / key) for key in ("aligned.npz", "parsed.npz",
                                                                              "reference.npz", "quality.json")}})
    (args.out / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    main()
