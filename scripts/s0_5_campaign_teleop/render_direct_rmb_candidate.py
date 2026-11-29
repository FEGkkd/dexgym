#!/usr/bin/env python3
"""Render the signed Root 5 timeline with raw geometry and observed dynamics."""

import argparse
import json
from pathlib import Path
import subprocess

import mujoco
import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation

from analyze_legacy_start_intent_overlay import font
from dexgym.tasks.direct.wholebody_s05.v1.rmb.home_anchored_intent import VIRTUAL_WORLD_FROM_OPENVR
from dexgym.tasks.direct.wholebody_s05.v1.rmb.human_motion_features import MANUS_NODE_NAMES
from dexgym.tasks.direct.wholebody_s05.v1.rmb.schema import file_sha, write_json
from screen_causal_rmb_physics import read_arrays
from swept_live_guard import SIGNED_SHA, verified_robot


NAMES = ("原始 MANUS + Tracker", "直接人体几何", "旧 main Reference", "共享 START Reference", "MuJoCo 物理反馈")
WIDTH, HEIGHT = 340, 345
CANVAS = (1760, 470)
INK, MUTED = "#21384b", "#50687e"
COLORS = ("#057f9e", "#bd5939")
VIEW = np.asarray([[.8, -.12], [.6, .16], [0., .98]])


def saved_rows(path, manifest, fields):
    pieces = [read_arrays(path.parent, entry, fields) for entry in manifest["partitions"]]
    return {field: np.concatenate([piece[field] for piece in pieces]) for field in fields}


def matrices(q):
    return Rotation.from_quat(q.reshape(-1, 4)).as_matrix().reshape(*q.shape[:-1], 3, 3)


def raw_points(bank):
    r = matrices(bank["human_registered_wrist_xyzw"])
    xyz = bank["human_manus_node_xyz"] - bank["human_manus_node_xyz"][:, :, :1]
    world = xyz @ r.swapaxes(-1, -2) + bank["human_registered_wrist_xyz"][:, :, None]
    valid = (bank["human_manus_node_xyz_mask"] & bank["human_registered_wrist_xyz_mask"][..., None]
             & bank["human_registered_wrist_xyzw_mask"][..., None])
    return world @ VIRTUAL_WORLD_FROM_OPENVR.T, valid


def direct_points(bank, reference):
    attachment = np.asarray(reference["calibration"]["proxy_from_hand"])
    p, r = bank["human_wrist_xyz"], bank["human_wrist_rotation"]
    local = bank["human_local_landmark_xyz"].reshape(-1, 2, 20, 3)
    located = local @ (r @ attachment[:, :3, :3]).swapaxes(-1, -2)
    located += np.einsum("nsij,sj->nsi", r, attachment[:, :3, 3])[:, :, None] + p[:, :, None]
    visible = (bank["human_local_landmark_xyz_mask"].reshape(-1, 2, 20)
               & bank["human_wrist_xyz_mask"][..., None] & bank["human_wrist_rotation_mask"][..., None])
    return (np.concatenate((p[:, :, None], located), axis=2),
           np.concatenate((bank["human_wrist_xyz_mask"][..., None], visible), axis=2))


def fit_view(points, valid):
    pixels = points[valid] @ VIEW
    low = pixels.min(axis=0)
    high = pixels.max(axis=0)
    center = (low+high) / 2
    scale = min(np.asarray([WIDTH-36, HEIGHT-40]) / np.maximum(high-low, 1e-9))
    return (points @ VIEW - center) * [scale, -scale] + [WIDTH/2, HEIGHT/2]


def edges():
    raw = []
    for i, (finger, joint) in enumerate(MANUS_NODE_NAMES[1:], 1):
        raw.append((0 if joint == "MCP" else i-1, i))
    direct = [(0 if i % 4 == 1 else i-1, i) for i in range(1, 21)]
    return raw, direct


def bones(p, mask, connections, *, pinch=None):
    image = Image.new("RGB", (WIDTH, HEIGHT), "#f9fcfd")
    draw = ImageDraw.Draw(image)
    for side in range(2):
        for a, b in connections:
            if mask[side, a] and mask[side, b]:
                draw.line((tuple(p[side, a]), tuple(p[side, b])), fill=COLORS[side], width=3)
        if pinch is not None and mask[side, 4] and mask[side, 8]:
            draw.line((tuple(p[side, 4]), tuple(p[side, 8])), fill="#ca4e91", width=2)
        for x, y in p[side, mask[side]]:
            draw.ellipse((x-2, y-2, x+2, y+2), fill=COLORS[side])
    return image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("reference", "physical", "legacy", "model", "model-receipt", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    ref, sim = [json.loads(path.read_bytes()) for path in (args.reference, args.physical)]
    if sim["candidate_manifest_sha256"] != file_sha(args.reference) or ref["planned_ticks"] != 4844:
        raise ValueError("Physical sidecar must match the complete Root 5 timeline")
    bank = saved_rows(args.reference, ref, (
        "tick_ns", "q_nominal", "nominal_valid", "start_active", "human_registered_wrist_xyz",
        "human_registered_wrist_xyz_mask", "human_registered_wrist_xyzw", "human_registered_wrist_xyzw_mask",
        "human_manus_node_xyz", "human_manus_node_xyz_mask", "human_wrist_xyz", "human_wrist_xyz_mask",
        "human_wrist_rotation", "human_wrist_rotation_mask", "human_local_landmark_xyz", "human_local_landmark_xyz_mask",
        "human_pinch_xyz", "human_pinch_xyz_mask",
    ))
    physical = saved_rows(args.physical, sim, ("tick_ns", "q_actual", "physical_valid", "physical_substeps",
                                                 "substep_observed", "reset_boundary", "reason"))
    with np.load(args.legacy, allow_pickle=False) as old:
        old_time, q_old = old["time_ns"], old["q_ref"]
    if not np.array_equal(bank["tick_ns"], physical["tick_ns"]):
        raise ValueError("Reference and physical clocks differ")
    relative = bank["tick_ns"] - bank["tick_ns"][0]
    np.testing.assert_allclose(relative, old_time-old_time[0], rtol=0, atol=1000)
    np.testing.assert_allclose(relative, np.arange(4844)*20_000_000, rtol=0, atol=1000)
    assets = json.loads(args.model_receipt.read_bytes())["model_identity"]["signed"]
    robot = verified_robot(args.model, SIGNED_SHA, assets)
    raw, raw_mask = raw_points(bank)
    direct, direct_mask = direct_points(bank, ref)
    raw, direct = fit_view(raw, raw_mask), fit_view(direct, direct_mask)
    raw_edges, direct_edges = edges()
    rig, data = robot.model, mujoco.MjData(robot.model)
    reverse = {code: name for name, code in sim["reason_ids"].items()}
    big, title, small = font(24, True), font(17, True), font(13)
    args.out.mkdir(parents=True, exist_ok=False)
    video = args.out / "root5-direct-geometry-physical.mp4"
    rig.vis.global_.offwidth = max(rig.vis.global_.offwidth, WIDTH)
    rig.vis.global_.offheight = max(rig.vis.global_.offheight, HEIGHT)
    command = ["ffmpeg", "-nostdin", "-v", "error", "-n", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s",
               f"{CANVAS[0]}x{CANVAS[1]}", "-r", "25", "-i", "-", "-an", "-threads", "2", "-c:v", "libx264",
               "-crf", "23", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(video)]
    with mujoco.Renderer(rig, height=HEIGHT, width=WIDTH) as renderer, subprocess.Popen(command, stdin=subprocess.PIPE) as pipe:
        for i in range(0, len(relative), 2):
            page = Image.new("RGB", CANVAS, "#edf3f7")
            draw = ImageDraw.Draw(page)
            draw.text((10, 8), f"第 5 根  ·  原始人体几何与候选物理回放  ·  {relative[i]*1e-9:06.2f} 秒", font=big, fill=INK)
            offsets = [10 + 350*j for j in range(5)]
            for x, name in zip(offsets, NAMES, strict=True):
                draw.text((x+4, 48), name, font=title, fill=INK)
                draw.rectangle((x, 78, x+WIDTH, 78+HEIGHT), fill="#f9fcfd")
            page.paste(bones(raw[i], raw_mask[i], raw_edges), (offsets[0], 78))
            page.paste(bones(direct[i], direct_mask[i], direct_edges, pinch=True), (offsets[1], 78))
            substeps = int(physical["physical_substeps"][i])
            observed = int(physical["substep_observed"][i].sum())
            for x, q, active in zip(offsets[2:], (q_old[i], bank["q_nominal"][i], physical["q_actual"][i]),
                                    (np.isfinite(q_old[i]).all(), bank["start_active"][i], substeps > 0 and observed == substeps),
                                    strict=True):
                if active:
                    data.qpos[robot.q_indices] = q
                    mujoco.mj_forward(rig, data)
                    renderer.update_scene(data, camera="home_front_top")
                    page.paste(Image.fromarray(renderer.render()), (x, 78))
                else:
                    draw.text((x+WIDTH//2, 240), "缺测／未执行", font=title, fill=MUTED, anchor="mm")
            state = reverse[int(physical["reason"][i])]
            status = ("RSI · " if physical["reset_boundary"][i] else "") + f"{state}  {substeps}/10"
            nominal = "名义可用" if bank["nominal_valid"][i] else "START 前／控制缺失"
            draw.text((10, 436), "左右手同一坐标视图", font=small, fill=MUTED)
            draw.text((offsets[1], 436), "洋红为拇食向量 · 原始人手拓扑", font=small, fill=MUTED)
            draw.text((offsets[2], 436), "归档关节参考 FK", font=small, fill=MUTED)
            draw.text((offsets[3], 436), nominal, font=small, fill=MUTED)
            draw.text((offsets[4], 436), status, font=small, fill=MUTED)
            if i in (104, 4200):
                page.save(args.out / f"frame-{i:04d}.png")
            pipe.stdin.write(page.tobytes())
            if (i+2) % 800 == 0:
                print("RENDERED", (i+2)//2, flush=True)
        pipe.stdin.close()
        if pipe.wait():
            raise RuntimeError("Video encoder failed")
    write_json(args.out/"receipt.json", {"scope": "DIAGNOSTIC_ONLY", "duration_s": 96.88,
                "frames": 2422, "source_planned_rows": 4844, "physical_display": "end of each recorded interval",
                "video_sha256": file_sha(video), "reference_manifest_sha256": file_sha(args.reference),
                "physical_manifest_sha256": file_sha(args.physical), "old_reference_sha256": file_sha(args.legacy),
                "model_sha256": SIGNED_SHA})


if __name__ == "__main__":
    main()
