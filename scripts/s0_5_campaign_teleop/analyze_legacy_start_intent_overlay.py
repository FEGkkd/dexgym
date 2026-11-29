"""Reproject the saved Root 5 nominal reference and attribute fingertip discrepancies."""

import argparse
from collections import Counter
from hashlib import file_digest
from itertools import combinations
import json
from pathlib import Path
import subprocess

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial.transform import Rotation

from dexgym.tasks.direct.wholebody_s05.p02.intent import hand_basis
from swept_live_guard import LIVE_SHA, verified_robot


SIDE = ("左手", "右手")
FINGER = ("拇指", "食指", "中指", "无名指", "小指")
NAME = tuple(side + finger for side in SIDE for finger in FINGER)
PAIR = np.asarray(list(combinations(range(5), 2)))
INTENT, REF, ERROR = "#0cbbca", "#eda63c", "#f06973"
INK, MUTED = "#172d40", "#4d6578"
WIDTH, HEIGHT = 840, 548
CANVAS = (1280, 720)
FPS = 25


def sha(path):
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def stats(x):
    return dict(zip(("p50", "p95", "p99", "max"),
                    map(float, (*np.percentile(x, [50, 95, 99]), np.max(x))), strict=True))


def norm(x):
    return np.linalg.norm(x, axis=-1)


def analyze(rows, robot):
    """Use one paired exact vector identity, in the target TCP frame."""
    first = rows[0]["time_ns"]
    for entry in rows:
        entry["time"] = (entry["time_ns"] - first) * 1e-9
        q, goal = entry["q_nominal"], entry["intent"]
        if q is None or goal is None:
            continue
        actual = robot.geometry(q)
        tcp = np.asarray(goal["tcp"])
        p, r = tcp[:, :3, 3], tcp[:, :3, :3]
        target_tip = np.asarray(goal["tip"])
        local = (actual.tips - actual.wrists[:, None, :]) @ actual.rotations
        relocated = local @ r.transpose(0, 2, 1) + p[:, None, :]
        translation = np.broadcast_to((actual.wrists - p)[:, None, :], actual.tips.shape)
        orientation = actual.tips - relocated - translation
        shape = relocated - target_tip
        total = actual.tips - target_tip
        np.testing.assert_allclose(total, translation + orientation + shape, atol=1e-12)
        np.testing.assert_allclose(norm(total), entry["new_tip_error_m"], atol=1e-11)
        np.testing.assert_allclose(norm(shape), norm(actual.local[:, :, -1] - np.asarray(goal["local"])[:, :, -1]),
                                   atol=1e-11)
        pair = lambda x: x[:, PAIR[:, 1], -1] - x[:, PAIR[:, 0], -1]
        human = np.asarray(goal["source_pair_vectors"])
        goal_pair, ref_pair = pair(np.asarray(goal["local"])), pair(actual.local)
        entry["audit"] = {
            "actual": actual, "world": norm(total) * 1e3,
            "shift": norm(translation) * 1e3, "turn": norm(orientation) * 1e3,
            "shape": norm(shape) * 1e3, "vectors": [translation, orientation, shape],
            "error": total, "wrist_deg": np.rad2deg(Rotation.from_matrix(
                r.transpose(0, 2, 1) @ actual.rotations).magnitude()),
            "pair_human_mm": norm(human) * 1e3, "pair_goal_mm": norm(goal_pair) * 1e3,
            "pair_ref_mm": norm(ref_pair) * 1e3,
            "morphology_vector_mm": norm(goal_pair - human) * 1e3,
            "ref_goal_vector_mm": norm(ref_pair - goal_pair) * 1e3,
            "ref_human_vector_mm": norm(ref_pair - human) * 1e3,
        }


def summarize(rows):
    audits = [e["audit"] for e in rows]
    keys = ("world", "shape", "shift", "turn")
    data = {k: np.stack([a[k] for a in audits]) for k in keys}
    world = data["world"].reshape(-1, 10)
    worst = world.argmax(axis=1)
    max_world = world.max(axis=1)
    start = np.arange(len(rows))
    tail = max_world >= np.percentile(max_world, 95)
    vecs = np.stack([np.stack(a["vectors"], axis=2) for a in audits]).reshape(-1, 10, 3, 3)
    residual = np.stack([a["error"] for a in audits]).reshape(-1, 10, 3)
    worst_error = residual[start, worst]
    axes = worst_error / np.maximum(norm(worst_error)[:, None], 1e-15)
    signed = (vecs[start, worst] * axes[:, None, :]).sum(axis=2) * 1e3
    np.testing.assert_allclose(signed.sum(axis=1), max_world, atol=1e-9)
    moved = np.stack([a["pair_human_mm"] for a in audits])
    g = np.stack([a["pair_goal_mm"] for a in audits])
    q = np.stack([a["pair_ref_mm"] for a in audits])
    pinch = {}
    for side, label in enumerate(SIDE):
        for idx, title in enumerate(("拇食", "拇中")):
            near = moved[:, side, idx] <= 20
            entry = {"source_near_count": int(near.sum()), "both_target_near_count": int(np.sum(near & (g[:, side, idx] <= 20))),
                     "both_reference_near_count": int(np.sum(near & (q[:, side, idx] <= 20)))}
            if near.any():
                for k, values in (("human", moved), ("target", g), ("reference", q)):
                    entry[k + "_gap_mm"] = stats(values[near, side, idx])
                for k in ("morphology_vector_mm", "ref_goal_vector_mm", "ref_human_vector_mm"):
                    entry[k] = stats(np.array([a[k][side, idx] for a in audits])[near])
                entry["morphology_gap_abs_error_mm"] = stats(np.abs(g[near, side, idx] - moved[near, side, idx]))
            pinch[label + title] = entry
    peak = [int(i) for i in np.argsort(max_world)[::-1]]
    witnesses = []
    for i in peak:
        e, digit = rows[i], int(worst[i])
        if all(abs(e["time"] - w["time_s"]) > 2 for w in witnesses):
            witnesses.append({"row": e["row"], "time_s": e["time"], "finger": NAME[digit],
                              "status": e["status"],
                              "wrist_deg": float(e["audit"]["wrist_deg"][digit // 5]),
                              **{k + "_mm": float(data[k].reshape(-1, 10)[i, digit]) for k in keys}})
        if len(witnesses) == 5:
            break
    return {
        "rows": len(rows), "states": dict(Counter(e["status"] for e in rows)),
        "per_frame_max_mm": {k: stats(x.max(axis=(1, 2))) for k, x in data.items()},
        "per_hand_max_mm": {side: {k: stats(x[:, i].max(axis=1)) for k, x in data.items()}
                            for i, side in enumerate(SIDE)},
        "per_finger_mm": {name: {k: stats(x.reshape(-1, 10)[:, d]) for k, x in data.items()}
                          for d, name in enumerate(NAME)},
        "tail": {"rows": int(tail.sum()), "threshold_mm": float(np.min(max_world[tail])),
                 "worst_fingers": dict(Counter(NAME[int(i)] for i in worst[tail])),
                 "signed_projection_mean_mm": dict(zip(("shift", "turn", "shape"), signed[tail].mean(0).tolist(), strict=True)),
                 "worst_point_mean_mm": float(max_world[tail].mean())},
        "near_pinch_20mm": pinch,
        "worst_examples": witnesses,
    }


def font(size, bold=False):
    weight = "Bold" if bold else "Regular"
    return ImageFont.truetype(f"/usr/share/fonts/opentype/noto/NotoSansCJK-{weight}.ttc", size, index=2)


def project(scene, xyz):
    left, right = scene.camera[0], scene.camera[1]
    origin = (left.pos + right.pos) / 2
    forward, up = left.forward.astype(float), left.up.astype(float)
    side = np.cross(forward, up)
    point = np.asarray(xyz) - origin
    depth = point @ forward
    near = left.frustum_near
    y = (point @ up) * near / depth
    x = (point @ side) * near / depth
    height = left.frustum_top - left.frustum_bottom
    return np.stack((WIDTH / 2 + (x - left.frustum_center) * HEIGHT / height,
                     (left.frustum_top - y) * HEIGHT / height), axis=-1)


def dot(draw, xy, color, radius=4, *, hollow=False):
    x, y = xy
    box = (x-radius, y-radius, x+radius, y+radius)
    draw.ellipse(box, fill=None if hollow else color, outline=color, width=2)


def bone(draw, root, landmarks, color, width=3):
    for chain in landmarks:
        draw.line([tuple(root), *map(tuple, chain)], fill=color, width=width)


def render(rows, robot, out, poster_row, witnesses):
    rig = robot.model
    render_data = mujoco.MjData(rig)
    rig.vis.global_.offwidth = max(rig.vis.global_.offwidth, WIDTH)
    rig.vis.global_.offheight = max(rig.vis.global_.offheight, HEIGHT)
    home = robot.geometry(robot.home)
    palm_views = [hand_basis(hand[1:, 0])[:, [1, 0]] for hand in home.local]
    title, medium, small, tag = font(27, True), font(18, True), font(15), font(13, True)
    video = out / "root5-reference-intent-overlay.mp4"
    command = ["ffmpeg", "-nostdin", "-v", "error", "-n", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", f"{CANVAS[0]}x{CANVAS[1]}", "-r", str(FPS), "-i", "-", "-an", "-threads", "2",
               "-c:v", "libx264", "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(video)]
    selected = {round(w["row"] / 2) * 2 for w in witnesses[:3]}
    save = selected | {poster_row, 104}
    frame_times = np.asarray([e["time"] for e in rows])
    np.testing.assert_allclose(np.diff(frame_times), 0.02, atol=1e-9)
    with mujoco.Renderer(rig, height=HEIGHT, width=WIDTH) as viewer, subprocess.Popen(command, stdin=subprocess.PIPE) as pipe:
        for i, entry in enumerate(rows[::2]):
            image = Image.new("RGB", CANVAS, "#edf3f7")
            d = ImageDraw.Draw(image)
            d.text((18, 12), "第 5 根  |  独立 Intent 叠加到新 Reference", fill=INK, font=title)
            time_text = f"{entry['time']:05.2f} 秒"
            labels = {"PRE_START": "START 前", "NOMINAL_AVAILABLE": "名义可用",
                      "ARM_HOLD_OR_FALLBACK": "臂保持／回退", "INPUT_HOLD": "输入缺失／部分保持"}
            d.text((1261, 19), time_text + "  ·  " + labels[entry["status"]], fill=INK, font=medium, anchor="ra")
            for x, color, label in ((20, INTENT, "独立目标骨架与指尖"), (260, REF, "Reference 指尖"),
                                     (460, ERROR, "同一指尖的误差连线")):
                dot(d, (x+7, 68), color, 5)
                d.text((x+20, 58), label, fill=INK, font=small)
            d.rounded_rectangle((13, 89, 859, 673), radius=12, fill="#182a3c")
            q = entry["q_nominal"]
            if q is not None:
                render_data.qpos[robot.q_indices] = q
                mujoco.mj_forward(rig, render_data)
                viewer.update_scene(render_data, camera="home_front_top")
                picture = Image.fromarray(viewer.render())
                overlay = ImageDraw.Draw(picture)
                if "audit" in entry:
                    goal, a = entry["intent"], entry["audit"]
                    actual = a["actual"]
                    t = project(viewer.scene, goal["world"])
                    f = project(viewer.scene, actual.tips)
                    target_wrists = project(viewer.scene, np.asarray(goal["tcp"])[:, :3, 3])
                    reference_wrists = project(viewer.scene, actual.wrists)
                    for s in range(2):
                        bone(overlay, target_wrists[s], t[s], INTENT)
                        dot(overlay, target_wrists[s], INTENT, 6, hollow=True)
                        dot(overlay, reference_wrists[s], REF, 4, hollow=True)
                        for finger in range(5):
                            endpoint = t[s, finger, -1]
                            overlay.line((tuple(endpoint), tuple(f[s, finger])), fill=ERROR, width=2)
                            dot(overlay, endpoint, INTENT)
                            dot(overlay, f[s, finger], REF)
                    side, finger = np.unravel_index(np.argmax(a["world"]), (2, 5))
                    dot(overlay, t[side, finger, -1], ERROR, 9, hollow=True)
                    dot(overlay, f[side, finger], ERROR, 9, hollow=True)
                image.paste(picture, (16, 92))
            else:
                d.text((435, 355), "START 前，无新 Reference", fill="white", font=medium, anchor="mm")

            if "audit" in entry:
                a = entry["audit"]
                s, j = np.unravel_index(np.argmax(a["world"]), (2, 5))
                d.text((28, 646), f"当拍最大指尖差   {SIDE[s]}{FINGER[j]}   {a['world'][s, j]:.1f} mm",
                       fill="white", font=medium)
            for side, top in enumerate((89, 381)):
                d.rounded_rectangle((870, top, 1266, top+282), radius=12, fill="white", outline="#d5e0e8")
                d.text((884, top+10), SIDE[side] + "  |  掌系对齐后的手型", fill=INK, font=medium)
                if "audit" not in entry:
                    d.text((1068, top+142), "无同拍目标与 Reference", fill=MUTED, font=small, anchor="mm")
                    continue
                actual = a["actual"]
                view = palm_views[side]
                center = np.array([1068, top+197])
                ref = actual.local[side] @ view * [940, -940] + center
                target = np.asarray(entry["intent"]["local"])[side] @ view * [940, -940] + center
                bone(d, center, target, INTENT)
                bone(d, center, ref, REF)
                for k in range(5):
                    d.line((tuple(target[k, -1]), tuple(ref[k, -1])), fill=ERROR, width=2)
                    dot(d, target[k, -1], INTENT)
                    dot(d, ref[k, -1], REF, hollow=True)
                k = int(np.argmax(a["shape"][side]))
                d.text((884, top+213), f"局部最大  {FINGER[k]} {a['shape'][side, k]:.1f} mm", fill=INK, font=medium)
                d.text((884, top+240), f"腕位移 {a['shift'][side, 0]:.2f} mm  ·  转角 {a['wrist_deg'][side]:.2f}°",
                       fill=MUTED, font=tag)
                d.text((884, top+260), f"拇食距离  目标 {a['pair_goal_mm'][side, 0]:.1f}  /  参考 "
                       f"{a['pair_ref_mm'][side, 0]:.1f} mm", fill=MUTED, font=tag)
            d.text((18, 691), "原录包时间轴 · 25 fps · 机器人画面为名义关节 FK · 工程腕掌坐标",
                   fill=MUTED, font=small)
            if entry["row"] in save:
                image.save(out / f"frame-{entry['row']:04d}.png")
            pipe.stdin.write(image.tobytes())
            if (i + 1) % 600 == 0:
                print(f"Rendered {i + 1}/{(len(rows)+1)//2} frames", flush=True)
        pipe.stdin.close()
        if pipe.wait():
            raise RuntimeError("Video encoding failed")
    return video


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("input", "model", "model-receipt", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--render", action="store_true")
    args = parser.parse_args()
    ledger = args.input / "reference-and-intent.jsonl"
    receipt = json.loads((args.input / "receipt.json").read_bytes())
    assert sha(ledger) == receipt["reference_ledger_sha256"]
    assert LIVE_SHA == receipt["model_sha256"]
    identity = json.loads(args.model_receipt.read_bytes())["model_identity"]["live"]
    robot = verified_robot(args.model, LIVE_SHA, identity)
    with ledger.open() as file:
        rows = [json.loads(line) for line in file]
    assert [e["row"] for e in rows] == list(range(4844))
    assert dict(Counter(e["status"] for e in rows)) == receipt["status_counts"]
    analyze(rows, robot)
    paired = [e for e in rows if "audit" in e]
    active = [e for e in paired if e["status"] == "NOMINAL_AVAILABLE"]
    common = [e for e in paired if e.get("old_error") is not None]
    original = receipt["metrics"]
    assert len(common) == original["paired_rows"] and len(active) == receipt["status_counts"]["NOMINAL_AVAILABLE"]
    np.testing.assert_allclose(np.percentile([e["audit"]["world"].max() for e in common], 95),
                               original["new_max_ten_tip_p95_mm"], atol=1e-9)
    joined = {"scope": "DIAGNOSTIC_ONLY_NOMINAL_FK", "model_sha256": LIVE_SHA,
              "reference_ledger_sha256": receipt["reference_ledger_sha256"],
              "script_sha256": sha(Path(__file__)), "planned": len(rows), "states": receipt["status_counts"],
              "all_paired": summarize(paired), "nominal_available": summarize(active)}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "intent-overlay-audit.json").write_text(json.dumps(joined, ensure_ascii=False, indent=2) + "\n")
    print("Verified saved ledger and FK, wrote attribution summary.", flush=True)
    if args.render:
        worst = joined["nominal_available"]["worst_examples"]
        poster = round(worst[0]["row"] / 2) * 2
        video = render(rows, robot, args.out, poster, worst)
        joined["video_sha256"] = sha(video)
        joined["poster"] = f"frame-{poster:04d}.png"
        (args.out / "intent-overlay-audit.json").write_text(json.dumps(joined, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
