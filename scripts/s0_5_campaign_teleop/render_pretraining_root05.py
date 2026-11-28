#!/usr/bin/env python3
"""Render the signed native diagnostic without inventing measurements or smoothing time."""

import argparse
import gzip
import json
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image, ImageDraw

from dexgym.tasks.direct.wholebody_s05.v1.rmb.schema import file_sha, write_json
from render_dcr009_guarded_diagnostic import DrawVideo, MUTED, VIRTUAL_R
from swept_live_guard import verified_robot


def poses(geometry):
    result = np.broadcast_to(np.eye(4), (2, 4, 4)).copy()
    result[:, :3, :3] = geometry.rotations
    result[:, :3, 3] = geometry.wrists
    return result


def render(args):
    receipt_path, start_path, ledger = (args.run / name for name in ("receipt.json", "start.json", "signed-ticks.jsonl.gz"))
    receipt, start = (json.loads(path.read_bytes()) for path in (receipt_path, start_path))
    if receipt["scope"] != "DIAGNOSTIC_ONLY" or receipt["formal_coverage_credit"]:
        raise ValueError("Expected an isolated Root 5 candidate")
    for path in (start_path, ledger):
        if receipt["artifact_sha256"][path.name] != file_sha(path):
            raise ValueError(f"Runtime bytes differ for {path}")
    identity = json.loads(args.model_receipt.read_bytes())["model_identity"]["signed"]
    if (file_sha(args.anchor) != receipt["asset_sha256"]["anchor"]
            or file_sha(args.model_receipt) != receipt["asset_sha256"]["model-receipt"]):
        raise ValueError("Video anchor or model receipt differs")
    robot = verified_robot(args.model, identity["xml_sha256"], identity)
    anchor = json.loads(args.anchor.read_bytes())
    locked = np.asarray(start["locked_transform"])
    view = DrawVideo(receipt["root"], anchor, locked, raw_human=True)
    virtual = np.eye(4)
    virtual[:3, :3] = VIRTUAL_R
    args.out.mkdir(exist_ok=False)
    video = args.out / "root05-native-full-body.mp4"
    size, fps = (1912, 628), 25
    ffmpeg = ["ffmpeg", "-nostdin", "-v", "error", "-n", "-f", "rawvideo", "-pix_fmt", "rgb24",
              "-s", f"{size[0]}x{size[1]}", "-r", str(fps), "-i", "-", "-an", "-threads", "2",
              "-c:v", "libx264", "-crf", "24", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(video)]
    plan_rows = receipt["window"]["plan_ticks"]
    count = frames = measured = 0
    first_image = None
    origin = receipt["window"]["hmb_cutoff_start_ns"]
    with gzip.open(ledger, "rt", encoding="utf-8") as stream, subprocess.Popen(ffmpeg, stdin=subprocess.PIPE) as pipe:
        for index, row in enumerate(map(json.loads, stream)):
            count = index + 1
            if index % 2:
                continue
            tick = row["tick_ns"]
            image = Image.new("RGB", size, "#f3f7fb")
            draw = ImageDraw.Draw(image)
            view.text(draw, (18, 16), "Root 5 · Native control and measured MuJoCo", "title")
            status, steps = row["status"], row["physical_substeps"]
            view.text(draw, (18, 53), f"{(tick - origin)/1e9:06.3f} s   {status}   {steps}/10 actual substeps"
                      f"   |   {receipt['start_rotation']}   |   DIAGNOSTIC ONLY", color=MUTED)
            for x, title, caption in [
                (18, "Recorded MANUS and Tracker", "Original human hand shape and wrist proxies"),
                (494, "Human functional intent", "Mapped wrist proxy and independent local hand shape"),
                (970, "Native Teleop nominal", "Signed FK of Marvin and Wuji proposal"),
                (1446, "MuJoCo measured", "Actual feedback available by the signed tick"),
            ]:
                view.panel(draw, x, title, caption)
            raw = virtual @ np.asarray(row["raw_tracker"]) if row["raw_tracker"] is not None else None
            view.wrist_panel(draw, 18, raw, view.source_center)
            view.local_hands(draw, 18, row["raw_manus_local"])
            registered = row["registered_wrist"]
            view.wrist_panel(draw, 494, None if registered is None else locked @ np.asarray(registered),
                             view.world_center)
            hands = row["human_functional_intent"]
            view.local_hands(draw, 494, [hands.get(side, {}).get("rotated_raw_landmarks_m")
                                         for side in ("left", "right")])
            nominal = row["native_nominal"]
            if nominal is not None and nominal["control_ns"] <= tick:
                geom = robot.geometry(np.asarray(nominal["q_nominal"], dtype=float))
                view.wrist_panel(draw, 970, poses(geom), view.world_center, robot_fingers=geom.landmarks)
            else:
                view.text(draw, (1196, 285), "NO CAUSAL NOMINAL", color=MUTED, anchor="mm")
            actual = row["observed_at_signed_tick"]
            if actual is not None:
                if actual["available_ns"] > tick:
                    raise ValueError("Future feedback in a video frame")
                geom = robot.geometry(np.asarray(actual["q_measured"], dtype=float))
                arms = [np.vstack(([robot.data.joint(name).xanchor.copy() for name in robot.names[s*7:(s+1)*7]],
                                   geom.wrists[s])) for s in range(2)]
                view.wrist_panel(draw, 1446, poses(geom), view.world_center, robot_fingers=geom.landmarks, arm=arms)
                view.text(draw, (1463, 490), f"Feedback age {(tick - actual['available_ns']) / 1e6:.3f} ms", "small", MUTED)
                measured += 1
            else:
                label = "NOT_EXECUTED" if not steps else "NO FEEDBACK AT SIGNED TICK"
                view.text(draw, (1672, 285), label, color="#963419", anchor="mm")
            view.text(draw, (18, 596), "Raw Tracker, mapped registered proxy and robot TCP use different reference points.",
                      "footer", MUTED)
            if not frames:
                first_image = image
            if actual is not None and measured == 1:
                image.save(args.out / "poster.png")
            pipe.stdin.write(image.tobytes())
            frames += 1
        pipe.stdin.close()
        if pipe.wait() or count != plan_rows:
            raise RuntimeError("Failed to render the complete original timeline")
    if not measured:
        first_image.save(args.out / "poster.png")
    write_json(args.out / "receipt.json", {"scope": "DIAGNOSTIC_ONLY", "frames": frames, "fps": fps,
               "measured_frames": measured, "plan_rows": count, "interpolated": False,
               "run_receipt_sha256": file_sha(receipt_path), "ledger_sha256": file_sha(ledger),
               "video_sha256": file_sha(video), "poster_sha256": file_sha(args.out / "poster.png")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("run", "anchor", "model", "model-receipt", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    render(parser.parse_args())
