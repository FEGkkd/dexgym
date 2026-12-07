"""Render the campaign's trial one from each physical backend alongside reference."""
from pathlib import Path
from hashlib import file_digest
import json
import math
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from dexgym.tasks.direct.bimanual_hoi_s0.ppo_render import MovieRenderer, ffmpeg_path
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.remote_online import open_scene

FONT = Path("/usr/share/fonts/truetype/dejavu")
PANEL = (488, 366)
SIZE = (1536, 620)


def sha(path):
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def render(run):
    root = run / "paused_review/evaluation"
    output = run / "paused_review/media"
    output.mkdir(exist_ok=True)
    result = json.loads((root / "evaluation.json").read_text())
    if result["status"] != "COMPLETE" or any(len(rows) != 5 for rows in result["nominal"].values()):
        raise ValueError("The selected Actor requires five archived trials per backend")
    actor = run / "learner" / result["actor"]["file"]
    if sha(actor) != result["actor"]["sha256"]:
        raise ValueError("Actor archive checksum changed")
    _, model, reference, _ = open_scene(run / "input/reference.npz", run / "input/rsi_qualification.json")
    if reference.sha256 != result["reference_sha256"] or result["gravity_g"] != 1.:
        raise ValueError("Final reference or gravity differs from the evaluated contract")

    ref = dict(actual_finger_q=reference.q_ref, actual_wrist_pose=reference.wrist_pose_ref,
               actual_object_pose=reference.object_pose_ref)
    cases = [("Reference", "Kinematic target", "#b6c9f5", ref, None)]
    traced = {}
    for side, title, accent in (("native", "Native MuJoCo", "#85dfcf"), ("warp", "MuJoCo Warp", "#8cc9ff")):
        trial = result["nominal"][side][0]
        source = root / trial["trace_file"]
        if trial["trial"] != 1 or trial["start_frame"] or trial["mid_episode_resets"] or sha(source) != trial["trace_sha256"]:
            raise ValueError(f"Unverified {side} comparison trace")
        with np.load(source, allow_pickle=False) as source_npz:
            trace = {field: source_npz[field] for field in
                     ("frame_index", "actual_finger_q", "actual_wrist_pose", "actual_object_pose",
                      "position_mm", "rotation_deg")}
        if not np.array_equal(trace["frame_index"], np.arange(trial["observed_control_intervals"] + 1)):
            raise ValueError(f"{side} recorded frames are not continuous")
        cases.append((title, "Recorded physics, 1g", accent, trace, trial))
        traced[side] = {"file": source.name, "sha256": trial["trace_sha256"], "trial": 1,
                        "controls": trial["observed_control_intervals"]}
    last = min(reference.control_intervals, max(item["controls"] for item in traced.values()) + 5)
    slow = last <= 75
    fps = 30 if slow else 25
    views = (("Oblique", 132., -15.), ("Side", 226., -18.)) if slow else (("Oblique", 132., -15.),)
    indices = list(range(0, last + 1, 1 if slow else 2))
    if indices[-1] != last:
        indices.append(last)
    data = np.concatenate([case[3]["actual_object_pose"][:last + 1, :3] for case in cases], axis=0)
    center = .5 * (data.max(0) + data.min(0))
    center[:2] = .6 * center[:2] + .4 * reference.wrist_pose_ref[0, :, :2].mean(axis=0)
    movie = MovieRenderer(model, center)
    movie.camera.distance = max(.54, float(np.ptp(data, axis=0).max()) * 1.65)
    head = ImageFont.truetype(str(FONT / "DejaVuSans-Bold.ttf"), 29)
    title_font = ImageFont.truetype(str(FONT / "DejaVuSans-Bold.ttf"), 22)
    caption = ImageFont.truetype(str(FONT / "DejaVuSans.ttf"), 17)
    destination = output / "v1g_wrist25_best_1g.mp4"
    cli = [ffmpeg_path(), "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{SIZE[0]}x{SIZE[1]}", "-framerate", str(fps), "-i", "-", "-an", "-c:v", "libx264",
           "-threads", "2", "-preset", "fast", "-crf", "19", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
           str(destination)]
    frame_count = 0
    try:
        with subprocess.Popen(cli, stdin=subprocess.PIPE) as proc:
            for view, azimuth, elevation in views:
                movie.camera.azimuth, movie.camera.elevation = azimuth, elevation
                cache = {}
                for frame in indices:
                    canvas = Image.new("RGB", SIZE, "#101928")
                    draw = ImageDraw.Draw(canvas)
                    draw.text((18, 12), f"V1-G  /  Selected checkpoint {result['selected_iteration']:,}",
                              font=head, fill="#f6f8fc")
                    draw.text((18, 56), "Remote Controller  |  " + ("5x slow motion" if slow else "Real time"),
                              font=caption, fill="#bdc9db")
                    draw.text((1518, 16), f"t = {frame / 50:.2f} s", anchor="ra", font=head, fill="#f6f8fc")
                    draw.text((1518, 57), f"{view} view", anchor="ra", font=caption, fill="#bdc9db")
                    for panel, (title, subtitle, accent, trace, trial) in enumerate(cases):
                        x = 18 + panel * 506
                        stop = trial["observed_control_intervals"] if trial is not None else last
                        row = min(frame, stop)
                        ended = trial is not None and frame >= stop and not trial["complete"]
                        shade = "#ff9f78" if ended else accent
                        status = f"Target frame {frame:04d} / {reference.control_intervals}"
                        if trial is not None and ended:
                            reason = "Object dropped" if trial["unexpected_drops"] else "Episode ended"
                            status = f"{reason} at {stop/50:.2f} s  |  Final pose held"
                        elif trial is not None:
                            status = f"Object error  {trace['position_mm'][row]:.0f} mm / {trace['rotation_deg'][row]:.0f} deg"
                        draw.rectangle((x, 91, x + PANEL[0] - 1, 570), fill="#1a283c")
                        draw.rectangle((x, 91, x + PANEL[0] - 1, 93), fill=shade)
                        draw.text((x + 12, 100), title, font=title_font, fill="#f6f8fc")
                        draw.text((x + 12, 131), subtitle, font=caption, fill="#b6c3d7")
                        if panel not in cache or cache[panel][0] != row:
                            rgb = Image.fromarray(movie.draw(trace, row)).resize(PANEL, Image.Resampling.LANCZOS)
                            cache[panel] = row, rgb
                        canvas.paste(cache[panel][1], (x, 160))
                        draw.text((x + 12, 537), status, font=caption, fill=shade if ended else "#dce7fa")
                    draw.text((18, 591), "Trial 1 per backend  |  Same frozen Actor at frame zero",
                              font=caption, fill="#b6c3d7")
                    if frame == last and view == "Oblique":
                        canvas.save(output / "v1g_wrist25_best_preview.png")
                    repeats = (3 if slow else 1) + (fps if frame == last else fps // 3 if frame == 0 else 0)
                    pixels = canvas.tobytes()
                    for _ in range(repeats):
                        proc.stdin.write(pixels)
                    frame_count += repeats
            proc.stdin.close()
            if proc.wait():
                raise RuntimeError("FFmpeg failed to encode comparison")
    finally:
        movie.close()
    manifest = dict(selected_iteration=result["selected_iteration"], actor=result["actor"],
                    final_physical_evaluation=result["nominal_totals"], reference_sha256=reference.sha256,
                    traces=traced, video=destination.name, sha256=sha(destination), fps=fps,
                    preview="v1g_wrist25_best_preview.png", frames=frame_count, duration_s=frame_count / fps)
    (output / "video_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print("CAMPAIGN_VIDEO", frame_count, destination.stat().st_size, flush=True)


if __name__ == "__main__":
    render(Path(sys.argv[1]))
