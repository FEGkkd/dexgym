"""Trim the pick-up and put-down transport at the ends of each v3 reference clip.

The source library is read only. A trimmed copy (same layout and manifest schema, without videos)
is written to a new folder together with a per-clip statistics report.

In-hand criterion (object pose only, world z is up):
  * transport(t) = smoothed object speed > SPEED_MM_S  or  |smoothed vertical speed| > VZ_MM_S
  * the leading transport run that starts within HEAD_S of frame 0 is the pick-up/lift; the clip
    starts after it once transport has stayed off for QUIET_FRAMES frames
  * the trailing transport run that reaches the last frame is the put-down; the clip ends
    where that run starts (a gap shorter than QUIET_FRAMES inside the run does not end it)
"""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np

SPEED_MM_S = 100.0
VZ_MM_S = 50.0
SPEED_WINDOW = 11      # 0.22 s
VZ_WINDOW = 25         # 0.5 s
QUIET_FRAMES = 10      # 0.2 s
HEAD_S = 3.0
FPS = 50


def smooth(x, window):
    pad = window // 2
    padded = np.pad(x, (pad, pad), mode="edge")
    return np.convolve(padded, np.ones(window) / window, mode="valid")


def transport_mask(object_pose):
    p = object_pose[:, :3] * 1000.0
    step = np.diff(p, axis=0) * FPS
    speed = smooth(np.r_[np.linalg.norm(step, axis=1), np.linalg.norm(step[-1])], SPEED_WINDOW)
    vz = smooth(np.r_[step[:, 2], step[-1, 2]], VZ_WINDOW)
    return (speed > SPEED_MM_S) | (np.abs(vz) > VZ_MM_S), speed, vz


def first_quiet_after(mask, start):
    run = 0
    for i in range(start, len(mask)):
        run = run + 1 if not mask[i] else 0
        if run >= QUIET_FRAMES:
            return i - QUIET_FRAMES + 1
    return len(mask)


def trim_bounds(object_pose):
    mask, speed, vz = transport_mask(object_pose)
    n = len(mask)
    head = int(HEAD_S * FPS)
    begin = 0
    onset = np.flatnonzero(mask[:head])
    if onset.size and onset[0] < 25:        # the lift starts within 0.5 s of the clip start
        begin = first_quiet_after(mask, onset[0])
    end = n
    if mask[-1]:
        i, quiet = n - 1, 0
        while i >= 0 and quiet < QUIET_FRAMES:
            quiet = quiet + 1 if not mask[i] else 0
            i -= 1
        end = i + QUIET_FRAMES + 1
    return begin, max(end, begin), dict(peak_head_speed=float(speed[:max(begin, 1)].max()),
                                        peak_tail_speed=float(speed[min(end, n - 1):].max()),
                                        tail_descent_mm=float((object_pose[min(end, n - 1), 2]
                                                               - object_pose[-1, 2]) * 1000))


def slice_npz(src, dst, begin, end, n):
    data = dict(np.load(src, allow_pickle=False))
    out = {}
    for name, value in data.items():
        if value.ndim and value.shape[0] == n:
            out[name] = value[begin:end]
        elif value.ndim and value.shape[0] == n - 1:     # interval quantities between frames
            out[name] = value[begin:end - 1]
        else:
            out[name] = value
    np.savez_compressed(dst, **out)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit(f"{args.output} exists; refusing to overwrite")
    manifest = json.loads((args.source / "manifest.json").read_text())
    args.output.mkdir(parents=True)
    shutil.copytree(args.source / "assets", args.output / "assets")
    clips, rows = [], []
    for clip in manifest["clips"]:
        robot = np.load(args.source / clip["robot_npz"])
        n = len(robot["object_pose_ref"])
        begin, end, info = trim_bounds(robot["object_pose_ref"])
        folder = args.output / Path(clip["robot_npz"]).parent
        folder.mkdir(parents=True)
        slice_npz(args.source / clip["robot_npz"], args.output / clip["robot_npz"], begin, end, n)
        slice_npz(args.source / clip["human_npz"], args.output / clip["human_npz"], begin, end, n)
        trimmed = np.load(args.output / clip["robot_npz"])
        source_ids = trimmed["source_frame_ids"]
        stamps = trimmed["timestamps_ns"]
        entry = {key: value for key, value in clip.items() if key not in ("videos", "quality")}
        entry.update(
            frames=end - begin, duration_s=round((end - begin) / FPS, 2),
            first_source_frame=int(source_ids[0]), last_source_frame=int(source_ids[-1]),
            first_time_ns=int(stamps[0]), last_time_ns=int(stamps[-1]),
            human_sha256=sha256(args.output / clip["human_npz"]),
            robot_sha256=sha256(args.output / clip["robot_npz"]),
            source_videos_in=str(args.source / Path(clip["robot_npz"]).parent / "videos"),
            in_hand_trim=dict(original_frames=n, begin=begin, end=end,
                              removed_head_frames=begin, removed_tail_frames=n - end, **info),
        )
        clips.append(entry)
        rows.append(entry)
    total = sum(row["frames"] for row in rows)
    out_manifest = dict(manifest, clips=clips, clip_count=len(clips), frame_count=total,
                        previous_library=str(args.source),
                        in_hand_trim=dict(speed_mm_s=SPEED_MM_S, vertical_speed_mm_s=VZ_MM_S,
                                          speed_window_frames=SPEED_WINDOW, vertical_window_frames=VZ_WINDOW,
                                          quiet_frames=QUIET_FRAMES, head_search_s=HEAD_S))
    (args.output / "manifest.json").write_text(json.dumps(out_manifest, indent=1, ensure_ascii=False))
    print(json.dumps([dict(id=r["id"], **r["in_hand_trim"], frames=r["frames"]) for r in rows]))


if __name__ == "__main__":
    main()
