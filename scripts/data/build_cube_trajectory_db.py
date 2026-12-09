"""Build the cube trajectory database from the in-hand-trimmed v3 library.

Rules (2026-12-09, chris):
  * drop segments shorter than MIN_S;
  * keep segments of MIN_S..MAX_S seconds unchanged;
  * split longer segments into N = ceil(T / MAX_S) chunks of nearly equal length (each lands in ~10-20 s).
    Each equal-split point moves by at most SNAP_S to the calmest nearby frame (lowest smoothed object
    plus wrist translation speed), so cuts fall in low-motion moments.

The source folder is read only; the new folder must not exist. Chunks are disjoint [begin, end) frame
ranges of their source segment, and the manifest records source id and range for each.
Writes manifest.json (same schema fields as v3, schema_version = DB_SCHEMA), the trimmed npz files and
a pin file for dexgym's Cube1 reader.
"""

import argparse
import hashlib
import json
import math
import shutil
from pathlib import Path

import numpy as np

FPS = 50
MIN_S = 5.0
MAX_S = 20.0
SNAP_S = 1.0
DB_SCHEMA = "cube_db_20261209"


def smooth(x, window=11):
    pad = window // 2
    return np.convolve(np.pad(x, (pad, pad), mode="edge"), np.ones(window) / window, mode="valid")


def motion(robot):
    obj = robot["object_pose_ref"][:, :3]
    wrist = robot["wrist_pose_ref"][:, :, :3]
    speed = np.linalg.norm(np.diff(obj, axis=0), axis=1) + np.linalg.norm(np.diff(wrist, axis=0), axis=-1).sum(-1)
    return smooth(np.r_[speed, speed[-1]] * FPS * 1000)


def cut_points(robot):
    n = len(robot["object_pose_ref"])
    pieces = math.ceil(n / (MAX_S * FPS))
    if pieces == 1:
        return [0, n]
    calm = motion(robot)
    snap = int(SNAP_S * FPS)
    cuts = [0]
    for k in range(1, pieces):
        target = round(k * n / pieces)
        longest = int(MAX_S * FPS)  # keep this chunk and the ones still to come within MAX_S
        lo = max(target - snap, cuts[-1] + 1, n - (pieces - k) * longest)
        hi = min(target + snap, n - 1, cuts[-1] + longest)
        cuts.append(lo + int(np.argmin(calm[lo:hi + 1])))
    return cuts + [n]


def slice_npz(src, dst, begin, end, n):
    out = {}
    for name, value in np.load(src, allow_pickle=False).items():
        if value.ndim and value.shape[0] == n:
            out[name] = value[begin:end]
        elif value.ndim and value.shape[0] == n - 1:
            out[name] = value[begin:end - 1]
        else:
            out[name] = value
    # Each chunk is a clip of its own: frame ids and clip-relative times restart at zero.
    # The v3 frame index of every sample is kept as v3_frame_ids.
    out["v3_frame_ids"] = out["frame_ids"].copy()
    out["frame_ids"] = np.arange(end - begin, dtype=out["frame_ids"].dtype)
    for name in ("timestamps", "clip_timestamps_sec"):
        if name in out and out[name].dtype.kind == "f":
            out[name] = out[name] - out[name][0]
    np.savez_compressed(dst, **out)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", type=Path, help="in-hand-trimmed v3 library")
    parser.add_argument("output", type=Path)
    parser.add_argument("--pins", type=Path, required=True, help="pin JSON for dexgym's reader")
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit(f"{args.output} exists; refusing to overwrite")
    manifest = json.loads((args.source / "manifest.json").read_text())
    args.output.mkdir(parents=True)
    shutil.copytree(args.source / "assets", args.output / "assets")
    clips, dropped = [], []
    for clip in manifest["clips"]:
        robot = np.load(args.source / clip["robot_npz"])
        n = len(robot["object_pose_ref"])
        if n < MIN_S * FPS:
            dropped.append(dict(id=clip["id"], frames=n, duration_s=n / FPS))
            continue
        cuts = cut_points(robot)
        for index, (begin, end) in enumerate(zip(cuts[:-1], cuts[1:])):
            source_ids = robot["source_frame_ids"][begin:end]
            take = clip["take"]
            name = f"{int(source_ids[0]):06d}_{int(source_ids[-1]):06d}"
            folder = Path("trajectories") / clip["collection"] / take / name
            (args.output / folder).mkdir(parents=True)
            robot_path, human_path = folder / "robot_reference_50hz.npz", folder / "human_motion_50hz.npz"
            slice_npz(args.source / clip["robot_npz"], args.output / robot_path, begin, end, n)
            slice_npz(args.source / clip["human_npz"], args.output / human_path, begin, end, n)
            stamps = np.load(args.output / robot_path)["timestamps_ns"]
            trim = clip.get("in_hand_trim", {})
            clips.append(dict(
                id=f"{take}/{name}", take=take, clip=name, collection=clip["collection"],
                frames=end - begin, duration_s=round((end - begin) / FPS, 2),
                first_source_frame=int(source_ids[0]), last_source_frame=int(source_ids[-1]),
                first_time_ns=int(stamps[0]), last_time_ns=int(stamps[-1]),
                human_npz=str(human_path), robot_npz=str(robot_path),
                human_sha256=sha256(args.output / human_path), robot_sha256=sha256(args.output / robot_path),
                source_segment=dict(id=clip["id"], chunk=index, chunks=len(cuts) - 1, begin=begin, end=end,
                                    trimmed_frames=n, v3_offset=trim.get("begin", 0),
                                    v3_begin=trim.get("begin", 0) + begin, v3_end=trim.get("begin", 0) + end,
                                    v3_frames=trim.get("original_frames", n)),
                source_videos_in=clip.get("source_videos_in"),
            ))
    out = {key: value for key, value in manifest.items() if key not in ("clips", "in_hand_trim")}
    out.update(schema_version=DB_SCHEMA, clips=clips, clip_count=len(clips),
               frame_count=sum(c["frames"] for c in clips), previous_library=str(args.source),
               dropped_segments=dropped,
               rules=dict(min_s=MIN_S, max_s=MAX_S, split="N = ceil(T / max_s) near-equal chunks",
                          snap_s=SNAP_S, snap_signal="smoothed object + both wrist translation speed"),
               in_hand_trim=manifest.get("in_hand_trim"))
    (args.output / "manifest.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    args.pins.write_text(json.dumps(dict(schema_version=DB_SCHEMA, library=str(args.output.resolve()),
                                         clips={c["id"]: [c["robot_sha256"], c["human_sha256"], c["frames"]]
                                                for c in clips}), indent=1) + "\n")
    print(json.dumps(dict(clips=len(clips), frames=out["frame_count"], dropped=dropped)))


if __name__ == "__main__":
    main()
