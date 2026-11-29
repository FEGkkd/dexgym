#!/usr/bin/env python3
"""Render any causal RMB root on the signed MuJoCo mesh from saved samples."""

import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from dexgym.tasks.direct.wholebody_s05.v1.rmb.schema import TICK_NS, file_sha, write_json
from render_direct_rmb_candidate import saved_rows
from swept_live_guard import SIGNED_SHA, verified_robot


REFERENCE_FIELDS = ("tick_ns", "q_nominal", "nominal_valid")
PHYSICAL_FIELDS = ("tick_ns", "reason", "q_substep", "substep_observed", "reset_boundary",
                   "clearance_substep_m", "penetration_substep_m")
HEADER, FOOTER, GAP = 86, 92, 12
CAMERA = "home_front_top"
INK, MUTED, GOOD, STOP = "#1a354b", "#486276", "#116453", "#9b3d32"


def paired_rows(path, manifest, fields, reference):
    for name in ("root", "split", "signed_model_sha256", "planned_ticks"):
        if manifest[name] != reference[name]:
            raise ValueError(f"Source identity differs in {name}: {path}")
    for name in ("key", "path", "rows", "source_manifest_sha256"):
        if [part[name] for part in manifest["partitions"]] != [part[name] for part in reference["partitions"]]:
            raise ValueError(f"Source partition identity differs in {name}: {path}")
    return saved_rows(path, manifest, fields)


class ObservedRun:
    def __init__(self, path, manifest, reference, ticks):
        if manifest["formal_coverage_credit"] or manifest["hardware_authority"]:
            raise ValueError(f"Expected a diagnostic replay: {path}")
        self.rows = paired_rows(path, manifest, PHYSICAL_FIELDS, reference)
        if not np.array_equal(self.rows["tick_ns"], ticks):
            raise ValueError(f"Physical and reference clocks differ: {path}")
        ids = {code: name for name, code in manifest["reason_ids"].items()}
        self.reasons = [ids[int(value)] for value in self.rows["reason"]]
        if dict(Counter(self.reasons)) != manifest["reason_counts"]:
            raise ValueError(f"Physical reasons differ from their manifest: {path}")
        self.has_sample = self.rows["substep_observed"].any(axis=1)

    def at(self, i):
        steps = np.flatnonzero(self.rows["substep_observed"][i])
        state = {"reason": self.reasons[i], "reset": bool(self.rows["reset_boundary"][i]),
                 "observed_substeps": len(steps), "last_substep": None, "clearance_mm": None,
                 "penetration_mm": None}
        if not len(steps):
            return None, state
        last = int(steps[-1])
        gap = None if state["reason"] == "FEEDBACK_INVALID" else float(self.rows["clearance_substep_m"][i, last])*1000
        state.update(last_substep=last + 1, clearance_mm=gap,
                     penetration_mm=float(self.rows["penetration_substep_m"][i, last])*1000)
        return self.rows["q_substep"][i, last], state


def frame_rows(buckets, current, baseline, stride):
    """Choose one shared row per video frame, preferring observed stops."""
    for first in range(0, int(buckets[-1]) + 1, stride):
        start, end = np.searchsorted(buckets, [first, first + stride])
        if start == end:
            yield first, None
            continue

        def priority(i):
            now = current.reasons[i]
            old = baseline.reasons[i] if baseline is not None else now
            contact = now == "ACTUAL_CONTACT" or old == "ACTUAL_CONTACT"
            physical_stop = (current.has_sample[i] and now != "COMPLETE") or (
                baseline is not None and baseline.has_sample[i] and old != "COMPLETE")
            return contact, physical_stop, now != old, bool(current.has_sample[i])

        yield first, max(range(start, end), key=priority)


def physical_panel(run, i, label):
    if i is None:
        return label, None, "No recorded row", "", MUTED, None
    q, state = run.at(i)
    steps = run.rows["substep_observed"].shape[1]
    reset = " · simulation reset" if state["reset"] else ""
    details = f"{state['observed_substeps']}/{steps} observed substeps{reset}"
    if q is not None:
        details += "\nRecorded gap unavailable" if state["clearance_mm"] is None else f"\nRecorded gap {state['clearance_mm']:.3f} mm"
        if state["penetration_mm"] > 0:
            details += f" · depth {state['penetration_mm']:.3f} mm"
    color = GOOD if state["reason"] == "COMPLETE" else STOP
    return label, q, state["reason"], details, color, state


def target_panel(bank, i, label):
    nominal = i is not None and bool(bank["nominal_valid"][i])
    return (label, bank["q_nominal"][i] if nominal else None, "AVAILABLE" if nominal else "No valid target",
            "Signed-model forward kinematics", MUTED, None)


def render(args):
    reference, physical = [json.loads(path.read_bytes()) for path in (args.reference, args.physical)]
    ref_hash = file_sha(args.reference)
    if physical["candidate_manifest_sha256"] != ref_hash or reference["signed_model_sha256"] != SIGNED_SHA:
        raise ValueError("Physical replay must identify the supplied signed-model reference")
    bank = saved_rows(args.reference, reference, REFERENCE_FIELDS)
    ticks = bank["tick_ns"]
    if not len(ticks) or len(ticks) != reference["planned_ticks"] or np.any(np.diff(ticks) <= 0):
        raise ValueError("Reference clock must cover the ordered source denominator")
    tick_offsets = ticks - ticks[0]
    positions = (tick_offsets + TICK_NS//2) // TICK_NS
    if np.any(np.abs(tick_offsets - positions*TICK_NS) > 1_000) or np.any(np.diff(positions) <= 0):
        raise ValueError("Reference clock does not fit the signed 50 Hz timeline")
    current = ObservedRun(args.physical, physical, reference, ticks)
    baseline = old_bank = old_ref_hash = None
    if args.baseline_physical is not None:
        previous = json.loads(args.baseline_physical.read_bytes())
        baseline = ObservedRun(args.baseline_physical, previous, reference, ticks)
    if args.baseline_reference is not None:
        old_ref_hash = file_sha(args.baseline_reference)
        old_ref = json.loads(args.baseline_reference.read_bytes())
        if previous["candidate_manifest_sha256"] != old_ref_hash or old_ref["joint_names"] != reference["joint_names"]:
            raise ValueError("Baseline replay must identify the supplied baseline reference and joint order")
        old_bank = paired_rows(args.baseline_reference, old_ref, REFERENCE_FIELDS, reference)
        if not np.array_equal(old_bank["tick_ns"], ticks):
            raise ValueError("Baseline and candidate reference clocks differ")
    identity = json.loads(args.model_receipt.read_bytes())["model_identity"]["signed"]
    robot = verified_robot(args.model, SIGNED_SHA, identity)
    if tuple(reference["joint_names"]) != robot.names:
        raise ValueError("Candidate joint order differs from the signed model")
    model, data = robot.model, robot.data

    title, label, body = [ImageFont.load_default(size=size) for size in (27, 19, 15)]
    xsize, ysize = args.panel_width, args.panel_width * 3 // 4
    width = (xsize + GAP) * (2 + int(baseline is not None) + int(old_bank is not None)) + GAP
    height = HEADER + ysize + FOOTER
    stride = round(1e9 / TICK_NS / args.fps)
    args.out.mkdir(parents=True, exist_ok=False)
    video, trace, poster = [args.out / name for name in ("replay.mp4", "frames.jsonl", "poster.png")]
    encode = ["ffmpeg", "-nostdin", "-v", "error", "-n", "-f", "rawvideo", "-pix_fmt", "rgb24",
              "-s", f"{width}x{height}", "-r", str(args.fps), "-i", "-", "-an", "-threads", "2",
              "-c:v", "libx264", "-crf", "23", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(video)]
    statistics = Counter()
    first_image = None
    with (mujoco.Renderer(model, height=ysize, width=xsize) as renderer,
          subprocess.Popen(encode, stdin=subprocess.PIPE) as pipe, trace.open("w", encoding="utf-8") as frames):
        for position, i in frame_rows(positions, current, baseline, stride):
            page = Image.new("RGB", (width, height), "#edf3f7")
            draw = ImageDraw.Draw(page)
            draw.text((GAP, 8), f"{args.label or reference['root']}  ·  {args.variant}", font=title, fill=INK)
            elapsed = position*TICK_NS if i is None else int(tick_offsets[i])
            qualifier = "Source gap" if i is None else f"Source tick {i+1:,}/{len(ticks):,}"
            draw.text((GAP, 41), f"{elapsed*1e-9:06.2f} s  ·  {qualifier}  ·  {args.fps:g} fps  ·  Simulation diagnostic",
                      font=body, fill=MUTED)
            candidate_target = target_panel(bank, i, "Candidate joint target")
            panels = [candidate_target, physical_panel(current, i, "Candidate MuJoCo feedback")]
            baseline_state = None
            if baseline is not None:
                baseline_feedback = physical_panel(baseline, i, f"{args.baseline_label} MuJoCo feedback")
                baseline_state = baseline_feedback[-1]
                panels.insert(0, baseline_feedback)
            if old_bank is not None:
                panels.insert(0, target_panel(old_bank, i, f"{args.baseline_label} joint target"))
            for panel, (name, q, status, details, color, _) in enumerate(panels):
                x = GAP + panel*(xsize+GAP)
                draw.text((x, 62), name, font=label, fill=INK)
                if q is None:
                    draw.rectangle((x, HEADER, x+xsize-1, HEADER+ysize-1), fill="#dfe9f0")
                    draw.text((x+xsize//2, HEADER+ysize//2), status, font=label, fill=color, anchor="mm")
                else:
                    data.qpos[robot.q_indices] = q
                    mujoco.mj_forward(model, data)
                    renderer.update_scene(data, camera=CAMERA)
                    page.paste(Image.fromarray(renderer.render()), (x, HEADER))
                draw.text((x, HEADER+ysize+10), status, font=label, fill=color)
                draw.multiline_text((x, HEADER+ysize+34), details, font=body, fill=MUTED, spacing=2)
            draw.text((GAP, height-23), "Feedback shows the last observed substep of the displayed interval.",
                      font=body, fill=MUTED)
            current_state = panels[-1][-1]
            statistics["gap_frames"] += i is None
            statistics["candidate_feedback_frames"] += bool(current_state and current_state["observed_substeps"])
            statistics["baseline_feedback_frames"] += bool(baseline_state and baseline_state["observed_substeps"])
            record = {"frame": statistics["frames"], "position_ns": position*TICK_NS, "source_row": i,
                      "tick_ns": None if i is None else int(ticks[i]), "nominal": candidate_target[1] is not None,
                      "candidate_feedback": current_state, "baseline_feedback": baseline_state}
            frames.write(json.dumps(record, allow_nan=False) + "\n")
            if first_image is None:
                first_image = page
            if statistics["candidate_feedback_frames"] == 1 and not poster.exists():
                page.save(poster)
            pipe.stdin.write(page.tobytes())
            statistics["frames"] += 1
        pipe.stdin.close()
        if pipe.wait():
            raise RuntimeError("FFmpeg could not encode the replay")
    if not poster.exists():
        first_image.save(poster)
    write_json(args.out / "receipt.json", {"scope": "DIAGNOSTIC_ONLY", "root": reference["root"],
               "label": args.label, "variant": args.variant, "baseline_label": args.baseline_label,
               "fps": args.fps, "resolution": [width, height], "camera": CAMERA,
               "input_ticks": len(ticks), "source_duration_s": (int(positions[-1])+1)*TICK_NS*1e-9,
               "video_duration_s": statistics["frames"] / args.fps, "interpolated": False,
               "sample_selection": "One shared source row per video interval, preferring observed stops",
               "reference_manifest_sha256": ref_hash, "physical_manifest_sha256": file_sha(args.physical),
               "baseline_reference_manifest_sha256": old_ref_hash,
               "baseline_physical_manifest_sha256": None if baseline is None else file_sha(args.baseline_physical),
               "model_sha256": SIGNED_SHA, "video_sha256": file_sha(video), "frames_sha256": file_sha(trace),
               "poster_sha256": file_sha(poster), **statistics})
    print(reference["root"], statistics["frames"], str(video), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("reference", "physical", "model", "model-receipt", "out"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    parser.add_argument("--baseline-physical", type=Path)
    parser.add_argument("--baseline-reference", type=Path)
    parser.add_argument("--baseline-label", default="Baseline")
    parser.add_argument("--label", help="Display label, for example Root 05")
    parser.add_argument("--variant", default="Causal RMB replay")
    parser.add_argument("--fps", type=float, default=12.5, choices=(6.25, 12.5, 25, 50))
    parser.add_argument("--panel-width", type=int, default=512, choices=(384, 512))
    args = parser.parse_args()
    if args.baseline_reference is not None and args.baseline_physical is None:
        parser.error("--baseline-reference requires --baseline-physical")
    render(args)


if __name__ == "__main__":
    main()
