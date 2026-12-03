"""Read-only local panel for a V1-D Baseline-3000 run, reached via SSH forwarding."""

import argparse
import csv
import gzip
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
from statistics import median
from urllib.parse import urlsplit

CURVES = (
    "update", "object_position_m", "object_rotation_rad", "object_linear_velocity_error",
    "object_angular_velocity_error", "object_reward_contribution", "hand_reward_contribution",
    "episode_length", "episode_drop_fraction", "learning_rate", "diagnostic_kl",
    "diagnostic_clip_fraction", "entropy", "value", "value_loss", "max_object_penetration_m",
    "peak_contact_force_n", "command_infeasible", "action_saturated",
)


def read_json(path, default):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return default


def training_rows(path):
    if not path.is_file():
        return []
    data = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            data.append(json.loads(line))
        except json.JSONDecodeError:
            # The writer can be midway through appending the newest row.
            continue
    return data


def sample(rows, limit=540):
    if len(rows) <= limit:
        return rows
    return [rows[round(i * (len(rows) - 1) / (limit - 1))] for i in range(limit)]


def gpu_row(path):
    if not path.is_file():
        return None
    with path.open(encoding="utf-8") as handle:
        if handle.seek(0, 2) > 8_192:
            handle.seek(handle.tell() - 8_192)
            handle.readline()
        else:
            handle.seek(0)
        for row in reversed(list(csv.reader(handle))):
            if len(row) == 6:
                try:
                    return dict(time=row[0], name=row[1].strip(), total_mib=int(row[2]), used_mib=int(row[3]),
                                free_mib=int(row[4]), utilization_pct=int(row[5]))
                except ValueError:
                    continue
    return None


def evaluation_video(root, update):
    evaluations = root / "evaluation"
    filename = "reference_zero_ppo_sync.mp4"
    cube1 = evaluations / f"update_{update:05d}" / "video" / filename
    if cube1.is_file():
        return cube1
    return evaluations / f"update_{update:04d}" / "full" / "videos" / filename


def state(root):
    source = root / "training" / "training_metrics.jsonl"
    rows = training_rows(source)
    status = read_json(root / "status.json", {"phase": "preflight", "update": 0, "horizon": 50})
    latest = rows[-1] if rows else {}
    history = [{key: row[key] for key in CURVES if key in row} for row in sample(rows)]
    recent = [{key: row[key] for key in CURVES if key in row} for row in rows[-180:]]
    speed = median(row["transitions_s"] for row in rows[-20:]) if rows else None
    evals = read_json(root / "evaluations.json", [])
    for row in evals:
        update = row["update"]
        if evaluation_video(root, update).is_file():
            row["video"] = f"/video/{update}"
    save_dir = root / "training"
    saved = [int(file.stem.split("_")[-1]) for file in sorted(save_dir.glob("update_*.pt"))]
    manifest = read_json(root / "manifest.json", {})
    target = status.get("target_updates", manifest.get("target_updates", 3000))
    if (save_dir / "latest.pt").is_file() and latest.get("update") == target:
        saved.append(target)
    file_key = root / ("training_gpu.csv" if (root / "training_gpu.csv").is_file() else "preflight_gpu.csv")
    downloads = {
        "metrics": source.is_file(), "gpu": file_key.is_file(),
        "evaluations": (root / "evaluations.json").is_file(),
        "preflight": (root / "preflight.json").is_file(),
        "runner": (root / "runner.log").is_file(),
    }
    return dict(
        status=status, manifest=manifest, latest=latest,
        history=history, recent=recent, evaluations=evals, best=read_json(root / "best.json", {}),
        last_sample_epoch=source.stat().st_mtime if rows else None,
        gpu=gpu_row(file_key), saved=saved, downloads=downloads,
        preflight=read_json(root / "preflight.json", {}), speed=speed,
    )


class Panel(BaseHTTPRequestHandler):
    def log_message(self, *_args):
        return

    def response(self, code, mime, content, **headers):
        self.send_response(code)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        for key, value in headers.items():
            self.send_header(key.replace("_", "-"), value)
        self.end_headers()
        self.wfile.write(content)

    def file(self, path, mime, *, download=False):
        if not path.is_file():
            self.send_error(404)
            return
        content = path.read_bytes()
        requested = re.fullmatch(r"bytes=(\d+)-(\d*)", self.headers.get("Range", ""))
        if mime == "video/mp4":
            if requested:
                first = int(requested[1])
                last = min(int(requested[2] or len(content) - 1), len(content) - 1)
                if not 0 <= first <= last:
                    self.send_error(416)
                    return
                self.response(206, mime, content[first:last + 1], Accept_Ranges="bytes",
                              Content_Range=f"bytes {first}-{last}/{len(content)}")
            else:
                self.response(200, mime, content, Accept_Ranges="bytes")
        else:
            headers = {"Content_Disposition": f'attachment; filename="{path.name}"'} if download else {}
            self.response(200, mime, content, **headers)

    def do_GET(self):
        root = self.server.run_root
        url = urlsplit(self.path).path
        if url == "/":
            self.file(Path(__file__).with_name("baseline_panel.html"), "text/html; charset=utf-8")
        elif url == "/api/live":
            payload = json.dumps(state(root), allow_nan=False, separators=(",", ":")).encode("utf-8")
            headers = {"Vary": "Accept-Encoding"}
            accepted = self.headers.get("Accept-Encoding", "").split(",")
            if any(encoding.strip().lower() == "gzip" for encoding in accepted):
                payload = gzip.compress(payload, compresslevel=3)
                headers["Content_Encoding"] = "gzip"
            self.response(200, "application/json; charset=utf-8", payload, **headers)
        elif match := re.fullmatch(r"/video/([0-9]{1,5})", url):
            self.file(evaluation_video(root, int(match[1])), "video/mp4")
        else:
            file = {
                "/log/metrics": root / "training/training_metrics.jsonl",
                "/log/evaluations": root / "evaluations.json", "/log/preflight": root / "preflight.json",
                "/log/gpu": next((p for p in (root / "training_gpu.csv", root / "preflight_gpu.csv")
                                  if p.is_file()), root / "training_gpu.csv"),
                "/log/runner": root / "runner.log",
            }.get(url)
            if file is not None:
                self.file(file, "text/plain; charset=utf-8", download=True)
            else:
                self.send_error(404)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--port", type=int, default=17649)
    args = parser.parse_args()
    with ThreadingHTTPServer(("127.0.0.1", args.port), Panel) as server:
        server.run_root = args.run.resolve()
        print(f"Baseline panel on 127.0.0.1:{args.port}", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
