"""Publish observed PID health, logs and checkpoint files for the loopback V1 panel."""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time

from server import CampaignReader, linux_process


def now():
    return datetime.now(timezone.utc).isoformat()


def tail(log, size=12_000):
    try:
        with log.open("rb") as f:
            offset = max(0, f.seek(0, os.SEEK_END) - size)
            f.seek(offset)
            text = f.read(size).decode("utf-8", "replace")
            if offset:
                text = text.partition("\n")[2]
            return "\n".join(text.splitlines()[-22:])
    except OSError:
        return ""


def persist(file, content):
    temp = file.with_name(f"{file.name}.{os.getpid()}.tmp")
    temp.write_text(json.dumps(content, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(file)


def follow(args):
    started = Path(f"/proc/{args.pid}/stat").read_text().rsplit(")", 1)[1].split()[19]
    reader = CampaignReader(args.root)
    status_file = args.root / "dashboard" / "status.json"
    label = "4096 环境与学习器预检" if not args.training else "SuperMimic 仿真训练"
    message = "正在用真实环境测量 Replay、显存和网络更新。" if not args.training else "正在读取实际 SuperMimic 运行结果。"
    while True:
        identity = linux_process(args.pid, started)
        is_live = identity == "OBSERVED"
        stamp = time.time()
        status, _ = reader.read("status", stamp)
        previous = status.get("active_run", {}).get("pid")
        if previous not in (None, args.pid):
            previous_ticks = status.get("active_run", {}).get("pid_start_ticks")
            if linux_process(previous, previous_ticks) == "OBSERVED":
                return
        metrics, _ = reader.read("training", stamp)
        collection, _ = reader.read("collection", stamp)
        try:
            resolved = json.loads((args.run_dir / "resolved_config.json").read_bytes())
        except (OSError, ValueError):
            resolved = {}
        current_horizon = resolved.get("stage_policy", {}).get("actor_imagination_horizon")
        current_label = f"{label} · Actor {current_horizon} 步想象" if current_horizon else label
        checkpoints = [p.name for p in args.run_dir.glob("model_*.pt") if p.is_file()]
        ordered = sorted((int(p.removeprefix("model_").removesuffix(".pt")), p)
                         for p in checkpoints if p.removeprefix("model_").removesuffix(".pt").isdigit())
        checkpoint_state = {"最新": ordered[-1][1]} if ordered else {}
        if "model_best.pt" in checkpoints:
            checkpoint_state["最佳 Validation"] = "model_best.pt"
        if "model_final.pt" in checkpoints:
            checkpoint_state["最终"] = "model_final.pt"
        checkpoint_update = ordered[-1][0] if ordered else 0
        last_step = metrics[-1].get("learner_iteration", 0) if metrics else 0
        if collection.get("pid") == args.pid and resolved.get("pid") == args.pid:
            last_step = max(last_step, collection.get("outer_iteration_in_progress", 1) - 1)
        status.update(phase_index=4 if args.training else 3, phase_label=current_label,
                      message=message if is_live else current_label + "进程已退出。结果以落盘证据为准。",
                      live_envs=args.envs if is_live else None,
                      iteration=max(last_step, checkpoint_update) if args.training else 0,
                      training_started=args.training, log_tail=tail(args.log), checkpoints=checkpoint_state)
        status["active_run"] = {
            "run_id": args.run_dir.name, "pid": args.pid, "pid_start_ticks": started, "heartbeat_at": now(),
            "process_state": ("TRAINING" if args.training else "PREFLIGHT") if is_live else identity,
        }
        persist(status_file, status)
        if not is_live:
            return
        time.sleep(4)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--pid", type=int, required=True)
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--envs", type=int, required=True)
    parser.add_argument("--training", action="store_true")
    args = parser.parse_args()
    if not (args.log.resolve().is_relative_to(args.root.resolve())
            and args.run_dir.resolve().is_relative_to(args.root.resolve())):
        parser.error("Log and run directory must be inside the specific experiment")
    follow(args)


if __name__ == "__main__":
    main()
