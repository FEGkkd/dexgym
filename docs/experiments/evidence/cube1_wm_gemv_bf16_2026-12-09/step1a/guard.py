"""Run one Cube1 experiment only on the idle dedicated GPU, yielding to other jobs."""
import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import os
import re
import signal
import subprocess
import time

def query(field):
    return list(csv.reader(subprocess.check_output(
        ["nvidia-smi", "-i", "0", field, "--format=csv,noheader,nounits"],
        encoding="utf-8", timeout=5).splitlines(), skipinitialspace=True))

def get_gpu(owned_group=None):
    (gpu,) = query("--query-gpu=memory.used,memory.free,utilization.gpu")
    used, free, utilization = map(int, gpu)
    foreign = []
    own_memory = 0
    for row in query("--query-compute-apps=pid,process_name,used_gpu_memory"):
        if not row or not row[0].isdigit():
            continue
        pid, command, megabytes = int(row[0]), row[1], int(row[2])
        try:
            group = os.getpgid(pid)
        except ProcessLookupError:
            continue
        if group == owned_group:
            own_memory += megabytes
        # SteamVR UI helpers are present even when the GPU is idle. Activity
        # and free-memory checks still apply before a benchmark can start.
        else:
            foreign.append({"pid": pid, "name": Path(command).name, "memory_mib": megabytes})
    return dict(used=used, free=free, utilization=utilization, foreign=foreign, own_memory_mib=own_memory)


WORKLOAD_ENTRY = re.compile(
    r"(?:^|[._/\-])(?:train(?:er|ing)?|eval(?:uate|uation)?|benchmark|"
    r"rollout|render(?:er|ing)?|robustness|teleop|mocap)(?:$|[._/\-])",
    re.IGNORECASE,
)
LAUNCHER = re.compile(r"(?:python(?:[0-9.]+)?|torchrun|accelerate|bash|sh|zsh)")


def workload_entry(argv):
    if not argv:
        return None
    executable = Path(os.fsdecode(argv[0]).partition(" --")[0]).name
    if executable.lower() in {"steamvr", "steamvr_room_setup", "vrserver", "vrmonitor", "vrcompositor", "vrwebhelper"}:
        return executable
    if WORKLOAD_ENTRY.search(executable):
        return executable
    if not LAUNCHER.fullmatch(executable):
        return None

    options = iter(os.fsdecode(argument) for argument in argv[1:] if argument)
    for argument in options:
        if argument in {"-c", "-lc"}:
            return None
        if argument in {"-W", "-X"}:
            next(options, None)
            continue
        if argument == "-m":
            entry = next(options, "")
            break
        if not argument.startswith("-"):
            entry = Path(argument).name
            if executable == "accelerate" and entry == "launch":
                continue
            break
    else:
        return None
    return entry if WORKLOAD_ENTRY.search(entry) else None


def foreign_benchmark_workers(owned_group):
    workers = []
    for process in Path("/proc").iterdir():
        if not process.name.isdecimal():
            continue
        try:
            pid = int(process.name)
            if os.getpgid(pid) == owned_group:
                continue
            argv = (process / "cmdline").read_bytes().split(bytes((0,)))
            entry = workload_entry(argv)
            if entry is not None:
                workers.append(dict(pid=pid, name=entry))
        except (OSError, ProcessLookupError):
            continue
    return workers


def latest_measured_iteration(path):
    if not path.is_file():
        return None
    with path.open("rb") as stream:
        size = stream.seek(0, os.SEEK_END)
        stream.seek(max(0, size - 65536))
        data = stream.read()
    rows = data.splitlines()
    if not data.endswith(bytes((10,))):
        rows = rows[:-1]
    for line in reversed(rows):
        try:
            row = json.loads(line)
        except (json.JSONDecodeError, UnicodeDecodeError):
            continue
        return row.get("iteration") if "wm_breakdown" in row else None
    return None

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--ledger", type=Path, required=True)
    parser.add_argument("--wait-seconds", type=int, default=2700)
    parser.add_argument("--free-mib", type=int, default=20000)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if len(args.command) < 2 or args.command[0] != "--":
        parser.error("pass the experiment after --")
    owned = None
    with args.log.open("a", encoding="utf-8") as log:
        def record(event, **fields):
            log.write(json.dumps(dict(event=event, utc=datetime.now(timezone.utc).isoformat(), **fields)) + "\n")
            log.flush()
        def terminate():
            if owned is not None and owned.poll() is None:
                os.killpg(owned.pid, signal.SIGTERM)
                try:
                    owned.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    os.killpg(owned.pid, signal.SIGKILL)
                    owned.wait()
        until = time.monotonic() + args.wait_seconds
        consecutive = 0
        previous = None
        try:
            while True:
                gpu = get_gpu()
                load1 = os.getloadavg()[0]
                other = foreign_benchmark_workers(None)
                reason = (tuple(x["pid"] for x in gpu["foreign"]), gpu["free"] < args.free_mib,
                          gpu["utilization"] > 10, load1 >= 2.0, tuple(x["pid"] for x in other))
                if reason != previous:
                    record("preflight", cpu_load1=load1, foreign_cpu=other, **gpu)
                    previous = reason
                consecutive = consecutive + 1 if not any(reason) else 0
                if consecutive >= 3:
                    break
                if time.monotonic() >= until:
                    record("idle_wait_expired", **gpu)
                    return 75
                time.sleep(3)
            owned = subprocess.Popen(args.command[1:], start_new_session=True)
            record("started", pid=owned.pid, cpu_load1=load1, foreign_cpu=other, **gpu)
            peak = 0
            while owned.poll() is None:
                gpu = get_gpu(owned.pid)
                if gpu["own_memory_mib"] > peak:
                    peak = gpu["own_memory_mib"]
                    record("peak_updated", **gpu)
                other = foreign_benchmark_workers(owned.pid)
                load1 = os.getloadavg()[0]
                step = latest_measured_iteration(args.ledger)
                record("device_sample", cpu_load1=load1, foreign_cpu=other, iteration=step, **gpu)
                if gpu["foreign"] or other:
                    record("yield_foreign_workload", foreign_cpu=other, **gpu)
                    terminate()
                    return 75
                time.sleep(3)
            record("finished", exit_code=owned.returncode, peak_own_memory_mib=peak)
            return owned.returncode
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            record("gpu_guard_error", error=str(exc))
            terminate()
            return 75
        finally:
            terminate()

if __name__ == "__main__":
    raise SystemExit(main())
