"""Allow the current A run to reach 24000 before requesting its checkpointed exit."""

from datetime import datetime
import json
import os
from pathlib import Path
import signal
import sys
import time

def cmdline(pid):
    return (Path("/proc") / str(pid) / "cmdline").read_bytes().rstrip(b"\0").split(b"\0")

def latest_iteration(ledger):
    with ledger.open("rb") as handle:
        size = handle.seek(0, 2)
        handle.seek(max(0, size - 32000))
        payload = handle.read()
    lines = payload.splitlines()
    if not payload.endswith(b"\n"):
        lines = lines[:-1]
    return json.loads(lines[-1])["iteration"] if lines else None

def main():
    run, telemetry = map(Path, sys.argv[1:3])
    coordinators = set(map(os.fsencode, sys.argv[3:5]))
    boundary = 24000
    events = [json.loads(row) for row in telemetry.read_text().splitlines()]
    trainer = next(row["pid"] for row in reversed(events) if row["event"] == "started")
    argv = cmdline(trainer)
    assert b"dexgym.tasks.direct.bimanual_hoi_s0.supermimic.v1g_train" in argv
    assert argv[argv.index(b"--output")+1] == os.fsencode(run)
    assert argv[argv.index(b"--iterations")+1] == b"25000"
    ledger = run / "training_metrics.jsonl"
    while True:
        current = latest_iteration(ledger)
        if current is not None and current >= boundary:
            break
        if not (Path("/proc") / str(trainer)).exists():
            raise RuntimeError("Trainer exited before the requested 24000 boundary")
        time.sleep(.12)

    # The requested interval has actually completed. The formal checkpoint save
    # is part of this step. Leave the trainer's save handler and its guard alive.
    assert cmdline(trainer) == argv
    owners = []
    for process in Path("/proc").iterdir():
        if process.name.isdecimal():
            try:
                args = cmdline(int(process.name))
            except OSError:
                continue
            if len(args) > 3 and args[1] in coordinators and args[-1] == b"rewrite":
                owners.append(int(process.name))
    assert len(owners) == 2, owners
    print(json.dumps(dict(requested_boundary=boundary, reached_iteration=current,
                          exact=(current==boundary), time=datetime.now().astimezone().isoformat(),
                          trainer=trainer, obsolete_queue=owners)), flush=True)
    # Prevent the obsolete 25000 queue from launching B. SIGINT uses the
    # trainer's existing graceful finish handler, only after the 24000 row.
    for process in owners:
        os.kill(process,signal.SIGTERM)
    os.kill(trainer,signal.SIGINT)

if __name__ == "__main__":
    main()
