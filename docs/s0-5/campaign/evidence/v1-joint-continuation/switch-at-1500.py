"""Switch the authorized S0-5 run from eight to sixteen steps at an atomic checkpoint."""

import argparse
from datetime import datetime, timezone
import fcntl
from hashlib import file_digest
import json
import os
from pathlib import Path
import select
import shutil
import signal
import subprocess
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    out = root / "train-v1-joint-3mm"
    progress = root / "joint-horizon-16-handoff.json"
    checkpoint = out / "model_1500.pt"
    config = out / "resolved_config.json"
    prior = out / "resolved_config_h08.json"
    launch = root / "dexgym-joint-16/docs/s0-5/campaign/evidence/v1-joint-continuation/launch-joint-continuation.sh"
    subprocess.run(["bash", "-n", launch], check=True)
    with (root / "joint-horizon-16-handoff.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        pid = int((root / "joint-training.pid").read_text())
        resolved = json.loads(config.read_bytes())
        if (resolved["pid"] != pid or resolved["supermimic"]["horizon"] != 8
                or resolved["num_envs"] != 4096 or not resolved["stage_policy"]["legacy_1101_contact_profile_migration"]
                or prior.exists() or progress.exists() or checkpoint.exists()):
            raise RuntimeError("Expected an active eight-step successor of the signed 1101 checkpoint")
        process = os.pidfd_open(pid)
        poller = select.poll()
        poller.register(process, select.POLLIN)
        record = {"old_training_pid": pid, "switch_at_completed_iteration": 1500,
                  "old_horizon": 8, "new_horizon": 16, "max_iterations": 8000}

        def write(stage, **fields):
            record.update(status=stage, recorded_at=datetime.now(timezone.utc).isoformat(), **fields)
            temporary = progress.with_suffix(".tmp")
            temporary.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
            temporary.replace(progress)

        write("WAITING_FOR_ATOMIC_CHECKPOINT")
        while not checkpoint.is_file():
            if poller.poll(50):
                write("ORIGINAL_PROCESS_EXITED_BEFORE_CHECKPOINT")
                raise RuntimeError("The eight-step process exited before saving iteration 1500")
        if not poller.poll(0):
            signal.pidfd_send_signal(process, signal.SIGTERM)
        if not poller.poll(30_000):
            write("ORIGINAL_PROCESS_DID_NOT_EXIT")
            raise RuntimeError("The original process did not stop after publishing its checkpoint")
        os.close(process)
        # Wait for the original launcher to release the single-run lock.
        subprocess.run(["flock", "-w", "30", str(root / "joint-training.lock"), "true"], check=True)
        shutil.copyfile(config, prior)
        with checkpoint.open("rb") as stream:
            digest = file_digest(stream, "sha256").hexdigest()
        with (root / "joint-launch-16.log").open("a") as log:
            next_launch = subprocess.Popen(["bash", launch, root, checkpoint, "16"], stdin=subprocess.DEVNULL,
                                           stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        write("SIXTEEN_STEP_LAUNCH_DISPATCHED", checkpoint=str(checkpoint), checkpoint_sha256=digest,
              new_launcher_pid=next_launch.pid)


if __name__ == "__main__":
    main()
