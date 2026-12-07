"""Run the ordered V1-G study on Ubuntu and archive evidence after each gate."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import os
import shutil
import subprocess
import time

MODULE = "dexgym.tasks.direct.bimanual_hoi_s0.supermimic"
BRANCH = "refs/heads/feat/bimanual-hoi-s0"
REMOTE = "git@github.com:FEGkkd/dexgym.git"
VARIANTS = ("e1", "e2a", "e2b", "e2c")
EVIDENCE = Path("docs/bimanual_hoi_s0/v1g/next_steps/evidence")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def stamp():
    return datetime.now(timezone.utc).isoformat()


class Runner:
    def __init__(self, args):
        self.args = args
        self.root = args.run_root
        self.log = self.root / "logs"
        self.floor = self.root / "zero_residual/zero_residual_floor.json"
        self.status = self.root / "reports/current.json"
        self.source = ["--reference", str(args.reference), "--qualification", str(args.qualification)]
        self.log.mkdir(parents=True, exist_ok=True)
        self.env = os.environ.copy()
        self.env["OMP_NUM_THREADS"] = "1"
        self.git_env = {key: value for key, value in self.env.items()
                        if key.lower() not in {"http_proxy", "https_proxy", "all_proxy"}}
        self.git_env["GIT_SSH_COMMAND"] = "ssh -o BatchMode=yes -o ConnectTimeout=10"

    def state(self, stage, status, **details):
        row = dict(stage=stage, status=status, time_utc=stamp(), **details)
        write(self.status, row)
        print(json.dumps(row), flush=True)

    def task(self, name, log, *options):
        launch = ["bash", "scripts/supermimic/host.sh", "-m", f"{MODULE}.{name}", *map(str, options)]
        with (self.log / f"{log}.log").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps({"time_utc": stamp(), "argv": launch}) + "\n")
            stream.flush()
            return subprocess.run(launch, stdout=stream, stderr=subprocess.STDOUT, env=self.env).returncode

    def publication(self, destination, message):
        paths = [str(destination)]
        subprocess.run(["git", "add", "--", *paths], check=True)
        subprocess.run(["git", "diff", "--cached", "--check"], check=True)
        if subprocess.run(["git", "diff", "--cached", "--quiet"], check=False).returncode == 1:
            subprocess.run(["git", "commit", "-m", message], check=True)
        pushed = subprocess.run(
            ["git", "-c", "http.proxy=", "push", REMOTE, f"HEAD:{BRANCH}"],
            env=self.git_env, check=False).returncode == 0
        if not pushed:
            self.state("publication", "LOCAL_COMMIT_PENDING_PUSH", report=str(destination))
        return pushed

    def ready_floor(self):
        stage = self.floor.parent
        while not self.floor.exists():
            ready = {}
            for backend in ("native", "warp"):
                file = stage / f"zero_residual_{backend}.json"
                data = read(file) if file.exists() else {}
                active = data.get("status") == "COMPLETE"
                ready[backend] = {"done": active, "windows": len(data.get("windows", []))}
                if active:
                    continue
                if data.get("status") == "MEASUREMENT_ERROR":
                    raise RuntimeError(f"{backend} floor measurement failed")
                pid = int((self.log / f"zero_floor_{backend}.pid").read_text())
                if b"zero_floor" not in Path(f"/proc/{pid}/cmdline").read_bytes():
                    raise RuntimeError(f"{backend} zero-residual worker exited before completion")
            if all(row["done"] for row in ready.values()):
                result = self.task("zero_floor", "zero_floor_combine", "--backend", "combine", "--output", stage)
                if result:
                    raise RuntimeError("Paired zero-residual report did not aggregate")
            else:
                self.state("zero_residual", "MEASURING", backends=ready)
                time.sleep(60)
        folder = EVIDENCE / "zero_residual"
        folder.mkdir(parents=True, exist_ok=True)
        shutil.copy2(self.floor, folder / self.floor.name)
        self.publication(folder, "docs(bimanual-hoi): publish the measured V1-G zero-residual floor")
        self.state("zero_residual", "COMPLETE", floor=str(self.floor), baselines=read(self.floor)["baselines"])

    def wait_for_gpu(self, stage):
        required_mib = 16 * 1024
        while True:
            free = int(subprocess.check_output([
                "nvidia-smi", "--id=0", "--query-gpu=memory.free", "--format=csv,noheader,nounits"
            ], text=True).strip())
            if free >= required_mib:
                return
            self.state(stage, "WAITING_FOR_GPU_MEMORY", free_mib=free, required_mib=required_mib)
            time.sleep(60)

    def update(self, variant, folder, end, extra=()):
        self.wait_for_gpu(folder.name)
        self.state(folder.name, "RUNNING", variant=variant, run=str(folder), max_iterations=end)
        return self.task("v1g_train", folder.name, *self.source, "--output", folder,
                         "--iterations", end, "--evaluation-interval", 1000, "--study-floor", self.floor,
                         "--study-variant", variant, "--no-fused-contacts", *extra)

    def recover(self, variant, output, end, guard, *, limit=None, extra=()):
        candidate = guard["rollback_checkpoint"]
        if candidate is None:
            return None
        anchor = Path(candidate)
        initial = int(anchor.stem.split("_")[-1])
        replay = anchor.with_suffix(".replay.pt.zst")
        if not anchor.is_file() or not replay.is_file():
            raise FileNotFoundError("The latest qualified rollback package is incomplete")
        archive = output / "attempts" / f"guard_{guard['iteration']:05d}"
        archive.mkdir(parents=True, exist_ok=False)
        (output / "study_guard_stop.json").replace(archive / "study_guard_stop.json")
        for folder in sorted((output / "evaluations").iterdir()):
            if int(folder.name) > initial:
                folder.replace(archive / folder.name)
        for checkpoint in output.glob("checkpoint_*.pt"):
            name = checkpoint.stem.removeprefix("checkpoint_")
            if name.isdigit() and int(name) > initial:
                for extension in (".pt", ".actor.pt", ".replay.pt.zst"):
                    file = checkpoint.with_suffix(extension)
                    if file.exists():
                        file.replace(archive / file.name)
        stop = end if limit is None else limit
        repair_end = min(stop, initial + 500)
        write(archive / "repair.json", dict(anchor=str(anchor), start=initial, stop=repair_end, mode="WM_ONLY"))
        repair = ["--resume", str(anchor), "--study-wm-only", "--stop-after", str(repair_end)]
        rc = self.update(variant, output, end, [*extra, *repair])
        if rc or repair_end == stop:
            return rc
        return self.update(variant, output, end, [*extra, "--resume", "latest", "--stop-after", str(stop)])

    def archive(self, output, result):
        report = self.root / "reports" / f"{output.name}.json"
        write(report, result)
        target = EVIDENCE / output.name
        target.mkdir(parents=True, exist_ok=True)
        shutil.copy2(report, target / "stage.json")
        for name in ("study_gate.json", "study_guard_stop.json", "manifest.json", "prefill.json", "warmup_probe.json"):
            source = output / name
            if source.is_file():
                shutil.copy2(source, target / name)
        for path in sorted((output / "evaluations").glob("*/study.json")):
            shutil.copy2(path, target / f"{path.parent.name}.json")
        for path in sorted((output / "attempts").glob("*/repair.json")):
            shutil.copy2(path, target / f"{path.parent.name}_repair.json")
        for path in sorted((output / "repair_proofs").glob("*.json")):
            shutil.copy2(path, target / f"repair_proof_{path.name}")
        self.publication(target, f"docs(bimanual-hoi): archive {output.name} stage evidence")
        return result

    def comparison(self, variant):
        output = self.root / variant.upper()
        report = self.root / "reports" / f"{output.name}.json"
        if report.exists():
            return read(report)
        pointer = output / "latest_checkpoint.json"
        resume = ("--resume", "latest") if pointer.exists() else ()
        rc = self.update(variant, output, 6000, resume)
        guard_path = output / "study_guard_stop.json"
        if not rc and guard_path.exists():
            restored = self.recover(variant, output, 6000, read(guard_path))
            if restored is not None:
                rc = restored
        gate_path = output / "study_gate.json"
        if rc:
            result = dict(status="EXECUTION_ERROR", return_code=rc)
        elif guard_path.exists():
            guard = read(guard_path)
            result = dict(status="FAIL", reason="Three consecutive Native probes stayed below the floor",
                          iteration=guard["iteration"], rollback_checkpoint=guard["rollback_checkpoint"])
        elif gate_path.exists():
            result = read(gate_path)
        else:
            result = dict(status="EXECUTION_ERROR", reason="Missing terminal study gate")
        return self.archive(output, dict(variant=variant, **result))

    def long_segment(self, variant, output, stop, *, extra=()):
        pointer = output / "latest_checkpoint.json"
        guard = output / "study_guard_stop.json"
        resume = ["--resume", "latest"] if pointer.exists() else []
        if not guard.exists() and (not pointer.exists() or read(pointer)["iteration"] < stop):
            rc = self.update(variant, output, 50000, [*extra, *resume, "--stop-after", str(stop)])
            if rc:
                return rc
        if guard.exists() and not any((output / "attempts").glob("*/repair.json")):
            recovered = self.recover(variant, output, 50000, read(guard), limit=stop, extra=extra)
            if recovered:
                return recovered
        return 1 if guard.exists() else 0

    def inspect_long_policy(self, output, step):
        acceptance = output / f"acceptance_{step}"
        receipt = acceptance / "acceptance.json"
        if receipt.exists() and read(receipt)["status"] != "IN_PROGRESS":
            return read(receipt)
        if acceptance.exists():
            archived = acceptance.with_name(f"{acceptance.name}_interrupted_{int(time.time())}")
            acceptance.replace(archived)
        path = output / f"checkpoint_{step:05d}.actor.pt"
        rc = self.task("v1g_evaluate", f"{output.name}_acceptance", *self.source, "--output", acceptance,
                       "--actor", path, "--backend", "both")
        if not receipt.exists():
            raise RuntimeError(f"Final 1g acceptance did not write a report (exit {rc})")
        return read(receipt)

    def qualify_long(self, variant, output, *, extra=()):
        for bound in (30000, 50000):
            rc = self.long_segment(variant, output, bound, extra=extra)
            if rc:
                return self.archive(output, dict(status="LONG_STOPPED", return_code=rc, requested_iteration=bound))
            evaluation = self.inspect_long_policy(output, bound)
            acceptance = output / f"acceptance_{bound}/acceptance.json"
            shutil.copy2(acceptance, output / "study_gate.json")
            result = dict(status=evaluation["status"], formal_acceptance=evaluation["formal_acceptance"],
                          iteration=bound, gravity_ramp=bool(extra))
            if evaluation["formal_acceptance"] or bound == 50000:
                return self.archive(output, result)
            self.archive(output, dict(**(result | {"status": "CONTINUE_TO_50000"})))

    def long_run(self, variant):
        output = self.root / "LONG"
        status_path = self.root / "reports/LONG.json"
        if status_path.exists() and read(status_path)["status"] == "CURRICULUM_TRIGGERED":
            return self.qualify_long(variant, self.root / "LONG_G1500", extra=("--study-gravity-ramp",))
        rc = self.long_segment(variant, output, 10000)
        test = output / "evaluations/10000/study.json"
        if rc or not test.exists():
            return self.archive(output, dict(status="LONG_STOPPED_BEFORE_10000", return_code=rc))
        survival = read(test)["median_survival"]["native"]
        if survival < 300:
            self.archive(output, dict(status="CURRICULUM_TRIGGERED", controls=survival, threshold=300, iteration=10000))
            return self.qualify_long(variant, self.root / "LONG_G1500", extra=("--study-gravity-ramp",))
        return self.qualify_long(variant, output)

    def run(self):
        self.ready_floor()
        for variant in VARIANTS:
            result = self.comparison(variant)
            if result["status"] == "EXECUTION_ERROR":
                self.state(variant, "EXECUTION_ERROR", result=result)
                return 1
            if result["status"] == "PASS":
                final = self.long_run(variant)
                self.state("long_run", final["status"], chosen_variant=variant, result=final)
                return int(not final.get("formal_acceptance", False))
        self.state("comparison", "NO_VARIANT_QUALIFIED")
        return 0


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for field in ("run-root", "reference", "qualification"):
        cli.add_argument(f"--{field}", type=Path, required=True)
    cli.add_argument("--continue-after-pid", type=int,
                     help="Continue a registered legacy supervisor only if it records the curriculum trigger")
    args = cli.parse_args()
    if args.continue_after_pid is not None:
        process = Path(f"/proc/{args.continue_after_pid}/cmdline")
        if process.exists() and str(args.run_root).encode() not in process.read_bytes():
            cli.error("The previous supervisor must belong to this exact run root")
        while True:
            try:
                if b"next_steps/run.py" not in process.read_bytes():
                    break
            except FileNotFoundError:
                break
            time.sleep(30)
        prior = args.run_root / "reports" / "LONG.json"
        if not prior.exists() or read(prior)["status"] != "CURRICULUM_TRIGGERED":
            return 0
    runner = Runner(args)
    try:
        return runner.run()
    except (RuntimeError, ValueError, OSError, subprocess.SubprocessError) as error:
        runner.state("supervisor", "BLOCKED", error=str(error))
        raise


if __name__ == "__main__":
    raise SystemExit(main())
