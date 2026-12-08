"""Run the ordered remote Round 3 pilots on the Ubuntu training host."""

import argparse
import json
from pathlib import Path
import subprocess
from time import sleep


MODULE = "dexgym.tasks.direct.bimanual_hoi_s0.supermimic"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def record(path, payload):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


class PilotSeries:
    def __init__(self, root):
        self.root = root
        self.floor = root / "reports" / "zero_residual_floor_v2.json"
        self.mask = root / "audit_v2" / "infeasible_mask.npz"
        self.reference = root / "inputs" / "reference.npz"
        self.qualification = root / "inputs" / "rsi_qualification.json"

    def call(self, module, log, options):
        command = ["bash", "scripts/supermimic/host.sh", "-m", f"{MODULE}.{module}", *map(str, options)]
        with (self.root / "logs" / log).open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(command) + "\n")
            stream.flush()
            subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, check=True)

    def update(self, variant, output, *extra):
        self.call("v1g_train", f"{output.name}_series.log", (
            "--reference", self.reference, "--qualification", self.qualification, "--output", output,
            "--study-variant", variant.lower(), "--round3-mask", self.mask, "--round3-floor", self.floor,
            "--iterations", 6000, "--evaluation-interval", 1000, "--seed", 49, *extra,
        ))

    def smoke(self, variant):
        output = self.root / f"smoke_{variant.lower()}_series"
        probe = output / "warmup_probe.json"
        if not probe.exists():
            self.update(variant, output, "--smoke")
        rows = [json.loads(line) for line in (output / "training_metrics.jsonl").read_text().splitlines()]
        if (rows[-1]["actor_updates"], rows[-1]["critic_updates"], rows[-1]["world_model_updates"]) != (1, 20, 10):
            raise ValueError(f"{variant} did not complete the real online smoke test")

    def pilot(self, variant, *, existing):
        output = self.root / variant
        guard = output / "round3_guard_stop.json"
        complete = output / "evaluations" / "06000" / "round3.json"
        if not existing and not complete.exists() and not guard.exists():
            if (output / "latest_checkpoint.json").is_file():
                self.update(variant, output, "--resume", "latest")
            else:
                self.smoke(variant)
                self.update(variant, output)
        elif not guard.exists() and not complete.exists():
            raise RuntimeError(f"{variant} did not reach a formal gate")
        while guard.is_file():
            self.call("round3_recovery", f"{output.name}_recovery.log", ("--output", output))
            plan = read(output / "round3_rollback.json")
            if plan["status"] != "READY":
                return dict(status="FAIL", stop="PROTECTION_GUARD", recovery=plan)
            self.update(variant, output, "--resume", plan["anchor"], "--study-wm-only",
                        "--stop-after", plan["frozen_until"])
            if plan["frozen_until"] < 6000:
                self.update(variant, output, "--resume", "latest")
        if not complete.is_file():
            raise RuntimeError(f"{variant} stopped without a complete paired assessment")
        return read(complete)

    def run(self):
        decision = {}
        state = self.root / "reports" / "pilot_series.json"
        for variant in ("E3A", "E3B", "E3C", "E3D"):
            if variant == "E3D":
                evidence = self.root / "E3C/evaluations/06000/eval_v2.json"
                if not evidence.exists():
                    decision[variant] = {"status": "NOT_TRIGGERED", "reason": "No E3c 6000 assessment"}
                    break
                rows = read(evidence)["by_backend"]
                if not any(row["actor"]["window_action"]
                           and max(row["actor"]["window_action"]["saturation_fraction"].values()) > .10
                           for row in rows.values()):
                    decision[variant] = {"status": "NOT_TRIGGERED", "reason": "E3c action saturation <= 10%"}
                    break
            record(state, dict(status="RUNNING", variant=variant, pilots=decision))
            result = self.pilot(variant, existing=(variant == "E3A"))
            decision[variant] = result
            if result["status"] == "PASS":
                record(state, dict(status="PASS", selected=variant, pilots=decision))
                return
        record(state, dict(status="NO_QUALIFIED_PILOT", pilots=decision))


def wait_for_attached_process(pid, expected_run):
    process = Path("/proc") / str(pid)
    expected = str(expected_run).encode()
    while process.is_dir():
        try:
            arguments = (process / "cmdline").read_bytes().split(b"\0")
        except FileNotFoundError:
            return
        if expected not in arguments:
            return
        sleep(20)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", required=True, type=Path)
    parser.add_argument("--active-e3a-pid", required=True, type=int)
    args = parser.parse_args()
    root = args.run_root.resolve(strict=True)
    record(root / "reports" / "pilot_series.json", dict(status="WAITING_FOR_E3A", process=args.active_e3a_pid))
    wait_for_attached_process(args.active_e3a_pid, root / "E3A")
    PilotSeries(root).run()


if __name__ == "__main__":
    main()
