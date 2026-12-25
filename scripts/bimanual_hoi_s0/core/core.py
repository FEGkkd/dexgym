#!/usr/bin/env python3
"""One place for the settings of every bimanual tracking training, and the check that a run really got them.

shared.toml        robot, gloves, localisation, disturbances, learner: the same for every object and clip
objects/NAME.toml  size, mass, friction, contact model of one object
tasks/NAME.toml    one clip: reference, start states, tables computed from it
runs/NAME.toml     one experiment: what it changes on purpose, each change with its reason
A setting may stand in one layer only; a later layer changes it under [changes] as KEY = ["value", "why"] ("" switches it off).

  core.py show TASK [--run FILE] [--set KEY=VALUE WHY]...          the settings in effect and where each comes from
  core.py diff TASK RECORDED [--run FILE] [--set ...]              against a recorded .args file or a run folder's manifest.json; exit code 1 when they differ
  core.py train NAME TASK [--run FILE] [--set ...] [--warm CKPT] [--iterations N] [--dry]
  core.py verify RUN_FOLDER                                        what the running trainer itself recorded, against what was asked for
"""
import argparse, json, os, re, subprocess, sys, time, tomllib
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
PACKAGE = REPO / "source/dexgym/tasks/direct/bimanual_hoi_s0"
# Paths and devices of the machine, never part of a comparison.
MACHINE = {"DEXGYM_ROOT", "DEXGYM_PYTHON", "DEXGYM_PHYSICS_RUNTIME_OVERLAY", "DEXGYM_RUNTIME_OVERLAY", "DEXGYM_SCRATCH_ROOT", "DEXGYM_REPLAY_SCRATCH",
           "DEXGYM_REPLAY_DEVICE", "DEXGYM_GPU_CLOCKS_MHZ"}
# Given to the trainer outside the line that the older launch scripts recorded.
UNRECORDED = {"object", "library", "clip", "qualification", "output", "iterations", "external-evaluation", "wm-updates", "wm-batch", "horizon", "num-envs",
              "buffer-steps", "evaluation-interval", "warm-start"}


class Settings:
    def __init__(self):
        self.switches, self.trainer, self.source, self.why, self.info = {}, {}, {}, {}, {}

    def layer(self, path, label):
        data = tomllib.loads(Path(path).read_text(encoding="utf-8"))
        for table, target in (("switches", self.switches), ("trainer", self.trainer)):
            for key, value in data.get(table, {}).items():
                if key in target:
                    raise SystemExit(f"{label}: {key} is already set in {self.source[key]}; change it under [changes] with a reason")
                target[key], self.source[key] = value, label
        for key, (value, why) in data.get("changes", {}).items():
            self.change(key, value, why, label)
        return data

    def change(self, key, value, why, label):
        if not str(why).strip():
            raise SystemExit(f"{label}: the change of {key} needs a reason")
        target = self.switches if key.startswith("DEXGYM_") else self.trainer
        if value == "":
            target.pop(key, None)
        elif target is self.trainer:
            target[key] = value if isinstance(value, list) else [value]
        else:
            target[key] = str(value)
        self.source[key], self.why[key] = label, why


def compose(task, run=None, changes=()):
    s = Settings()
    s.layer(HERE / "shared.toml", "shared")
    data = tomllib.loads((HERE / f"tasks/{task}.toml").read_text(encoding="utf-8"))
    s.layer(HERE / f"objects/{data['object']}.toml", "object " + data["object"])
    s.info = s.layer(HERE / f"tasks/{task}.toml", "task " + task)
    if run:
        extra = s.layer(run, "run " + Path(run).stem)
        s.info = s.info | {k: v for k, v in extra.items() if not isinstance(v, dict)}
    for key, value, why in changes:
        s.change(key, value, why, "command line")
    fill = dict(repo=str(REPO), last_start=s.info["last_start"])
    s.switches = {k: re.sub(r"\{(\w+)\}", lambda m: str(fill[m[1]]), v) for k, v in s.switches.items()}
    known = set(re.findall(r"DEXGYM_[A-Z0-9_]+", "".join(p.read_text(encoding="utf-8") for p in PACKAGE.rglob("*.py"))))
    flags = set(re.findall(r'"--([a-z0-9-]+)"', "".join(p.read_text(encoding="utf-8") for p in (PACKAGE / "supermimic").glob("*.py"))))
    unknown = sorted(k for k in s.switches if k not in known) + sorted(k for k in s.trainer if k not in flags)
    if unknown:
        raise SystemExit(f"the code reads no such setting: {', '.join(unknown)}")
    return s


def number(text):
    try:
        return f"{float(text):g}"
    except ValueError:
        return text


def plain(value):
    """A value without differences that do not matter: 1 or 1.0, the folder of the checkout, spaces."""
    text = " ".join(map(str, value)) if isinstance(value, (list, tuple)) else str(value)
    text = re.sub(r"\S*?/(?=artifacts/)", "", text)
    return ",".join(number(x) for x in text.split(",")) if "," in text else " ".join(number(x) for x in text.split())


def parse_flags(words):
    flags, key = {}, None
    for word in words:
        if word.startswith("--"):
            key = word[2:]; flags[key] = []   # given twice, the last one counts, as in the trainer
        elif key:
            flags[key].append(word)
    return flags


def recorded(path):
    """(switches, trainer flags or None) as a run recorded them."""
    path = Path(path)
    path = path / "manifest.json" if path.is_dir() else path
    if path.suffix == ".json":
        manifest = json.loads(path.read_text(encoding="utf-8"))
        if "switches" not in manifest["runtime"]:
            raise SystemExit(f"{path} is from before the switches were recorded; compare with its .args file")
        return manifest["runtime"]["switches"], None
    lines = path.read_text(encoding="utf-8").splitlines()
    return dict(l.split("=", 1) for l in lines if l.startswith("DEXGYM_")), parse_flags(lines[-1].split())


def differences(s, switches, flags):
    rows = []
    for key in sorted((set(s.switches) | set(switches)) - MACHINE):
        a, b = s.switches.get(key), switches.get(key)
        if (None if a is None else plain(a)) != (None if b is None else plain(b)):
            rows.append((key, a, b))
    for key in sorted(set(s.trainer) | set(flags)) if flags is not None else ():
        a, b = s.trainer.get(key), flags.get(key)
        if b is None and key in UNRECORDED:
            continue
        if (None if a is None else plain(a)) != (None if b is None else plain(b)):
            rows.append(("--" + key, a, b))
    return rows


def command(s, name, args):
    info, out = s.info, REPO / "artifacts/core" / args.task / "runs" / name
    line = ["--library", REPO / info["library"], "--clip", info["clip"], "--qualification", REPO / info["qualification"], "--output", out,
            "--iterations", args.iterations or info["iterations"]]
    if args.warm:
        line += ["--warm-start", Path(args.warm).resolve()]
    for key, value in s.trainer.items():
        line += ["--" + key, *value]
    return out, [str(x) for x in line]


def train(s, args):
    if args.warm:  # a continued run collects afresh and first lets the world model settle on the new experience
        first = int(re.search(r"(\d+)\.pt$", args.warm)[1])
        for key, value in (("DEXGYM_FRESH_RESETS", "1"), ("DEXGYM_WM_ONLY_UNTIL", str(first + 250))):
            if key not in s.switches:
                s.change(key, value, "continued run", "command line")
    out, line = command(s, args.name, args)
    problems = [f"missing: {p}" for p in (REPO / s.info["library"], REPO / s.info["qualification"], *(
        Path(REPO, s.switches[k].split(",")[0]) for k in ("DEXGYM_RESET_BANK", "DEXGYM_ARM_SPEED") if k in s.switches), *([Path(args.warm)] if args.warm else ()))
                if not p.exists()]
    if out.exists():
        problems.append(f"exists: {out}")
    qualification = REPO / s.info["qualification"]
    if qualification.exists():
        frames = json.loads(qualification.read_text(encoding="utf-8"))["native"]["total_frames"]
        if frames - 31 != s.info["last_start"]:
            problems.append(f"last_start of the task is {s.info['last_start']}, the clip has {frames} frames: {frames - 31}")
    stray = sorted(k for k in os.environ if k.startswith("DEXGYM_") and k not in MACHINE and k not in s.switches)
    if stray:
        problems.append("set in the shell but in no settings file: " + ", ".join(stray))
    dirty = subprocess.run(["git", "status", "--porcelain", "source", "scripts"], cwd=REPO, capture_output=True, text=True).stdout.splitlines()
    if dirty:
        problems.append(f"{len(dirty)} files differ from the committed code, first: {dirty[0].strip()}")
    full = ["bash", "scripts/supermimic/host.sh", "-m", "dexgym.tasks.direct.bimanual_hoi_s0.supermimic.v1g_train", *line]
    if args.dry:
        print("\n".join(f"{k}={v}" for k, v in sorted(s.switches.items()))); print(" ".join(full))
        print("\n".join("PROBLEM " + p for p in problems) or "ready"); return bool(problems)
    if problems:
        raise SystemExit("\n".join(problems))
    out.parent.mkdir(parents=True, exist_ok=True)
    asked = dict(task=args.task, run=args.run, switches=s.switches, trainer=parse_flags(line), changes={k: [s.source[k], w] for k, w in s.why.items()})
    Path(f"{out}.settings.json").write_text(json.dumps(asked, indent=1), encoding="utf-8")
    scratch = Path(os.environ.get("DEXGYM_SCRATCH_ROOT", "/dev/shm")) / f"core.{args.name}"; scratch.mkdir(parents=True, exist_ok=True)
    env = {k: v for k, v in os.environ.items() if not k.startswith("DEXGYM_") or k in MACHINE} | s.switches | {"DEXGYM_REPLAY_SCRATCH": str(scratch), "PYTHONDONTWRITEBYTECODE": "1"}
    if os.fork() == 0:  # the check runs beside the training and writes NAME.verified or NAME.SETTINGS_DIFFER
        os.setsid()
        for _ in range(360):
            time.sleep(10)
            if (out / "manifest.json").exists():
                time.sleep(5); os._exit(verify(out))
        os._exit(2)
    os.chdir(REPO); os.execvpe(full[0], full, env)


def verify(out):
    out = Path(out); asked = json.loads(Path(f"{out}.settings.json").read_text(encoding="utf-8"))
    s = Settings(); s.switches, s.trainer = asked["switches"], {}
    switches, _ = recorded(out)
    rows = differences(s, switches, None) + identity_differences(asked, json.loads((out / "manifest.json").read_text(encoding="utf-8"))["identity"])
    text = "\n".join(f"{k}: asked {a}, in effect {b}" for k, a, b in rows) or f"all {len(s.switches)} switches and the checked trainer settings are in effect"
    Path(f"{out}.{'SETTINGS_DIFFER' if rows else 'verified'}").write_text(text + "\n", encoding="utf-8"); print(text, flush=True)
    return int(bool(rows))


def identity_differences(asked, identity):
    """The trainer's own record of its command line, for the values that decide a run."""
    flags, learner = asked["trainer"], identity["learner"]
    pairs = [("num-envs", identity["physical"]["num_envs"]), ("horizon", learner["horizon"]), ("wm-batch", learner["wm_batch"]), ("wm-updates", learner["wm_batches"]),
             ("buffer-steps", learner["buffer_steps"]), ("iterations", learner["max_iterations"]), ("clip", identity["cube1_reference"]["clip"]),
             ("actor-lr-scale", identity.get("actor_lr_scale")), ("training-rotation-termination-deg", identity.get("training_rotation_termination_deg")),
             *((k, list(identity[n].values())) for k, n in (("reset-focus", "reset_focus"), ("rotation-precision", "rotation_precision"), ("position-precision", "position_precision"),
                                                              ("rotation-recovery", "rotation_recovery"), ("object-smoothness", "object_smoothness")) if n in identity)]
    return [("--" + k, flags.get(k), v) for k, v in pairs if (plain(flags[k]) if k in flags else None) != (None if v is None else plain(v))]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="do", required=True)
    for do in ("show", "diff", "train"):
        p = sub.add_parser(do)
        if do == "train":
            p.add_argument("name"); p.add_argument("--warm"); p.add_argument("--iterations", type=int); p.add_argument("--dry", action="store_true")
        p.add_argument("task")
        if do == "diff":
            p.add_argument("recorded")
        p.add_argument("--run"); p.add_argument("--set", nargs=2, action="append", default=[], metavar=("KEY=VALUE", "WHY"))
    sub.add_parser("verify").add_argument("folder")
    args = parser.parse_args()
    if args.do == "verify":
        raise SystemExit(verify(args.folder.rstrip("/")))
    s = compose(args.task, args.run, [(*pair.split("=", 1), why) for pair, why in args.set])
    if args.do == "show":
        for key in (*s.switches, *s.trainer):
            value = s.switches.get(key, s.trainer.get(key))
            print(f"{s.source[key]:<18} {key:<36} {value if isinstance(value, str) else ' '.join(map(str, value)) or 'on'}" + (f"   ({s.why[key]})" if key in s.why else ""))
        for key in s.why:
            if key not in s.switches and key not in s.trainer:
                print(f"{s.source[key]:<18} {key:<36} off   ({s.why[key]})")
    elif args.do == "diff":
        rows = differences(s, *recorded(args.recorded))
        for key, a, b in rows:
            print(f"{key:<36} here {plain(a) if a is not None else '-':<40} recorded {plain(b) if b is not None else '-'}")
        print(f"{len(rows)} differences"); raise SystemExit(bool(rows))
    else:
        raise SystemExit(train(s, args))


if __name__ == "__main__":
    main()
