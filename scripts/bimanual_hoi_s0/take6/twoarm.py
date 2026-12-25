"""See twoarm.sh.  Runs the block task's robot-side tools of ../cube1_wristobs/deploy on a take6 policy."""
import json, runpy, sys
from pathlib import Path

import numpy as np

deploy = Path(__file__).resolve().parents[1] / "cube1_wristobs/deploy"
what, args = sys.argv[1], sys.argv[2:]
sys.path.insert(0, str(deploy))
sys.path.append("/DATA/dexgym/easy3/screen/pylib")  # yaml
if what == "reach":  # the reference itself as the recorded wrist commands, through the real arm controller (deploy/place.py)
    z = np.load(args[0])
    out = Path("artifacts/cube_take6/reach") / Path(args[0]).stem
    out.mkdir(parents=True, exist_ok=True)
    w = z["wrist_ref"]
    np.save(out / "path.npy", np.concatenate((np.arange(len(w))[:, None] / 50, w.reshape(len(w), 14)), 1))
    places = json.loads(args[1])
    sys.argv = ["place.py", args[0], str(out / "path.npy"), str(min(2, len(places))), args[1], *args[2:]]
    source = (deploy / "place.py").read_text().replace("/DATA/dexgym/wristobs/tmp/place/", "/DATA/dexgym/take6/tmp/place/")
    __file__ = str(deploy / "place.py")
    exec(compile(source, __file__, "exec"))  # in this module, so that its workers find its functions
else:
    if what == "places":
        deploy = Path(__file__).resolve().parent
    if what == "check_sim":
        args[-1] = Path(args[-1]).read_text()
    sys.argv = [what, *args]
    runpy.run_path(str(deploy / f"{what}.py"), run_name="__main__")
