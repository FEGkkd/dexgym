"""One policy from the averaged weights of several of the same line: mix_actors.py OUT.actor.pt A.actor.pt[*WEIGHT] B.actor.pt[*WEIGHT] ...
Policies that went on from one another stay close, so their average acts like a policy and not like noise; the training identity is the first one's.
Why: single checkpoints of take6 win between 9 and 34 of 48 while the training reward stays flat (2026-12-26)."""
import sys
from pathlib import Path
import torch

out, parts = Path(sys.argv[1]), [x.rpartition("*") if "*" in x else (x, "*", "1") for x in sys.argv[2:]]
bundles, weights = [torch.load(p, map_location="cpu", weights_only=True) for p, _, _ in parts], [float(w) for *_, w in parts]
weights = [w / sum(weights) for w in weights]; states = [b["actor_state_dict"] for b in bundles]
assert all(s.keys() == states[0].keys() and all(s[k].shape == states[0][k].shape for k in s) for s in states), "different architectures"
mixed = {k: sum(w * s[k].double() for w, s in zip(weights, states)).to(v.dtype) if v.is_floating_point() else v for k, v in states[0].items()}
out.parent.mkdir(parents=True, exist_ok=True); torch.save(dict(metadata=bundles[0]["metadata"], actor_state_dict=mixed), out)
print(out.name, " + ".join(f"{w:.2f} {'/'.join(Path(p).parts[-2:])}" for w, (p, *_) in zip(weights, parts)))
