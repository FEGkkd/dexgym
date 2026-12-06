from pathlib import Path
import sys, time

import torch
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.config import make_physical_env
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.evaluate import write_json
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.online_observation import load_v1g_actor
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.remote_online import (
    open_scene, REFERENCE_PATH, QUALIFICATION_PATH,
)
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.v1g_contract import (
    ACTION_SCALES, REWARD_CONFIG, TERMINATION_CONFIG,
)

root = Path(sys.argv[1])
torch.set_num_threads(1)
before, first = load_v1g_actor(root / "learner/checkpoint_00001.actor.pt")
actor, after = load_v1g_actor(root / "learner/recovery_00002.actor.pt")
assert first["task_fingerprint"] == after["task_fingerprint"]
size = sum(p.numel() for p in actor.parameters())
l2_delta = torch.stack([(p - q).square().sum() for p, q in zip(before.parameters(), actor.parameters(), strict=True)]).sum().sqrt().item()
assert size == 1433396 and l2_delta > 0.
asset, model, ref, starts = open_scene(REFERENCE_PATH, QUALIFICATION_PATH)
device = "cuda:0"
actor = actor.to(device).eval()
env = make_physical_env(model, ref, starts, num_envs=4096, device=device, horizon=ref.control_intervals,
                        reward_config=REWARD_CONFIG, termination_config=TERMINATION_CONFIG,
                        action_config=ACTION_SCALES)
obs = env.reset(frames=0)
torch.cuda.synchronize()
started = time.perf_counter()
peaks = []
with torch.inference_mode():
    for frame in range(1, 5):
        action = actor.simulation_action(obs)
        assert action.shape == (4096, 52) and bool(torch.isfinite(action).all())
        step = env.step(action, auto_reset=False)
        assert bool((step.transition.progress.cursor == frame).all())
        assert not bool(step.transition.numerical_failure.any() or step.contacts.overflow.any())
        assert not bool(step.transition.failure.any())
        peaks.append(float(step.contacts.object_penetration.max()) * 1000.)
        obs = step.observation
torch.cuda.synchronize()
report = dict(status="PASS", actor_parameters=size, actor_weight_l2_change=l2_delta,
              from_iteration=first["iteration"], to_iteration=after["iteration"],
              backend="MuJoCo Warp", parallel_envs=4096, controls_per_env=4,
              physical_transitions=4096 * 4, solver_substeps=4096 * 4 * 10,
              contact_overflow_count=0, numerical_failure_count=0, peak_hand_object_mm=max(peaks),
              gravity_g=1., reference_sha256=ref.sha256, collision_parts=asset.collision_geom_count,
              full_training_started=False, sampled_wall_time_s=time.perf_counter() - started)
write_json(root / "scale_check.json", report)
print("V1G_SCALE_OK", report)
