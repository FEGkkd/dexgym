"""Rebuild the policy update of a training run from a learner checkpoint, without physics: the same networks, normalizers, task and
starting states (the worlds as they stood at the checkpoint). Used to time and compare versions of the imagination.
Follows docs/experiments/s0_mimicnow_20261224/actor_setup.py, for any run and device. Needs env.sh."""

import contextlib
import json
import math
import os
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import torch

from dexgym.tasks.direct.bimanual_hoi_s0 import env as E, mdp as M, sim_batch as SB
from dexgym.tasks.direct.bimanual_hoi_s0.hand_engagement import object_credit
from dexgym.tasks.direct.bimanual_hoi_s0.contact_transfer import ContactTransfer
from dexgym.tasks.direct.bimanual_hoi_s0.domain import DomainRandomization, gap_level
from dexgym.tasks.direct.bimanual_hoi_s0.env import EnvConfig, TrackingEnv
from dexgym.tasks.direct.bimanual_hoi_s0.finger_contact import FingerContactBonus, FingerContactConfig
from dexgym.tasks.direct.bimanual_hoi_s0.perception import Perception, _abd_limits
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic import online_engine as OE, task_adapter as TA
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.cube1_online import open_cube1_scene
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.geometry import HandObjectGeometry, Layout
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.mesh_distance import MeshSignedDistance
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.online_dynamics import OnlineDynamics
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.small_matmul import configure_small_matmul


class Offline:
    def __init__(self, checkpoint, device="cuda:0", batch=1024, horizon=32):
        self.device = device = torch.device(device)
        self.batch = batch
        torch.set_float32_matmul_precision("high")
        configure_small_matmul(True)
        data = torch.load(checkpoint, weights_only=True, map_location="cpu", mmap=True)
        e, ident, self.physical = data["engine"], data["identity"], data["physical"]
        iteration = e["iteration"]
        _, model, ref, _ = open_cube1_scene(Path(os.environ["LIBRARY"]), os.environ["CLIP"], None, Path(os.environ["Q"]))
        if self.physical["identity"]["reference_sha256"] != ref.sha256:
            raise ValueError("The checkpoint belongs to another reference")
        self.layout = layout = Layout(model)
        put = lambda a: torch.as_tensor(np.array(a, copy=True), device=device, dtype=torch.float32)
        self.gravity = put(ident["physical"]["physics_context"][:3]).expand(batch, -1)
        env = object.__new__(TrackingEnv)
        limits = M.termination_from_dict(ident["physical"]["termination"])
        env.config = EnvConfig(
            num_envs=batch, device=device, horizon=self.physical["identity"]["config"]["horizon"], gravity=1.,
            reward=M.reward_config_from_dict(data["reward_config"]), full_reference_episode=True,
            action=M.action_scales_from_dict(ident["physical"]["action"]),
            termination=replace(limits, rotation_rad=math.radians(ident["training_rotation_termination_deg"])))
        env.device, env.num_envs, env.reference, env.model = device, batch, ref, model
        env.batch = NS(layout=layout, stream=contextlib.nullcontext, gravity=lambda: self.gravity)
        env.ref = {name: put(getattr(ref, name)) for name in (
            "q_ref", "qd_ref", "wrist_pose_ref", "wrist_twist_ref", "object_pose_ref", "object_twist_ref", "hand_points_ref")}
        if getattr(ref, "finger_squeeze", None) is not None:
            env.ref["finger_squeeze"] = put(ref.finger_squeeze)
        rate = getattr(ref, "command_rate", None)
        env.ref["command_rate"] = put(rate if rate is not None else np.ones(ref.num_states))
        env.segment_stop = env.orientation_relaxation = env.hand_engagement = env.inhand_smoothness = env.contact_schedule = None
        env.arm_speed = env.loaded_contact = None
        env.lower, env.upper = put(layout.lower), put(layout.upper)
        env._perception = Perception()
        env._perception.scale = env._perception.arm_scale = 1.
        env._perception.set_gap(iteration, device)
        env.domain = DomainRandomization()
        env.domain.gap = gap_level(iteration)
        env.contact_transfer = ContactTransfer(start_translation_m=.004, start_rotation_deg=3., start_noise_probability=.8)
        env.abd_penalty = (1., _abd_limits())
        env.object_smoothness = (.25, 1., .03)
        env.position_precision = (.15, .01)
        env.rotation_precision = (.30, math.radians(20))
        env.rotation_recovery = (.20, math.radians(45))
        # MESH=1: treat the block like an object of any shape (sampled distance field, collision query), to test that path
        self.mesh = os.environ.get("MESH") == "1"
        distance = MeshSignedDistance(SB.ObjectSurface(model, layout, device, None)) if self.mesh else None
        geometry = HandObjectGeometry(model, mesh_distance=distance).to(device)
        env.finger_contact = FingerContactBonus(geometry, ref, device, FingerContactConfig(**ident["finger_contact"]))
        env.num_states = ref.num_states
        # Per-hand design (DEXGYM_HAND_BRANCHES, DEXGYM_ROLE_CREDIT): its networks do not fit the checkpoint and stay as they are initialised.
        self.per_hand = M.HAND_BRANCHES or M.ROLE_CREDIT
        if self.per_hand:
            env.hand_object_geometry = geometry
            env.ref["hand_role"] = env._hand_roles()
            env.ref["object_credit"] = object_credit(E._ENGAGEMENT[ref.sha256, env.num_states]).to(device)
            if os.environ.get("ONE_HAND"):  # the clip uses both hands all the time: pretend the left one is idle in every second frame
                env.ref["object_credit"][::2, 0] = 0.
        env.perception.landmarks = geometry.landmarks
        env.perception.contact_transfer = (env.contact_transfer, geometry)
        self.env, self.task = env, TA.CubeTask(env)
        if self.mesh:
            self.task.codec = TA.StateCodec(geometry)
            self.task._penetration_geometry = TA.CompoundDepth(TA.depth_query_model(model), geometry, contacts_per_world=96).to(device)
        engine = object.__new__(OE.OnlineCubeEngine)
        engine.task, engine.device = self.task, device
        engine.cfg = NS(**{**e["config"], "horizon": horizon, "pi_batch": batch})
        engine.buffer = NS(assisted=False)
        engine.wm = OnlineDynamics(model, device, geometry=HandObjectGeometry(model).to(device),  # as in the checkpoint
                                   mlp_bf16=False, batched_keypoints=False, assisted=False)
        engine.actor, engine.critic = OE.V1GActor().to(device), OE.V1GCritic().to(device)
        engine.target_critic = engine.critic
        engine.action_owners = OE.ACTION_OWNERS.to(device)
        engine.fail_head = OE.FailureHead(self.task.command_dim, self.task.state_dim).to(device)
        for name, module in (("actor", engine.actor), ("wm", engine.wm), ("critic", engine.critic), ("fail_head", engine.fail_head)):
            if not (self.per_hand and name in ("actor", "critic")):
                module.load_state_dict(e["modules"][name], strict=True)
            if name != "actor":
                module.requires_grad_(False)
        engine.modules = lambda: dict(actor=engine.actor, wm=engine.wm, critic=engine.critic, fail_head=engine.fail_head)
        engine.horizon_discounts = torch.tensor([engine.cfg.gamma ** i for i in range(horizon)], device=device,
                                                dtype=torch.float32).unsqueeze(-1)
        self.engine = engine
        self.worlds = len(self.physical["observation"])

    def starts(self, offset=0):
        """(arguments of _actor_gradient, largest difference from the observation stored in the checkpoint)."""
        device, layout, env, task = self.device, self.layout, self.env, self.task
        fields = self.physical["fields"]
        at = lambda k: fields[k][offset:offset + self.batch].to(device)
        index = lambda a: torch.as_tensor(np.array(a), device=device, dtype=torch.long)
        qp, qv = at("physics.qpos"), at("physics.qvel")
        wrist, cube = SB.world_pose(qp[:, index(layout.wrist_qpos)]), SB.world_pose(qp[:, index(layout.object_qpos)])
        x = task.codec.encode(M.TrackingState(
            qp[:, index(layout.finger_qpos)], qv[:, index(layout.finger_qvel)], wrist,
            SB.twist_with_rotation(qv[:, index(layout.wrist_qvel)], wrist[..., 3:]), cube,
            SB.twist_with_rotation(qv[:, index(layout.object_qvel)], cube[..., 3:]), None))
        progress = M.GradedPenetrationProgress(*(at("progress." + k) for k in (
            "cursor", "steps", "position_failure_steps", "rotation_failure_steps", "hand_object_penetration_steps")))
        history = M.ActionHistory(M.Command(at("history.previous_command.finger_q"), at("history.previous_command.wrist_pose")),
                                  *(at("history." + k) for k in ("previous_wrist_twist", "previous_action",
                                                                 "previous_previous_action", "older_actions")))
        memory = TA.task_memory(progress, history)
        memory["perception"] = at("perception.state")
        for k in ("factors", "joint_friction", "finger_friction", "finger_stiffness"):
            setattr(env.domain, k, at("domain." + k))
        # Not stored in checkpoints; only two inputs of the world model: drawn again from the training's ranges.
        draw = torch.rand((self.batch, 3), generator=torch.Generator().manual_seed(offset)).to(device)
        env.domain.skin_hardness, env.domain.block_edges = float(env.domain.gap) * draw[:, 0], 7. * draw[:, 1:2] - .5 * draw[:, 2:]
        sim = env.domain.context(env)
        seen = env.perception.perceive(task.codec.decode(x), memory["perception"], progress.steps)
        obs = M.observation(seen, task.current_goal(memory), history, sim[:, :3])
        stored = self.physical["observation"][offset:offset + self.batch].to(device)
        error = float((obs[:, :stored.shape[1]] - stored).abs().max())
        one = x.new_tensor
        return (x, task.encode_memory(memory), task.auxiliary(memory), sim, one(self.engine.cfg.actor_bootstrap_weight),
                one(0.), one(1.)), error


def run_checkpoint(iteration=4000):
    return Path(os.environ["ART"]) / "runs" / os.environ["RUN"] / f"checkpoint_{iteration:05d}.pt"


if __name__ == "__main__":
    import time
    t = time.time()
    torch.set_num_threads(4)
    setup = Offline(run_checkpoint(), device=os.environ.get("DEVICE", "cpu"), batch=int(os.environ.get("BATCH", 32)),
                    horizon=int(os.environ.get("H", 4)))
    print(setup.engine.cfg, setup.worlds, "loaded", time.time() - t)
    args, error = setup.starts()
    print("largest observation difference", error)
    stats, grads, data = setup.engine._actor_gradient(*args)
    print({k: float(v) for k, v in stats.items()}, time.time() - t)
