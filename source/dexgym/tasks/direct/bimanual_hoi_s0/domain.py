"""Training-only per-world physics randomization, resampled at every episode start."""

from dataclasses import asdict, dataclass
import os

import torch


@dataclass(frozen=True)
class DomainConfig:
    """Full-scale half ranges of the multiplicative factors; the curriculum scale multiplies them."""

    # every hand and object geom, x[0.7, 1.3]; DEXGYM_DOMAIN_FRICTION overrides the half range (training only)
    friction: float = float(os.environ.get("DEXGYM_DOMAIN_FRICTION", .3))
    # upper half range of the friction factor; DEXGYM_DOMAIN_FRICTION_UP makes the range asymmetric (training only)
    friction_up: float = float(os.environ.get("DEXGYM_DOMAIN_FRICTION_UP", os.environ.get("DEXGYM_DOMAIN_FRICTION", .3)))
    # absolute friction-factor bounds "lo,hi", sampled uniformly (overrides the half ranges; training only).
    # The hand geoms have contact priority, so the effective hand-cube friction is 0.7 x factor.
    friction_factors: tuple | None = (tuple(float(x) for x in os.environ["DEXGYM_DOMAIN_FRICTION_FACTORS"].split(","))
                                      if os.environ.get("DEXGYM_DOMAIN_FRICTION_FACTORS") else None)
    # DEXGYM_DOMAIN_MASS / _STIFFNESS / _DAMPING override these half ranges (training only)
    mass: float = float(os.environ.get("DEXGYM_DOMAIN_MASS", .05))        # object mass and inertia, x[0.95, 1.05]
    stiffness: float = float(os.environ.get("DEXGYM_DOMAIN_STIFFNESS", .15))  # finger actuator kp, x[0.85, 1.15]
    damping: float = float(os.environ.get("DEXGYM_DOMAIN_DAMPING", .2))   # finger damping and actuator kv

    # "SHORT_LO,SHORT_HI,LONG_LO,LONG_HI": change of the block's edges in mm, uniform per episode; the two short edges change together.
    # The real block measures 48.35 x 48.35 x 98.27 mm (chris, 2026-12-23), the model 50 x 50 x 100; smaller only (collision bounds stay nominal).
    block_edges_mm: tuple | None = (tuple(float(x) for x in os.environ["DEXGYM_BLOCK_EDGES"].split(","))
                                    if os.environ.get("DEXGYM_BLOCK_EDGES") else None)
    # "LO,HI": what the gloves add between finger and block on every side in mm, uniform per episode. Modelled as a block that is larger by
    # twice that; observations keep the nominal block. Replays of six robot runs (2026-12-23) fit at 2 mm and friction 0.5, not at 0.
    glove_mm: tuple | None = (tuple(float(x) for x in os.environ["DEXGYM_GLOVE_MM"].split(","))
                              if os.environ.get("DEXGYM_GLOVE_MM") else None)

    def __post_init__(self):
        if self.block_edges_mm is not None and not all(-5. <= x <= 0. for x in self.block_edges_mm):
            raise ValueError("DEXGYM_BLOCK_EDGES may only make the block smaller, by at most 5 mm")
        if self.glove_mm is not None and not (len(self.glove_mm) == 2 and 0. <= self.glove_mm[0] <= self.glove_mm[1] <= 4.):
            raise ValueError("DEXGYM_GLOVE_MM needs LO,HI within 0 to 4 mm")

    def to_dict(self):
        values = asdict(self)
        if self.block_edges_mm is None:
            del values["block_edges_mm"]
        if self.glove_mm is None:
            del values["glove_mm"]
        return values

    def half_ranges(self):
        return (self.friction, self.mass, self.stiffness, self.damping)


class DomainRandomization:
    """Factors are (friction, mass, stiffness, damping) per world; fixed factors serve evaluation."""

    def __init__(self, config=DomainConfig(), *, fixed=None):
        self.config = config
        self.scale = 1.
        self.fixed = None if fixed is None else tuple(float(x) for x in fixed)
        self.factors = None
        self.block_edges = None  # (short, long) change in mm per world
        self._base_context = None
        self.friction_curriculum = None  # competence controller: easy friction where a phase is not learned yet

    def reset(self, env, mask, frames=None):
        n = env.num_envs
        if self.factors is None:
            self.factors = torch.ones((n, 4), device=env.device)
        if self.fixed is not None:
            fresh = torch.tensor(self.fixed, device=env.device).expand(n, 4)
        else:
            half = torch.tensor(self.config.half_ranges(), device=env.device)
            u = 2. * torch.rand((n, 4), generator=env.rng, device=env.device) - 1.
            fresh = 1. + float(self.scale) * half * u
            if self.config.friction_factors is not None:
                lo, hi = self.config.friction_factors
                # DEXGYM_DOMAIN_FRICTION_POWER > 1 draws the slippery end more often; the range stays the same (training only).
                fresh[:, 0] = lo + (hi - lo) * (.5 * (u[:, 0] + 1.)) ** float(os.environ.get("DEXGYM_DOMAIN_FRICTION_POWER", 1.))
                if self.friction_curriculum is not None and frames is not None:
                    easy_lo, easy_hi = self.friction_curriculum.config.friction_easy
                    easy = easy_lo + (easy_hi - easy_lo) * .5 * (u[:, 0] + 1.)
                    fresh[:, 0] = torch.lerp(easy, fresh[:, 0], self.friction_curriculum.episode_grip(frames))
            elif self.config.friction_up != self.config.friction:
                up = torch.where(u[:, 0] > 0, self.config.friction_up, self.config.friction)
                fresh[:, 0] = 1. + float(self.scale) * up * u[:, 0]
        self.factors = torch.where(mask[:, None], fresh, self.factors)
        if self.config.block_edges_mm is not None or self.config.glove_mm is not None:
            a, b, c, d = self.config.block_edges_mm or (0., 0., 0., 0.)
            u = torch.rand((n, 2), generator=env.rng, device=env.device)
            edges = torch.stack((a + (b - a) * u[:, 0], c + (d - c) * u[:, 1]), dim=-1)
            if self.config.glove_mm is not None:
                lo, hi = self.config.glove_mm
                edges = edges + 2. * (lo + (hi - lo) * torch.rand((n, 1), generator=env.rng, device=env.device))
            self.block_edges = edges if self.block_edges is None else torch.where(mask[:, None], edges, self.block_edges)
        with env.batch.stream():
            env.batch.set_domain(self.factors)
            if self.block_edges is not None:
                env.batch.set_block_edges(self.block_edges, 0. if self.config.glove_mm is None else 2. * self.config.glove_mm[1])

    def context(self, env):
        if self._base_context is None:
            layout, model = env.batch.layout, env.model
            body, geom = layout.object_body_id, layout.object_geom_id
            self._base_context = torch.tensor(
                [float(model.body_mass[body]), *model.body_inertia[body], *model.geom_friction[geom]],
                dtype=torch.float32, device=env.device)
        base = self._base_context
        friction, mass = self.factors[:, :1], self.factors[:, 1:2]
        gravity = env.batch.gravity()
        from .mdp import TEACHER_OBS

        # The Teacher policy also reads the raw factors (friction, mass, kp, damping) after the ten D0 columns.
        extra = (self.factors,) if TEACHER_OBS else ()
        return torch.cat((gravity, base[:1] * mass, base[1:4] * mass, base[4:7] * friction, *extra), dim=-1)
