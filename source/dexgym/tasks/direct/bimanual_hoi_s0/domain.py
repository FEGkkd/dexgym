"""Training-only per-world physics randomization, resampled at every episode start."""

import copy
from dataclasses import asdict, dataclass
import json
import os

import numpy as np
import torch


def _range(name):
    value = os.environ.get(name)
    return tuple(float(x) for x in value.split(",")) if value else None


HAND_FRICTION = .7  # sliding friction of the hand geoms in the model; they decide the contact with the block
# Motor current per command error on the robot: 10 A/rad, 14 at the third joint of every finger (driver settings, 2026-12-23).
AMPS_PER_RAD = (10., 10., 14., 10.)
EASY_FRICTION = (.45, .65)  # where the finger friction starts with DEXGYM_GAP_RAMP: the range new1_g was trained with


def gap_level(iteration):
    """How far the gaps to the real hand are turned up: 1, or with DEXGYM_GAP_RAMP="FIRST,LAST" from 0 at iteration FIRST to 1 at LAST."""
    ramp = _range("DEXGYM_GAP_RAMP")
    return 1. if ramp is None else min(1., max(0., (iteration - ramp[0]) / max(1., ramp[1] - ramp[0])))


# DEXGYM_WM_HAND_CONTEXT=1: the world model (never the policy) is also told the finger strength, finger friction and joint friction of the
# episode. Without it it predicts one average hand, and the policy, which learns in its rollouts, never meets a weak or sticky finger there.
WM_HAND_CONTEXT = os.environ.get("DEXGYM_WM_HAND_CONTEXT") == "1"
# DEXGYM_SKIN_RANGE="D0,MM,D0,MM": the skin of all fingers together, uniform per episode between the first (soft) and the second (hard) pair of
# DEXGYM_FINGER_SKIN values. On the robot right thumb and index clamp the block in the first turn and carry it; behind a skin that is always 3 mm
# soft they never do (replays of eight robot runs, 2026-12-24: hard skin, 3 mm earlier contact and 1.5 x stiffness together give the robot's turn).
SKIN_RANGE = _range("DEXGYM_SKIN_RANGE")
if SKIN_RANGE is not None and not (len(SKIN_RANGE) == 4 and all(0. < x < .95 for x in SKIN_RANGE[::2]) and all(.5 <= x <= 5. for x in SKIN_RANGE[1::2])):
    raise ValueError('DEXGYM_SKIN_RANGE="D0,MM,D0,MM" needs impedances within 0 to 0.95 and depths within 0.5 to 5 mm')
# DEXGYM_SKIN_DRAW="LO,HI": the part of that range (0 soft, 1 hard) the episodes are drawn from; what the world model is told keeps its meaning.
SKIN_DRAW = _range("DEXGYM_SKIN_DRAW") or (0., 1.)
if not (len(SKIN_DRAW) == 2 and 0. <= SKIN_DRAW[0] <= SKIN_DRAW[1] <= 1.) or (SKIN_RANGE is None and tuple(SKIN_DRAW) != (0., 1.)):
    raise ValueError('DEXGYM_SKIN_DRAW="LO,HI" needs DEXGYM_SKIN_RANGE and 0 <= LO <= HI <= 1')
# DEXGYM_SPRING_SPREAD="F,DEG": per episode and joint the slopes of DEXGYM_FINGER_SPRING and DEXGYM_LITTLE_SPRING x (1 +- F), their rest angles +- DEG
# (robot, 2026-12-24: slopes 0.015 to 0.03, rest 8 to 19 deg).
SPRING_SPREAD = _range("DEXGYM_SPRING_SPREAD")
# DEXGYM_WHOLE_HAND_STRENGTH=P: in this share of the episodes all ten fingers are about equally strong (within an eighth of the range of DEXGYM_FINGER_STIFFNESS);
# drawn one by one, a hand that is weak as a whole almost never occurs. The range itself stays the same.
WHOLE_HAND_STRENGTH = float(os.environ.get("DEXGYM_WHOLE_HAND_STRENGTH") or 0.)
if not 0. <= WHOLE_HAND_STRENGTH <= 1.:
    raise ValueError("DEXGYM_WHOLE_HAND_STRENGTH is a probability")
if SPRING_SPREAD is not None and not (len(SPRING_SPREAD) == 2 and 0. <= SPRING_SPREAD[0] < 1. and 0. <= SPRING_SPREAD[1] <= 10. and _range("DEXGYM_FINGER_SPRING") and _range("DEXGYM_LITTLE_SPRING")):
    raise ValueError('DEXGYM_SPRING_SPREAD="F,DEG" needs 0 <= F < 1, 0 <= DEG <= 10 and both springs')
# DEXGYM_FINGER_SLIP="RATE,S,S,F,F" (training only): every finger loses its hold RATE times per second for S to S seconds: its sliding friction is
# then F to F of the episode's, wherever it touches, on a face or at an edge.  Chris, 2026-12-25: fingers slip on the real block on faces and at edges
# and the policy has to learn it from the simulation, not from a reward for where to touch.  Robot (19 runs of three policies): a touching finger
# slides more than 3 mm in 0.1 s in 41 to 48 % of the time on faces and 51 to 60 % at edges; simulated with a constant friction 30 and 45 to 54 %,
# and with 0.7 x that friction the same.  The world model is told the friction of the moment (DEXGYM_WM_HAND_CONTEXT), the policy is not.
FINGER_SLIP = _range("DEXGYM_FINGER_SLIP")
if FINGER_SLIP is not None and not (len(FINGER_SLIP) == 5 and 0. < FINGER_SLIP[0] <= 5. and .02 <= FINGER_SLIP[1] <= FINGER_SLIP[2] <= 2.
                                    and 0. < FINGER_SLIP[3] <= FINGER_SLIP[4] <= 1. and _range("DEXGYM_FINGER_FRICTION")):
    raise ValueError('DEXGYM_FINGER_SLIP="RATE,S,S,F,F" needs 0 < RATE <= 5 per second, 0.02 to 2 s, factors within 0 to 1 and DEXGYM_FINGER_FRICTION')
# DEXGYM_FINGER_SLIP_FREE="P" (0 to 1): with probability P nothing slips in an episode, in the others every finger's rate is uniform from 0 to RATE.  Without it
# every episode slips at RATE, and a policy may need the slipping: take6_r15_slip@17500 won 13 of 24 two-arm tries with it and 1 of 47 without (2026-12-25).
FINGER_SLIP_FREE = float(os.environ["DEXGYM_FINGER_SLIP_FREE"]) if os.environ.get("DEXGYM_FINGER_SLIP_FREE") else None
if FINGER_SLIP_FREE is not None and not (FINGER_SLIP is not None and 0. <= FINGER_SLIP_FREE <= 1.):
    raise ValueError("DEXGYM_FINGER_SLIP_FREE is a probability and needs DEXGYM_FINGER_SLIP")
# DEXGYM_FINGER_PADS="S,S,R,R" (mm): the soft finger pads resist turning about the contact normal with S to S and rolling with R to R mm x normal force, one draw
# for all fingers of a world and episode; without it only sliding is resisted.  The two-arm exam's hands have it since sa1 (fitted to robot runs of the block task: 2 to 7
# and 3 to 8 mm), the training had not: take6_r18_mix7@17500 lost the block before 15 s in 12 of 24 tries with it and in 0 without (2026-12-26).  An
# evaluation with fixed factors has the middle of the ranges.  The world model is not told the draw.
FINGER_PADS = _range("DEXGYM_FINGER_PADS")
if FINGER_PADS is not None and not (len(FINGER_PADS) == 4 and 0. <= FINGER_PADS[0] <= FINGER_PADS[1] <= 20. and 0. <= FINGER_PADS[2] <= FINGER_PADS[3] <= 20. and FINGER_PADS[1] > 0.
                                    and _range("DEXGYM_FINGER_FRICTION")):
    raise ValueError('DEXGYM_FINGER_PADS="S,S,R,R" needs ranges within 0 to 20 mm, turning above 0 and DEXGYM_FINGER_FRICTION')
# DEXGYM_SKIN_TIME="LO,HI" (s): contact time constant of the fingers' pads (solref), one draw per world and episode; without it the model's 0.02.  The two-arm exam's
# hands have 0.0136 to 0.0205.  DEXGYM_PALM_SKIN=1: the palms get the fingers' draw of the skin (DEXGYM_SKIN_RANGE) and of this time; without it the model's own.
SKIN_TIME = _range("DEXGYM_SKIN_TIME")
if SKIN_TIME is not None and not (len(SKIN_TIME) == 2 and .005 <= SKIN_TIME[0] <= SKIN_TIME[1] <= .05):
    raise ValueError('DEXGYM_SKIN_TIME="LO,HI" needs 0.005 to 0.05 s')
PALM_SKIN = os.environ.get("DEXGYM_PALM_SKIN", "0") == "1"
if PALM_SKIN and SKIN_RANGE is None:
    raise ValueError("DEXGYM_PALM_SKIN needs DEXGYM_SKIN_RANGE")
# DEXGYM_BLOCK_COM=MM: the block's center of mass lies up to this far from its middle on each axis, one draw per world and episode (an estimate, never measured).
# assets/build_assets.py compiles the scene for it; poses, velocities and the world model go by the block's own frame and stay as they are.
BLOCK_COM = float(os.environ.get("DEXGYM_BLOCK_COM") or 0.)
if not 0. <= BLOCK_COM <= 10.:
    raise ValueError("DEXGYM_BLOCK_COM needs 0 to 10 mm")
# DEXGYM_SPREAD_ALL=1: DEXGYM_SPRING_SPREAD also varies the springs of DEXGYM_SPRING_TABLE, not only the 12 of the root and little fingers' sideways joints.
SPREAD_ALL = os.environ.get("DEXGYM_SPREAD_ALL", "0") == "1"
if SPREAD_ALL and not (SPRING_SPREAD is not None and os.environ.get("DEXGYM_SPRING_TABLE")):
    raise ValueError("DEXGYM_SPREAD_ALL needs DEXGYM_SPRING_SPREAD and DEXGYM_SPRING_TABLE")
# DEXGYM_PALM_PADS=1: the two palms resist turning and rolling like the fingers, with the same draw.  The two-arm exam gives it to every hand geom, the training
# gave it to the fingers only: at 3.7-4.3 s of take6 the left palm carries the block, and with a slipping thumb it turned 29.1 deg here against 22.4 in the exam,
# 22.5 with the palms' resistance (dexgym-c6, 2026-12-26).  Which of the two the robot's palm does has not been measured.
PALM_PADS = os.environ.get("DEXGYM_PALM_PADS", "0") == "1"
if PALM_PADS and FINGER_PADS is None:
    raise ValueError("DEXGYM_PALM_PADS needs DEXGYM_FINGER_PADS")
# With DEXGYM_SKIN_RANGE the world model's hand context also has the hardness of the skin (0 to 1) and how much closer to the block the contact begins (mm per side).
HAND_CONTEXT_DIM = (62 if SKIN_RANGE is not None else 60) if WM_HAND_CONTEXT else 0


def finger_skin():
    """DEXGYM_FINGER_SKIN="D0,MM": the outer MM of the fingers give way (contact impedance D0 at the surface), the outline stays."""
    return _range("DEXGYM_FINGER_SKIN")


def finger_spring():
    """DEXGYM_FINGER_SPRING="SLOPE,DEG": glove and cables pull the root bending joints towards DEG with SLOPE deg of command error per deg
    (robot, slow sweeps in the air 2026-12-24: 0.015 to 0.03 around 15 to 20 deg; the other joints 0.002 to 0.007)."""
    return _range("DEXGYM_FINGER_SPRING")


def spring_table():
    """DEXGYM_SPRING_TABLE="FILE.json" with slope and rest_deg of all 40 finger joints: the joints without one of the two springs above get theirs from it,
    the same in every episode.  The two-arm exam's hands have a spring on 34 of the 40 joints, the training only on 12 (without both thumbs' sideways joints)."""
    path = os.environ.get("DEXGYM_SPRING_TABLE")
    if not path:
        return None
    with open(path) as file:
        table = json.load(file)
    slope, rest = np.asarray(table["slope"], float), np.asarray(table["rest_deg"], float)
    if not (slope.shape == rest.shape == (40,) and (0. <= slope).all() and (slope <= .1).all() and (abs(rest) <= 90.).all()):
        raise ValueError("DEXGYM_SPRING_TABLE needs 40 slopes within 0 to 0.1 and 40 rest angles within 90 deg")
    return slope, rest


def little_spring():
    """DEXGYM_LITTLE_SPRING="SLOPE,DEG": the glove holds both little fingers back sideways, towards DEG with SLOPE deg of command error per deg
    (eight robot runs of 2026-12-23 and 24: 3.1 deg rms off the command, without this 1.5 in the simulation; no other sideways joint differs)."""
    return _range("DEXGYM_LITTLE_SPRING")


def finger_damping():
    """DEXGYM_FINGER_KV="F0,...,F39": factor on the damping of every finger drive. The calibrated model takes gear friction for damping: with the same
    commands the robot's joints follow within 15 to 25 ms and stick, the model's take 60 (left) and 90 ms (right) and creep (robot runs of 2026-12-24)."""
    value = os.environ.get("DEXGYM_FINGER_KV")
    if not value:
        return None
    factors = tuple(float(x) for x in value.split(","))
    if len(factors) != 40 or not all(0. < x <= 2. for x in factors):
        raise ValueError("DEXGYM_FINGER_KV needs 40 factors above 0 and up to 2")
    return factors


def finger_geoms(model):
    """(geom ids, finger 0-9) of the colliding finger geoms: left thumb to little finger, then right."""
    pairs = []
    for geom in range(model.ngeom):
        name = model.geom(geom).name
        if name[:8] in ("l_finger", "r_finger") and (model.geom_contype[geom] or model.geom_conaffinity[geom]):
            pairs.append((geom, 5 * (name[0] == "r") + int(name[8]) - 1))
    if sorted({finger for _, finger in pairs}) != list(range(10)):
        raise ValueError("The model does not have ten named fingers")
    return tuple(zip(*pairs))


def spring_order():
    """The finger joints (0-39) whose springs vary per episode, in the order of the draws: ten root joints, two sideways joints of the little fingers, the rest."""
    first = [*range(0, 40, 4), 17, 37]
    return first + [j for j in range(40) if j not in first] if SPREAD_ALL else first


def skin_geoms(model):
    """Geom ids with the drawn skin: the fingers, with DEXGYM_PALM_SKIN also the two palms."""
    return pad_geoms(model, PALM_SKIN)


def pad_geoms(model, palms=None):
    """Geom ids that resist turning and rolling: the fingers, with DEXGYM_PALM_PADS also the two palms."""
    geoms = list(finger_geoms(model)[0])
    if PALM_PADS if palms is None else palms:
        palms = [g for g in range(model.ngeom) if "palm" in model.geom(g).name and (model.geom_contype[g] or model.geom_conaffinity[g])]
        if sorted(model.geom(g).name[0] for g in palms) != ["l", "r"]:
            raise ValueError("The model does not have one colliding palm per hand")
        geoms += palms
    return geoms


def apply_hand_gaps(model, layout_of):
    """A copy of the model with the soft skin and room for joint friction; the model itself when neither is on."""
    skin, friction, spring = finger_skin(), DomainConfig().joint_friction_deg, finger_spring()
    little, damping, table = little_spring(), finger_damping(), spring_table()
    if skin is None and friction is None and spring is None and little is None and damping is None and FINGER_PADS is None and table is None:
        return model
    model = copy.copy(model)
    layout = layout_of(model)
    actuators, dofs = np.asarray(layout.actuator_ids), np.asarray(layout.finger_qvel)
    if skin is not None:
        surface, depth_mm = skin
        geoms = list(finger_geoms(model)[0])
        if not (model.geom_priority[geoms] == 1).all():
            raise ValueError("The finger geoms do not decide the contact softness")
        model.geom_solimp[geoms, 0], model.geom_solimp[geoms, 2] = surface, .001 * depth_mm
    if FINGER_PADS is not None:  # more rows per contact; the values per world are set by set_domain
        geoms = pad_geoms(model)
        if not (model.geom_priority[geoms] == 1).all():
            raise ValueError("The finger geoms do not decide the contact friction")
        model.geom_condim[geoms] = 6 if FINGER_PADS[3] > 0. else 4
        model.geom_friction[geoms, 1:] = .0005 * (FINGER_PADS[0] + FINGER_PADS[1]), .0005 * (FINGER_PADS[2] + FINGER_PADS[3])
    for pull, which in ((spring, slice(0, None, 4)), (little, slice(17, None, 20))):  # ten root joints; two sideways joints of the little fingers
        if pull is None:
            continue
        slope, rest = pull
        joints = model.dof_jntid[dofs[which]]
        if not np.allclose(model.jnt_stiffness[joints], 0.):
            raise ValueError("These finger joints already have a spring")
        model.jnt_stiffness[joints] = slope * model.actuator_gainprm[actuators[which], 0]
        model.qpos_spring[model.jnt_qposadr[joints]] = np.radians(rest)
    if table is not None:
        joints = model.dof_jntid[dofs]
        free = model.jnt_stiffness[joints] == 0.
        model.jnt_stiffness[joints[free]] = (table[0] * model.actuator_gainprm[actuators, 0])[free]
        model.qpos_spring[model.jnt_qposadr[joints[free]]] = np.radians(table[1])[free]
    if damping is not None:
        model.actuator_biasprm[actuators, 2] *= np.asarray(damping)
    if friction is not None:  # a value above 0 here reserves the constraint rows; set per world by set_domain
        model.dof_frictionloss[dofs] = np.radians(friction[1]) * model.actuator_gainprm[actuators, 0]
    return model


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

    # Gaps to the real hand (chris, 2026-12-24), training only; all off by default.
    # "LO,HI": sliding friction of every finger on its own (and of the palms), uniform per episode; replaces the common friction factor.
    finger_friction: tuple | None = _range("DEXGYM_FINGER_FRICTION")
    # "LO,HI": one more factor on the friction of all fingers together, uniform per episode. The replays of the robot runs need 2 to 3 times the
    # friction measured by tilting (glove holding on to the block, 2026-12-24); all fingers of one glove hold better or worse together.
    finger_grip: tuple | None = _range("DEXGYM_FINGER_GRIP")
    # "LO,HI": dry friction of every finger joint as the command error in deg that just moves it (robot: 0.2 to 1.3, from motor currents).
    joint_friction_deg: tuple | None = _range("DEXGYM_JOINT_FRICTION")
    # "LO,HI": stiffness of every finger on its own, x nominal, uniform per episode (robot: 0.3 to 1.0 at the root joints, mostly below 0.6).
    # "LO,HI,LO,HI": another range for the right hand (the two-arm exam's hands, 2026-12-26: left 0.6 to 1.2, right 1.2 to 2.8, its thumb around 2.2).
    finger_stiffness: tuple | None = _range("DEXGYM_FINGER_STIFFNESS")
    motor_amps: float | None = float(os.environ.get("DEXGYM_MOTOR_AMPS", 0.)) or None  # current limit of the finger motors, see AMPS_PER_RAD

    def __post_init__(self):
        if self.block_edges_mm is not None and not all(-5. <= x <= 0. for x in self.block_edges_mm):
            raise ValueError("DEXGYM_BLOCK_EDGES may only make the block smaller, by at most 5 mm")
        k = self.finger_stiffness
        if k is not None and not (len(k) in (2, 4) and all(0. < lo <= hi <= 4. for lo, hi in zip(k[::2], k[1::2]))):
            raise ValueError("DEXGYM_FINGER_STIFFNESS needs LO,HI or LO,HI,LO,HI above 0 and up to 4")
        if self.glove_mm is not None and not (len(self.glove_mm) == 2 and 0. <= self.glove_mm[0] <= self.glove_mm[1] <= 4.):
            raise ValueError("DEXGYM_GLOVE_MM needs LO,HI within 0 to 4 mm")

    def to_dict(self):
        values = asdict(self)
        if self.block_edges_mm is None:
            del values["block_edges_mm"]
        if self.glove_mm is None:
            del values["glove_mm"]
        for name in ("finger_friction", "finger_grip", "joint_friction_deg", "finger_stiffness", "motor_amps"):
            if values[name] is None:
                del values[name]
        for name, value in (("finger_skin", finger_skin()), ("finger_spring", finger_spring()), ("little_spring", little_spring()), ("finger_damping", finger_damping()), ("finger_pads", FINGER_PADS), ("gap_ramp", _range("DEXGYM_GAP_RAMP")), ("finger_slip", FINGER_SLIP), ("finger_slip_free", None if FINGER_SLIP_FREE is None else (FINGER_SLIP_FREE,)), ("skin_range", SKIN_RANGE), ("spring_spread", SPRING_SPREAD)):
            if value is not None:
                values[name] = list(value)
        if tuple(SKIN_DRAW) != (0., 1.):
            values["skin_draw"] = list(SKIN_DRAW)
        if WHOLE_HAND_STRENGTH > 0.:
            values["whole_hand_strength"] = WHOLE_HAND_STRENGTH
        if PALM_PADS:
            values["palm_pads"] = True
        if SKIN_TIME is not None:
            values["skin_time"] = list(SKIN_TIME)
        if BLOCK_COM:
            values["block_com_mm"] = BLOCK_COM
        for name, on in (("palm_skin", PALM_SKIN), ("spread_all", SPREAD_ALL)):
            if on:
                values[name] = True
        if (table := spring_table()) is not None:
            values["spring_table"] = [x.tolist() for x in table]
        if WM_HAND_CONTEXT:
            values["world_model_hand_context"] = True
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
        self.gap = gap_level(0)  # finger friction, joint friction and finger stiffness go from what was trained before (0) to their ranges (1)
        self.finger_stiffness = None  # factor of every finger per world, with DEXGYM_FINGER_STIFFNESS
        self.finger_friction = None  # friction factor of every finger per world, with DEXGYM_FINGER_FRICTION
        self.block_com = None        # (worlds, 3): center of mass of the block in its own frame in m, with DEXGYM_BLOCK_COM
        self.skin_time = None        # contact time constant of the pads in s per world, with DEXGYM_SKIN_TIME
        self.skin_hardness = None    # 0 (soft) to 1 (hard) per world, with DEXGYM_SKIN_RANGE
        self.pads = None             # (worlds, 2): resistance to turning and rolling in m, with DEXGYM_FINGER_PADS
        self.spring = None           # (worlds, 24): spread of the glove springs of ten root and two little-finger joints, with DEXGYM_SPRING_SPREAD
        self.joint_friction = None   # rad of command error per joint and world, with DEXGYM_JOINT_FRICTION
        self.slip_left = self.slip_factor = None  # controls left and friction factor of every finger's present slip, with DEXGYM_FINGER_SLIP
        self.slip_rate = None  # (worlds, 1): this episode's rate as a share of RATE, with DEXGYM_FINGER_SLIP_FREE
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
        if self.fixed is None and self.config.finger_friction is not None:
            lo, hi = (easy + self.gap * (full - easy) for easy, full in zip(EASY_FRICTION, self.config.finger_friction))
            draw = (lo + (hi - lo) * torch.rand((n, 10), generator=env.rng, device=env.device)) / HAND_FRICTION
            if self.config.finger_grip is not None:
                lo, hi, *power = self.config.finger_grip  # a third value below 1 draws high factors more often
                u = torch.rand((n, 1), generator=env.rng, device=env.device) ** (power[0] if power else 1.)
                draw = draw * (1. + self.gap * (lo - 1. + (hi - lo) * u))
            fresh[:, 0] = draw.mean(dim=-1)  # the palms, and what the world model is told
            self.finger_friction = draw if self.finger_friction is None else torch.where(mask[:, None], draw, self.finger_friction)
        if self.slip_left is not None:
            self.slip_left = torch.where(mask[:, None], 0, self.slip_left)
            if self.slip_rate is not None:
                self.slip_rate = torch.where(mask[:, None], self._slip_rate(env), self.slip_rate)
        if self.config.joint_friction_deg is not None:
            lo, hi = self.config.joint_friction_deg
            draw = torch.rand((n, 40), generator=env.rng, device=env.device)
            draw = self.gap * torch.deg2rad(lo + (hi - lo) * draw)
            self.joint_friction = draw if self.joint_friction is None else torch.where(mask[:, None], draw, self.joint_friction)
        if self.config.finger_stiffness is not None:
            lo, hi = self.config.finger_stiffness[:2]
            if len(self.config.finger_stiffness) == 4:  # "LO,HI,LO,HI": left hand, right hand
                lo, hi = (torch.tensor(self.config.finger_stiffness[i::2], device=env.device).repeat_interleave(5) for i in (0, 1))
            u = torch.rand((n, 10), generator=env.rng, device=env.device)
            if WHOLE_HAND_STRENGTH > 0.:
                pick = torch.rand((n, 2), generator=env.rng, device=env.device)
                u = torch.where(pick[:, :1] < WHOLE_HAND_STRENGTH, (pick[:, 1:] + .25 * (u - .5)).clamp(0., 1.), u)
            draw = lo + (hi - lo) * u
            draw = 1. + self.gap * (draw - 1.)
            self.finger_stiffness = draw if self.finger_stiffness is None else torch.where(mask[:, None], draw, self.finger_stiffness)
        if SPRING_SPREAD is not None:
            draw = self.gap * (2. * torch.rand((n, 2 * len(spring_order())), generator=env.rng, device=env.device) - 1.)
            self.spring = draw if self.spring is None else torch.where(mask[:, None], draw, self.spring)
        if SKIN_RANGE is not None:
            draw = self.gap * (SKIN_DRAW[0] + (SKIN_DRAW[1] - SKIN_DRAW[0]) * torch.rand(n, generator=env.rng, device=env.device))
            self.skin_hardness = draw if self.skin_hardness is None else torch.where(mask, draw, self.skin_hardness)
        if SKIN_TIME is not None:
            draw = .02 + self.gap * (SKIN_TIME[0] + (SKIN_TIME[1] - SKIN_TIME[0]) * torch.rand(n, generator=env.rng, device=env.device) - .02)
            self.skin_time = draw if self.skin_time is None else torch.where(mask, draw, self.skin_time)
        if BLOCK_COM:
            draw = .001 * BLOCK_COM * (self.gap if self.fixed is None else 0.) * (2. * torch.rand((n, 3), generator=env.rng, device=env.device) - 1.)
            self.block_com = draw if self.block_com is None else torch.where(mask[:, None], draw, self.block_com)
        if FINGER_PADS is not None:
            lo, hi = (torch.tensor(FINGER_PADS[i::2], device=env.device) for i in (0, 1))
            u = .5 if self.fixed is not None else torch.rand((n, 2), generator=env.rng, device=env.device)
            draw = (.001 * (self.gap if self.fixed is None else 1.) * (lo + (hi - lo) * u)).expand(n, 2).clamp_min(1e-5)
            self.pads = draw if self.pads is None else torch.where(mask[:, None], draw, self.pads)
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
            env.batch.set_domain(self.factors, **self.hand())
            if self.block_edges is not None:
                env.batch.set_block_edges(self.block_edges, 0. if self.config.glove_mm is None else 2. * self.config.glove_mm[1])

    def friction_now(self):
        """Friction factor of every finger at this moment, (worlds, 10)."""
        return self.finger_friction if self.slip_left is None else self.finger_friction * torch.where(self.slip_left > 0, self.slip_factor, 1.)

    def _slip_rate(self, env):
        u = torch.rand((env.num_envs, 2), generator=env.rng, device=env.device)
        return torch.where(u[:, :1] < FINGER_SLIP_FREE, 0., u[:, 1:])

    def slip(self, env):
        """Fingers that lose their hold for a moment; called after every control step, so sim_context and the next step see the same friction."""
        if FINGER_SLIP is None or self.fixed is not None or self.finger_friction is None:
            return
        from .mdp import CONTROL_DT

        rate, shortest, longest, low, high = FINGER_SLIP
        uniform = lambda: torch.rand(self.finger_friction.shape, generator=env.rng, device=env.device)
        if self.slip_left is None:
            self.slip_left = torch.zeros(self.finger_friction.shape, dtype=torch.long, device=env.device)
            self.slip_factor = torch.ones_like(self.finger_friction)
            if FINGER_SLIP_FREE is not None:
                self.slip_rate = self._slip_rate(env)
        left = (self.slip_left - 1).clamp_min(0)
        start = (left == 0) & (uniform() < rate * CONTROL_DT * self.gap * (1. if self.slip_rate is None else self.slip_rate))
        self.slip_factor = torch.where(start, low + (high - low) * uniform(), self.slip_factor)
        self.slip_left = torch.where(start, ((shortest + (longest - shortest) * uniform()) / CONTROL_DT).round().long().clamp_min(1), left)
        env.batch.set_finger_friction(self.friction_now())

    def hand(self):
        """The gaps to the real hand of the running episodes, for set_domain."""
        out = {name: getattr(self, name) for name in ("finger_friction", "joint_friction", "finger_stiffness") if getattr(self, name) is not None}
        if self.finger_friction is not None:
            out["finger_friction"] = self.friction_now()
        if self.pads is not None:
            out["pads"] = self.pads
        if self.spring is not None:
            factor, degrees = SPRING_SPREAD
            half = self.spring.shape[1] // 2
            out["spring"] = (1. + factor * self.spring[:, :half], torch.deg2rad(degrees * self.spring[:, half:]))
        if self.skin_time is not None:
            out["skin_time"] = self.skin_time
        if self.block_com is not None:
            out["block_com"] = self.block_com
        if self.skin_hardness is not None:
            soft, hard = (torch.tensor((d, .001 * mm), device=self.factors.device) for d, mm in (SKIN_RANGE[:2], SKIN_RANGE[2:]))
            out["skin"] = torch.lerp(soft, hard, self.skin_hardness[:, None])
        if self.config.motor_amps is not None:
            out["motor_rad"] = self.config.motor_amps / torch.tensor(AMPS_PER_RAD, device=self.factors.device).repeat(10)
        return out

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
        if WM_HAND_CONTEXT:  # each about 0 to 2 in size, 0 for the nominal hand
            if TEACHER_OBS or any(x is None for x in (self.finger_stiffness, self.finger_friction, self.joint_friction)):
                raise ValueError("DEXGYM_WM_HAND_CONTEXT needs all three hand gaps and no Teacher observation")
            extra = (2. * (1. - self.finger_stiffness), 5. * (HAND_FRICTION * self.friction_now() - .5), torch.rad2deg(self.joint_friction))
            if SKIN_RANGE is not None:
                closer = torch.zeros_like(self.skin_hardness) if self.block_edges is None else .5 * self.block_edges[:, 0]
                extra = (*extra, torch.stack((self.skin_hardness, closer), dim=-1))
        return torch.cat((gravity, base[:1] * mass, base[1:4] * mass, base[4:7] * friction, *extra), dim=-1)
