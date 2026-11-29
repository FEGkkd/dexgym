"""Static finger-only clearance projection for post-Wuji SDK diagnostics."""

from itertools import islice
from time import perf_counter
import warnings

import mujoco
import numpy as np
from scipy.optimize import differential_evolution, minimize

from dexgym.tasks.direct.wholebody_s05.p02.model import COUPLING_LIMIT
from dexgym.tasks.direct.wholebody_s05.v1.task.native_sweep import GAP_REPORT_CAP_M, NativeSweep


ARM_AXES = 14
JOINTS = 54
ZERO_THRESHOLD_MM = 0.0
HARD_MAX_JOINT_DELTA_DEG = 5.0
MAX_WARM_STARTS = 5
JOINT_TOLERANCE_RAD = 2e-6
CONTACT_TOLERANCE_M = 1e-9
HARD_MAX_JOINT_DELTA_RAD = np.deg2rad(HARD_MAX_JOINT_DELTA_DEG)


class HandZeroProjection:
    """Project canonical float32 poses on the caller's verified MuJoCo model.

    Use one instance per worker. The returned pose is a static diagnostic
    candidate. `warm_starts` contains recent accepted joint deltas in radians,
    newest first, from the same source trajectory.
    """

    def __init__(self, robot):
        if tuple(map(len, robot.groups)) != (7, 7, 20, 20):
            raise ValueError("Expected the canonical two-arm, two-Wuji joint layout")
        if np.any(robot.coupling[:, ARM_AXES:] != 0):
            raise ValueError("Expected wrist coupling to depend only on the fixed arm axes")
        self.robot = robot
        self.model = robot.model
        self.sweep = NativeSweep(robot)
        self.kinematics = mujoco.MjData(self.model)
        self.contacts = mujoco.MjData(self.model)
        self.low, self.high = robot.bounds.T
        self.max_pair_displacement = self.sweep.weights[:, ARM_AXES:].sum(axis=1) * HARD_MAX_JOINT_DELTA_RAD
        self.pairs = tuple(zip(map(int, self.sweep.a), map(int, self.sweep.b), strict=True))
        self.pair_names = tuple(
            " / ".join(self.model.geom(geom).name or f"geom {geom}" for geom in pair)
            for pair in self.pairs
        )
        finger_axis = {joint.id: axis for axis, joint in enumerate(robot.joints) if axis >= ARM_AXES}
        body_axes = [set()]
        for body in range(1, self.model.nbody):
            parent = int(self.model.body_parentid[body])
            first = int(self.model.body_jntadr[body])
            joints = range(first, first + int(self.model.body_jntnum[body]))
            body_axes.append(body_axes[parent] | {finger_axis[j] for j in joints if j in finger_axis})
        geom_axes = [body_axes[body] for body in self.model.geom_bodyid]
        # A shared ancestor rotates both colliders together and cannot change their distance.
        self.affected = tuple(geom_axes[a] ^ geom_axes[b] for a, b in self.pairs)

    def _distances(self, q):
        return self.sweep.pair_distances(q, cap=GAP_REPORT_CAP_M)

    def _minimum(self, distances):
        index = int(np.argmin(distances))
        gap = float(distances[index])
        if not np.isfinite(gap):
            return None, self.pair_names[index]
        return 1000 * gap, self.pair_names[index] if gap < GAP_REPORT_CAP_M else None

    def _joint_and_coupling_margins(self, q):
        joint = float(min(np.min(q - self.low), np.min(self.high - q)))
        coupling = float(np.min(COUPLING_LIMIT - self.robot.coupling @ q))
        return joint, coupling

    def _contact_minimum(self, q):
        data = self.contacts
        data.qpos[self.robot.q_indices] = q
        mujoco.mj_fwdPosition(self.model, data)
        distances = data.contact.dist[:data.ncon]
        if not np.isfinite(distances).all():
            return None
        return float(min(0.0, np.min(distances, initial=0.0)))

    def _tip_positions(self, q):
        self.kinematics.qpos[self.robot.q_indices] = q
        mujoco.mj_kinematics(self.model, self.kinematics)
        return self.kinematics.site_xpos[self.robot.tip_ids].copy()

    def _float32_check(self, q, nominal, distances):
        if (not np.isfinite(q).all() or not np.array_equal(q[:ARM_AXES], nominal[:ARM_AXES])
                or np.max(np.abs(q - nominal)) > HARD_MAX_JOINT_DELTA_RAD
                or not np.all(distances >= ZERO_THRESHOLD_MM / 1000)):
            return None
        margins = self._joint_and_coupling_margins(q)
        if min(margins) < -JOINT_TOLERANCE_RAD:
            return None
        contact = self._contact_minimum(q)
        if contact is None or contact < -CONTACT_TOLERANCE_M:
            return None
        return (*margins, contact)

    def _search_problem(self, nominal, distances, active, bound_deg, near_m):
        axes = sorted(set().union(*(self.affected[k] for k in active)))
        axis_set = set(axes)
        pairs = [self.pairs[k] for k in sorted(active | {
            k for k in np.flatnonzero(distances < near_m) if self.affected[k] & axis_set
        })]
        nominal_angles = nominal[axes]
        bound_rad = np.deg2rad(bound_deg)
        low = np.maximum(self.low[axes], nominal_angles - bound_rad)
        high = np.minimum(self.high[axes], nominal_angles + bound_rad)
        rounded_low, rounded_high = low.astype(np.float32), high.astype(np.float32)
        # Round toward the interior so serialization cannot push an endpoint beyond its bound.
        low = np.where(rounded_low < low, np.nextafter(rounded_low, np.float32(np.inf)), rounded_low)
        high = np.where(rounded_high > high, np.nextafter(rounded_high, np.float32(-np.inf)), rounded_high)
        low_deg = np.rad2deg(low.astype(np.float64) - nominal_angles)
        high_deg = np.rad2deg(high.astype(np.float64) - nominal_angles)
        bounds = list(zip(low_deg, high_deg, strict=True))

        def pose(delta_deg):
            q = nominal.copy()
            q[axes] += np.deg2rad(delta_deg)
            return q

        def gaps_mm(delta_deg):
            self.kinematics.qpos[self.robot.q_indices] = pose(delta_deg)
            mujoco.mj_kinematics(self.model, self.kinematics)
            return np.asarray([
                1000 * mujoco.mj_geomDistance(self.model, self.kinematics, a, b, .015, None)
                for a, b in pairs
            ])

        return axes, bounds, low_deg, high_deg, pose, gaps_mm

    def _local(self, nominal, distances, required, bound_deg, guesses):
        active = required.copy()
        for _ in range(3):
            axes, bounds, low, high, pose, gaps_mm = self._search_problem(
                nominal, distances, active, bound_deg, .00025,
            )
            new_pairs = set()
            seen = set()
            for guess in guesses:
                start = np.clip(np.rad2deg(guess[axes]), low, high)
                key = start.tobytes()
                if key in seen:
                    continue
                seen.add(key)
                # The small optimization target offsets storage error. Admission uses 0 mm.
                for target_mm, steps, tolerance, step_size in (
                    (1e-6, 36, 1e-9, .022), (.000121, 18, 1e-10, .012),
                ):
                    with warnings.catch_warnings():
                        warnings.filterwarnings("ignore", message="Values in x were outside bounds", category=RuntimeWarning)
                        result = minimize(
                            lambda x: .5 * np.dot(x, x), start, jac=lambda x: x, method="SLSQP",
                            bounds=bounds, constraints=[{"type": "ineq", "fun": lambda x: gaps_mm(x) - target_mm}],
                            options={"maxiter": steps, "ftol": tolerance, "eps": step_size},
                        )
                    if not np.isfinite(result.x).all():
                        break
                    trial = pose(result.x).astype(np.float32)
                    trial_distances = self._distances(trial)
                    checks = self._float32_check(trial, nominal, trial_distances)
                    if checks is not None:
                        return trial, trial_distances, checks
                    new_pairs.update(k for k in np.flatnonzero(trial_distances < 0) if self.affected[k])
                    # Only repeat the same solve when already within float32 rounding distance.
                    if abs(trial_distances.min()) >= 1e-7:
                        break
                    start = result.x
            new_pairs -= active
            if not new_pairs:
                break
            active.update(new_pairs)
        return None

    def _bounded_retry(self, nominal, distances, required, guesses):
        for bound_deg in (3.0, HARD_MAX_JOINT_DELTA_DEG):
            candidate = self._local(nominal, distances, required, bound_deg, guesses[1:])
            if candidate is not None:
                return candidate

        rng = np.random.default_rng(205)
        random_guesses = np.zeros((8, JOINTS))
        random_guesses[:, ARM_AXES:] = np.deg2rad(rng.uniform(-3.5, 3.5, (8, JOINTS - ARM_AXES)))
        for bound_deg in (3.0, HARD_MAX_JOINT_DELTA_DEG):
            candidate = self._local(nominal, distances, required, bound_deg, random_guesses)
            if candidate is not None:
                return candidate

        axes, bounds, _, _, pose, gaps_mm = self._search_problem(
            nominal, distances, required, HARD_MAX_JOINT_DELTA_DEG, .00055,
        )

        def merit(delta_deg):
            violations = np.minimum(gaps_mm(delta_deg) - .00015, 0)
            return np.dot(violations, violations) + .0000007 * np.dot(delta_deg, delta_deg)

        # Cap the population as a function of the affected dimension for the cohort run.
        result = differential_evolution(
            merit, bounds, maxiter=46, popsize=min(8, max(2, 96 // len(axes))), polish=False, seed=87,
        )
        polished = minimize(
            merit, result.x, method="L-BFGS-B", bounds=bounds, options={"maxiter": 50, "maxfun": 2000},
        )
        if np.isfinite(polished.fun) and polished.fun < result.fun:
            result = polished
        trial = pose(result.x).astype(np.float32)
        trial_distances = self._distances(trial)
        checks = self._float32_check(trial, nominal, trial_distances)
        refined = self._local(nominal, distances, required, HARD_MAX_JOINT_DELTA_DEG, [trial - nominal])
        if checks is None:
            return refined
        if refined is not None and np.linalg.norm(refined[0] - nominal) < np.linalg.norm(trial - nominal):
            return refined
        return trial, trial_distances, checks

    def project(self, q, *, warm_starts=()):
        """Return a checked float32 pose or None, plus a JSON-ready per-row ledger."""
        started = perf_counter()
        metrics = dict(
            before_gap_mm=None, after_gap_mm=None, before_pair=None, after_pair=None,
            max_joint_delta_deg=None, max_tip_shift_mm=None, joint_deltas_deg={},
            before_contact_min_mm=None, contact_min_mm=None,
            before_joint_margin_rad=None, after_joint_margin_rad=None,
            before_coupling_margin_rad=None, after_coupling_margin_rad=None,
        )

        def finish(status, candidate=None):
            metrics.update(status=status, elapsed_s=perf_counter() - started)
            return candidate, metrics

        try:
            nominal = np.asarray(q, dtype=np.float64)
        except (TypeError, ValueError):
            return finish("NO_VALID_NOMINAL")
        if nominal.shape != (JOINTS,) or not np.isfinite(nominal).all():
            return finish("NO_VALID_NOMINAL")
        with np.errstate(over="ignore"):
            original = nominal.astype(np.float32)
        if not np.array_equal(nominal, original):
            return finish("NONCANONICAL_NOMINAL_FLOAT32")
        joint, coupling = self._joint_and_coupling_margins(nominal)
        metrics.update(before_joint_margin_rad=joint, before_coupling_margin_rad=coupling)
        if min(joint, coupling) < -JOINT_TOLERANCE_RAD:
            return finish("ORIGINAL_JOINT_OR_COUPLING_INVALID")

        distances = self._distances(original)
        gap, pair = self._minimum(distances)
        metrics.update(before_gap_mm=gap, before_pair=pair)
        if gap is None:
            return finish("ORIGINAL_GEOMETRY_DISTANCE_INVALID")
        before_contact = self._contact_minimum(original)
        if before_contact is not None:
            metrics["before_contact_min_mm"] = before_contact * 1000
        if gap >= ZERO_THRESHOLD_MM:
            if before_contact is None or before_contact < -CONTACT_TOLERANCE_M:
                return finish("ORIGINAL_NONNEGATIVE_OTHER_STATIC_CHECK_FAILED")
            metrics.update(
                after_gap_mm=gap, after_pair=pair, max_joint_delta_deg=0.0, max_tip_shift_mm=0.0,
                contact_min_mm=before_contact * 1000, after_joint_margin_rad=joint,
                after_coupling_margin_rad=coupling,
            )
            return finish("ORIGINAL_NONNEGATIVE", original)

        required = set(np.flatnonzero(distances < 0))
        if any(not self.affected[k] for k in required):
            return finish("PENETRATION_OUTSIDE_HAND_DOF")
        # Use the whole-sweep displacement bound only to reject provably unreachable rows early.
        if np.any(distances + self.max_pair_displacement < -1e-8):
            return finish("PENETRATION_EXCEEDS_5_DEG_BOUND")
        guesses = [np.asarray(hint, dtype=np.float64) for hint in islice(warm_starts, MAX_WARM_STARTS)]
        guesses = [hint for hint in guesses if hint.shape == nominal.shape and np.isfinite(hint).all()]
        starts = [np.zeros(JOINTS), *guesses[:1]]
        for bound_deg in (3.0, HARD_MAX_JOINT_DELTA_DEG):
            solved = self._local(nominal, distances, required, bound_deg, starts)
            if solved is not None:
                status = f"REPAIRED_WITHIN_{bound_deg:g}_DEG"
                break
        else:
            solved = self._bounded_retry(nominal, distances, required, guesses)
            status = "REPAIRED_BOUNDED_RETRY"
        if solved is None:
            return finish("UNRESOLVED_WITHIN_5_DEG")

        candidate, after_distances, (joint, coupling, contact) = solved
        after_gap, after_pair = self._minimum(after_distances)
        delta = np.rad2deg(candidate - nominal)
        tip_delta = self._tip_positions(candidate) - self._tip_positions(original)
        metrics.update(
            after_gap_mm=after_gap, after_pair=after_pair, contact_min_mm=contact * 1000,
            after_joint_margin_rad=joint, after_coupling_margin_rad=coupling,
            max_joint_delta_deg=float(np.max(np.abs(delta))),
            max_tip_shift_mm=float(1000 * np.linalg.norm(tip_delta, axis=-1).max()),
            joint_deltas_deg={self.robot.names[k]: float(delta[k]) for k in np.flatnonzero(delta)},
        )
        return finish(status, candidate)
