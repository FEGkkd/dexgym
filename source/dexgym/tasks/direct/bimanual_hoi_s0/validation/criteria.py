"""Acceptance thresholds fixed before executing the V1-A fixtures."""

LIMITS = {
    "A01": {"geometry_m": 1e-6},
    "A02": {"relative_mass": 1e-4, "com_m": 1e-6, "relative_inertia": 1e-4},
    "A03": {"position_m": 0.002, "speed_mps": 0.02, "angle_deg": 0.05,
            "torque_relative_velocity": 0.035},
    "A04": {"tip_fk_m": 0.0001},
    "A05": {"direction_rad": 0.001, "other_side_rad": 1e-4, "limit_rad": 0.01,
            "torque_nm": 1e-4},
    "A06": {"position_m": 0.0001, "angle_deg": 0.1, "linear_mps": 0.01,
            "angular_radps": 0.1},
    "A07": {"position_m": 0.0001, "angle_deg": 0.1, "linear_mps": 0.015,
            "angular_radps": 0.15, "substeps": 10, "physics_dt_s": 0.002},
    "A08": {"normal_unit_error": 1e-4, "maximum_overlap_m": 0.01},
    "A09": {"push_mps": 0.015, "turn_mps": 0.005, "tangent_mps": 0.002,
            "no_contact_mps": 1e-4, "maximum_speed_mps": 2.5,
            "maximum_overlap_m": 0.01},
    "A10": {"release_vz_error_mps": 0.02, "maximum_overlap_m": 0.01,
            "maximum_speed_mps": 2.5},
    "A11": {"wrist_m": 0.0001, "wrist_deg": 0.1, "joint_rad": 0.01,
            "cube_m": 0.002, "cube_deg": 2.0, "fk_m": 0.0001,
            "contact_overlap_m": 0.01, "maximum_speed_mps": 2.5},
    "A12": {"reset_accuracy": 2e-6, "isolation_accuracy": 1e-8,
            "smoke_cycles": 500},
}

SEED = 1201
DT = 0.002
CONTROL_DT = 0.020
SUBSTEPS = 10


def result(test, checks, measured):
    return {
        "status": "PASS" if all(checks.values()) else "FAIL",
        "checks": {name: bool(ok) for name, ok in checks.items()},
        "measured": measured,
        "thresholds": LIMITS[test],
    }
