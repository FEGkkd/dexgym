"""Positive and negative controls for the offline readiness gate."""

import copy
import importlib.util
from pathlib import Path
import unittest


PATH = Path(__file__).resolve().parents[3] / "scripts/s0_5_campaign/pretraining_readiness.py"
SPEC = importlib.util.spec_from_file_location("pretraining_readiness", PATH)
gate = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(gate)


class ReadinessChecks(unittest.TestCase):
    def setUp(self):
        self.coverage = {
            name: row | {"active_54dof": (row["joint_valid"] * 85 + 99) // 100,
                         "eligible_five": (row["five_candidates"] * 70 + 99) // 100}
            for name, row in gate.SPLITS.items()
        }

    def test_original_split_thresholds(self):
        gate.check_coverage(self.coverage)
        for metric in ("active_54dof", "eligible_five"):
            with self.subTest(metric=metric):
                bad = copy.deepcopy(self.coverage)
                bad["Validation"][metric] -= 1
                with self.assertRaisesRegex(ValueError, "coverage below"):
                    gate.check_coverage(bad)

    def test_smaller_denominator_cannot_hide_failed_rows(self):
        bad = copy.deepcopy(self.coverage)
        bad["Train"]["joint_valid"] -= 1
        with self.assertRaisesRegex(ValueError, "denominators differ"):
            gate.check_coverage(bad)

    def test_split_overlap(self):
        roots = {"Train": list(range(24)), "Validation": list(range(24, 32))}
        gate.check_split_identity(roots)
        roots["Validation"][0] = 0
        with self.assertRaisesRegex(ValueError, "overlapping"):
            gate.check_split_identity(roots)

    def test_candidate_evidence_cannot_pass_formal_gate(self):
        report = {"schema": gate.SCHEMA, "training_authorized": False, "hardware_authorized": False,
                  "scope": "MUJOCO_SIMULATION_ONLY", "anatomical_wrist_palm": "UNKNOWN",
                  "design_sha256": {key: gate.digest(gate.REPO / path) for key, path in gate.DCR.items()},
                  "data_contract_approval": {key: "PENDING_HUMAN_REVIEW" for key in gate.DCR},
                  "status": "PRETRAINING_BLOCKED",
                  "gates": {f"G{i}": {"name": name, "status": "UNKNOWN", "qualification": "DIAGNOSTIC_ONLY",
                                     "reason": "Synthetic control", "evidence": []}
                            for i, name in enumerate(gate.GATES)}}
        self.assertEqual(len(gate.inspect_snapshot(gate.REPO, report)["blocking_gates"]), 14)
        report["gates"]["G5"]["status"] = "PASS"
        with self.assertRaisesRegex(ValueError, "Diagnostic evidence"):
            gate.inspect_snapshot(gate.REPO, report)

    def test_external_evidence_reference_rejected(self):
        with self.assertRaisesRegex(ValueError, "escaped root"):
            gate.sealed_path(gate.REPO, "../unrelated-evidence.json")


if __name__ == "__main__":
    unittest.main()
