"""Causality checks for the Root05 native hand driver and signed 50 Hz ledger."""

from collections import deque
import json
import unittest

from build_native_rmb_root05 import RecordedHands, ZOH_NS, at_signed, partner


def event(side, tick, sequence, published=True):
    raw = {"side": side, "receive_ns": tick, "source_index": f"{side}/{sequence}",
           "source_instance": side, "writer_sequence": sequence, "collector_mono_ns": 100 + tick,
           "sdk_source_stamp_raw": 10, "manus_header_ns": 1000, "asset_sha256": "asset", "topology_id": "topology"}
    native = {**raw, "published": published, "raw_rad": [sequence] * 20, "filtered_rad": [sequence] * 20}
    return json.dumps(native), json.dumps({"event": raw, "storage_partition": f"{sequence % 2}", "validity": {}})


class Driver:
    def __init__(self):
        self.calls = []

    def receive(self, side, source, receipt, sequence, command):
        self.calls.append((side, source, receipt, sequence, command[0]))
        return command[0] != 3


class NativeCandidateTests(unittest.TestCase):
    def test_signed_sample_excludes_future_feedback_and_accepts_nearest_causal_endpoint(self):
        signed = 20_000_004
        before = {"available_ns": 18_001_000}
        after = {"available_ns": 20_001_000}
        samples = deque([before, after])
        self.assertIs(at_signed(samples, signed, "available_ns"), before)
        self.assertIs(at_signed(samples, after["available_ns"], "available_ns"), after)
        self.assertIsNone(at_signed(samples, after["available_ns"] + ZOH_NS, "available_ns"))

    def test_native_callbacks_are_causal_and_driver_sequence_spans_partitions(self):
        native, original = zip(event("left", 1, 1), event("left", 2, 2, published=False),
                               event("right", 3, 1), event("left", 4, 3), event("left", 5, 4), strict=True)
        stream = RecordedHands(native, original)
        driver = Driver()
        stream.consume(0, driver)
        self.assertEqual(driver.calls, [])
        stream.consume(3, driver)
        self.assertEqual(driver.calls, [(0, 1, 1, 1, 1), (1, 3, 3, 1, 1)])
        self.assertFalse(stream.consume(4, driver)[0]["driver_accepted"])
        self.assertEqual(stream.latest[0]["writer_sequence"], 3)
        self.assertEqual(stream.driver_accepted[0]["writer_sequence"], 1)
        self.assertTrue(stream.consume(5, driver)[0]["driver_accepted"])
        self.assertEqual(driver.calls[-1], (0, 5, 5, 3, 4))
        self.assertEqual(stream.latest[0]["storage_partition"], "0")
        self.assertEqual(stream.count, {"left": 4, "right": 1})

    def test_signed_native_sample_binds_partition_and_preceding_grid(self):
        row = {"partition": "source/part-2", "partition_tick": 4, "tick_ns": 80_000_007,
               "zoh_cutoff_ns": 80_000_000, "hands": [1, 2]}
        self.assertEqual(partner(row, "source/part-2", 4, 80_000_007), [1, 2])
        with self.assertRaisesRegex(ValueError, "original signed HMB row differ"):
            partner(row, "source/part-1", 4, 80_000_007)
        with self.assertRaisesRegex(ValueError, "wrong 500 Hz cutoff"):
            partner({**row, "zoh_cutoff_ns": 82_000_000}, "source/part-2", 4, 80_000_007)


if __name__ == "__main__":
    unittest.main()
