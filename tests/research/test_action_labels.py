"""Focused CPU checks against the pinned OpenVLA-OFT action convention."""

import json
from pathlib import Path
import unittest

from scripts.research.data.action_labels import (
    BIN_CENTERS, CHUNK_SIZE, VOCAB_SIZE, chunk_labels, decode_tokens, encode_action,
    simulator_to_policy_action,
)


ROOT = Path(__file__).resolve().parents[2]


class ActionLabelsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        candidates = sorted((ROOT / "outputs/research/R0").glob("r0-1-*/structure.json"))
        if len(candidates) != 1:
            raise AssertionError("Expected one pinned R0-1 structure record")
        policy = json.loads(candidates[0].read_text())["policies"]["grpo"]
        cls.stats = policy["checkpoint"]["config"]["norm_stats"]["libero_130_no_noops_trajall"]["action"]

    def test_checkpoint_mask_and_gripper_inverse(self):
        self.assertEqual(self.stats["mask"], [True] * 6 + [False])
        self.assertEqual(simulator_to_policy_action((0,) * 6 + (-1,))[-1], 1)
        self.assertEqual(simulator_to_policy_action((0,) * 6 + (1,))[-1], 0)
        for raw, expected in [(-1, -1), (1, 1)]:
            token = encode_action((0,) * 6 + (raw,), self.stats)
            decoded = decode_tokens(token, self.stats)
            executed = -(1 if 2 * decoded[-1] - 1 > 0 else -1)
            self.assertEqual(executed, expected)

    def test_255_centers_and_256_admissible_ids(self):
        self.assertEqual(len(BIN_CENTERS), 255)
        self.assertEqual(BIN_CENTERS[127], 0)
        decoded = [decode_tokens((token,) * 7, self.stats)[-1]
                   for token in range(VOCAB_SIZE - 256, VOCAB_SIZE)]
        self.assertEqual(len(set(decoded)), 255)
        self.assertEqual(decoded[0], decoded[1])
        self.assertEqual(encode_action((0,) * 6 + (-1,), self.stats)[-1], 31744)
        self.assertEqual(encode_action((0,) * 6 + (1,), self.stats)[-1], 31872)

    def test_arm_round_trip_is_within_half_bin(self):
        action = tuple(
            lo + 0.37 * (hi - lo)
            for lo, hi in zip(self.stats["q01"][:6], self.stats["q99"][:6])
        ) + (-1,)
        decoded = decode_tokens(encode_action(action, self.stats), self.stats)
        for actual, reconstructed, lo, hi in zip(
            action[:6], decoded[:6], self.stats["q01"], self.stats["q99"]
        ):
            self.assertLessEqual(abs(actual - reconstructed), (hi - lo) / (2 * 255) + 1e-8)

    def test_chunk_order_and_terminal_mask(self):
        actions = [tuple([i] * 7) for i in range(10)]
        chunk, valid = chunk_labels(actions, 8)
        self.assertEqual(len(chunk), CHUNK_SIZE)
        self.assertEqual([row[0] for row in chunk], [8, 9, 9, 9, 9, 9, 9, 9])
        self.assertEqual(valid, (True,) * 14 + (False,) * 42)


if __name__ == "__main__":
    unittest.main()
