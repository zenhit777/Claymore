#!/usr/bin/env python3
"""Regression tests for the issue #57 G5 candidate-bound derivation."""

from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path


MODULE_PATH = Path(__file__).with_name("g5_bounds.py")
SPEC = importlib.util.spec_from_file_location("g5_bounds", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
G5 = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(G5)


class G5BoundsTests(unittest.TestCase):
    def test_terminal_top10_overlap_has_a_relative_candidate(self) -> None:
        report = {
            "envelope": {
                "worst_deviation": {
                    "expert_set_divergence": 0.25,
                    "terminal_top1_disagreement": 0.125,
                    "terminal_top10_disagreement": 0.375,
                    "max_state_rel_l2": 0.5,
                }
            },
            "prompts": [
                {
                    "prompt": "P0",
                    "variants": [
                        {
                            "variant": "baseline",
                            "min_layer_expert_jaccard": 0.75,
                            "per_layer_state": [
                                {
                                    "layer": 0,
                                    "conv_rel_l2": 0.25,
                                    "ssm_rel_l2": 0.125,
                                    "kv_keys_rel_l2": 0.5,
                                    "kv_values_rel_l2": 0.125,
                                }
                            ],
                        }
                    ],
                }
            ],
        }

        candidates, escalations = G5.collect(report)

        self.assertNotIn("terminal_top10_disagreement", escalations)
        self.assertEqual(
            candidates["terminal_top10_disagreement"]["candidate_bound"], 0.5
        )
        self.assertEqual(
            candidates["terminal_top10_disagreement"]["notation"], "2^-1"
        )

    def test_terminal_top10_envelope_at_one_is_escalated(self) -> None:
        report = {
            "envelope": {
                "worst_deviation": {
                    "expert_set_divergence": 0.25,
                    "terminal_top1_disagreement": 0.125,
                    "terminal_top10_disagreement": 1.0,
                    "max_state_rel_l2": 0.5,
                }
            },
            "prompts": [
                {
                    "prompt": "P0",
                    "variants": [
                        {
                            "variant": "baseline",
                            "min_layer_expert_jaccard": 0.75,
                            "per_layer_state": [
                                {
                                    "layer": 0,
                                    "conv_rel_l2": 0.25,
                                    "ssm_rel_l2": 0.125,
                                    "kv_keys_rel_l2": 0.5,
                                    "kv_values_rel_l2": 0.125,
                                }
                            ],
                        }
                    ],
                }
            ],
        }

        candidates, escalations = G5.collect(report)

        self.assertNotIn("terminal_top10_disagreement", candidates)
        self.assertIn("terminal_top10_disagreement", escalations)
        self.assertTrue(escalations["terminal_top10_disagreement"]["escalate"])


if __name__ == "__main__":
    unittest.main()
