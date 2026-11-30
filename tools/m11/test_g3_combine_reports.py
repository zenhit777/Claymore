#!/usr/bin/env python3
"""Regression tests for the issue #57 G3 family merge.

The envelope that G5 turns into candidate bounds must be the union of every
admissible family that was really measured, and it may only ever be as wide as a
measurement that exists. These tests pin both directions: the union widens an
envelope when a family is more deviant, never when it is less, and a report that
cannot belong to the same campaign is refused instead of silently averaged in.
"""

from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path


MODULE_PATH = Path(__file__).with_name("g3_combine_reports.py")
SPEC = importlib.util.spec_from_file_location("g3_combine_reports", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
MERGE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MERGE)


def variant(label, *, jaccard, top1, overlap, state_max, layers=()):
    return {
        "variant": label,
        "mean_expert_jaccard": jaccard,
        "min_layer_expert_jaccard": jaccard,
        "terminal_top1_agreement": top1,
        "terminal_top10_mean_overlap": overlap,
        "max_state_rel_l2": state_max,
        "first_expert_flip_layer": None,
        "first_expert_flip_token": 0,
        "order_only_flips": 0,
        "per_layer_state": [
            {
                "layer": layer,
                "conv_rel_l2": state_max,
                "ssm_rel_l2": state_max,
                "kv_keys_rel_l2": state_max,
                "kv_values_rel_l2": state_max,
            }
            for layer in layers
        ],
    }


def report(variants_by_prompt, *, config_sha256="cfg", fixture_sha256="fix"):
    return {
        "issue": 57,
        "gate": "G3",
        "reference_kind": "claymore_cpu_production_path_vs_variant_rederivation",
        "config_sha256": config_sha256,
        "index_sha256": "idx",
        "prompt_fixture_sha256": fixture_sha256,
        "block_size": 16,
        "layers": 40,
        "hidden_size": 2048,
        "num_experts": 128,
        "variants": sorted(
            {v["variant"] for vs in variants_by_prompt.values() for v in vs}
        ),
        "prompts": [
            {
                "prompt": prompt_id,
                "tokens": 8,
                "prompt_sha256": f"sha-{prompt_id}",
                "variants": list(vs),
            }
            for prompt_id, vs in variants_by_prompt.items()
        ],
        "envelope": {
            "status": "proposed_unapproved",
            "note": "single family",
            "worst_deviation": MERGE.worst_deviation(
                [v for vs in variants_by_prompt.values() for v in vs]
            ),
        },
    }


class WorstDeviationTest(unittest.TestCase):
    def test_applies_the_harness_rule_exactly(self):
        envelope = MERGE.worst_deviation(
            [variant("v", jaccard=0.8, top1=0.5, overlap=6.0, state_max=0.25)]
        )
        self.assertAlmostEqual(envelope["expert_set_divergence"], 0.2)
        self.assertAlmostEqual(envelope["terminal_top1_disagreement"], 0.5)
        self.assertAlmostEqual(envelope["terminal_top10_disagreement"], 0.4)
        self.assertAlmostEqual(envelope["max_state_rel_l2"], 0.25)

    def test_takes_the_worst_across_variants(self):
        envelope = MERGE.worst_deviation(
            [
                variant("a", jaccard=0.9, top1=0.9, overlap=9.0, state_max=0.1),
                variant("b", jaccard=0.4, top1=0.3, overlap=3.0, state_max=0.7),
            ]
        )
        self.assertAlmostEqual(envelope["expert_set_divergence"], 0.6)
        self.assertAlmostEqual(envelope["terminal_top1_disagreement"], 0.7)
        self.assertAlmostEqual(envelope["max_state_rel_l2"], 0.7)


class CombineTest(unittest.TestCase):
    def test_union_widens_the_envelope_only_to_a_measured_value(self):
        first = report({"P0": [variant("router", jaccard=0.9, top1=0.9,
                                       overlap=9.0, state_max=0.1)]})
        second = report({"P0": [variant("layer0", jaccard=0.5, top1=0.4,
                                        overlap=4.0, state_max=0.6)]})
        combined = MERGE.combine([first, second])

        worst = combined["envelope"]["worst_deviation"]
        self.assertAlmostEqual(worst["expert_set_divergence"], 0.5)
        self.assertAlmostEqual(worst["max_state_rel_l2"], 0.6)
        self.assertEqual(
            [p["variants"][0]["variant"] for p in combined["prompts"]], ["router"]
        )
        self.assertEqual(len(combined["prompts"][0]["variants"]), 2)
        self.assertEqual(combined["variants"], ["layer0", "router"])

    def test_a_less_deviant_family_nearrows_nothing(self):
        first = report({"P0": [variant("router", jaccard=0.5, top1=0.4,
                                       overlap=4.0, state_max=0.6)]})
        second = report({"P0": [variant("order", jaccard=0.99, top1=0.99,
                                        overlap=9.9, state_max=0.01)]})
        combined = MERGE.combine([first, second])
        before = first["envelope"]["worst_deviation"]
        after = combined["envelope"]["worst_deviation"]
        for key, value in before.items():
            self.assertGreaterEqual(after[key], value)
        self.assertAlmostEqual(after["max_state_rel_l2"], before["max_state_rel_l2"])

    def test_prompts_are_matched_by_id_regardless_of_order(self):
        first = report({"P0": [variant("a", jaccard=0.9, top1=0.9, overlap=9.0,
                                       state_max=0.1)],
                        "P1": [variant("a", jaccard=0.8, top1=0.8, overlap=8.0,
                                       state_max=0.2)]})
        second = report({"P1": [variant("b", jaccard=0.3, top1=0.3, overlap=3.0,
                                        state_max=0.5)],
                         "P0": [variant("b", jaccard=0.7, top1=0.7, overlap=7.0,
                                        state_max=0.4)]})
        combined = MERGE.combine([first, second])
        self.assertEqual([p["prompt"] for p in combined["prompts"]], ["P0", "P1"])
        # P1 holds the more deviant `b` observation: the envelope must reflect it.
        self.assertAlmostEqual(
            combined["envelope"]["worst_deviation"]["max_state_rel_l2"], 0.5
        )

    def test_refuses_reports_from_different_checkpoints(self):
        first = report({"P0": [variant("a", jaccard=0.9, top1=0.9, overlap=9.0,
                                       state_max=0.1)]})
        second = report({"P0": [variant("b", jaccard=0.9, top1=0.9, overlap=9.0,
                                        state_max=0.1)]},
                        config_sha256="other-config")
        with self.assertRaises(ValueError):
            MERGE.combine([first, second])

    def test_refuses_reports_from_different_prompt_fixtures(self):
        first = report({"P0": [variant("a", jaccard=0.9, top1=0.9, overlap=9.0,
                                       state_max=0.1)]})
        second = report({"P0": [variant("b", jaccard=0.9, top1=0.9, overlap=9.0,
                                        state_max=0.1)]},
                        fixture_sha256="other-fixture")
        with self.assertRaises(ValueError):
            MERGE.combine([first, second])

    def test_refuses_mismatched_prompt_sets(self):
        first = report({"P0": [variant("a", jaccard=0.9, top1=0.9, overlap=9.0,
                                       state_max=0.1)]})
        second = report({"P7": [variant("b", jaccard=0.9, top1=0.9, overlap=9.0,
                                        state_max=0.1)]})
        with self.assertRaises(ValueError):
            MERGE.combine([first, second])

    def test_refuses_a_variant_label_measured_twice(self):
        # The same label in two reports would let one envelope entry stand for two
        # different runs.
        first = report({"P0": [variant("dup", jaccard=0.9, top1=0.9, overlap=9.0,
                                       state_max=0.1)]})
        second = report({"P0": [variant("dup", jaccard=0.5, top1=0.5, overlap=5.0,
                                        state_max=0.4)]})
        with self.assertRaises(ValueError):
            MERGE.combine([first, second])

    def test_envelope_status_stays_unapproved(self):
        first = report({"P0": [variant("a", jaccard=0.9, top1=0.9, overlap=9.0,
                                       state_max=0.1)]})
        second = report({"P0": [variant("b", jaccard=0.8, top1=0.8, overlap=8.0,
                                        state_max=0.2)]})
        combined = MERGE.combine([first, second])
        self.assertEqual(combined["envelope"]["status"], "proposed_unapproved")


if __name__ == "__main__":
    unittest.main()
