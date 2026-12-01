#!/usr/bin/env python3
"""Regression tests for the issue #57 G5 candidate-bound derivation."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


MODULE_PATH = Path(__file__).with_name("g5_bounds.py")
SPEC = importlib.util.spec_from_file_location("g5_bounds", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
G5 = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(G5)


class G5BoundsTests(unittest.TestCase):
    @staticmethod
    def report(
        expert_set_divergence: float = 0.25,
        terminal_top1_disagreement: float = 0.125,
        terminal_top10_disagreement: float = 0.375,
        max_state_rel_l2: float = 0.5,
        min_layer_expert_jaccard: float = 0.75,
        deepest_state: float = 0.5,
    ) -> dict:
        """A minimal G3-shaped report: one prompt, one variant, one layer."""
        return {
            "envelope": {
                "worst_deviation": {
                    "expert_set_divergence": expert_set_divergence,
                    "terminal_top1_disagreement": terminal_top1_disagreement,
                    "terminal_top10_disagreement": terminal_top10_disagreement,
                    "max_state_rel_l2": max_state_rel_l2,
                }
            },
            "prompts": [
                {
                    "prompt": "P0",
                    "variants": [
                        {
                            "variant": "baseline",
                            "min_layer_expert_jaccard": min_layer_expert_jaccard,
                            "per_layer_state": [
                                {
                                    "layer": 0,
                                    "conv_rel_l2": deepest_state,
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

    # --- corrected rounding rule (architect decision, issue #57, 2026-11-30) ---
    # Round up to the next power of two **only** while the result stays strictly
    # below 1.0; otherwise the measured envelope is the bound, with no margin.
    # On metrics that are proportions capped by 1, a bound of 1.0 is vacuous: no
    # measurement can ever cross it, so it certifies nothing.

    def test_envelope_above_one_half_keeps_the_envelope_not_the_vacuous_one(self) -> None:
        candidates, escalations = G5.collect(
            self.report(terminal_top1_disagreement=0.75)
        )
        self.assertNotIn("terminal_top1_disagreement", escalations)
        entry = candidates["terminal_top1_disagreement"]
        self.assertEqual(entry["candidate_bound"], 0.75)
        self.assertLess(
            entry["candidate_bound"],
            1.0,
            "a bound of 1.0 on a proportion capped by 1 is empty: nothing can cross it",
        )
        self.assertIsNone(entry["exponent"], "the bound is not a power of two")

    def test_routing_layer_envelope_below_one_is_kept_without_margin(self) -> None:
        # The real G5 envelope: 1 - worst layer jaccard = 0.6954822954822955.
        candidates, _ = G5.collect(
            self.report(min_layer_expert_jaccard=0.3045177045177045)
        )
        entry = candidates["routing_layer_disagreement"]
        self.assertAlmostEqual(entry["candidate_bound"], 0.6954822954822955, places=15)
        self.assertLess(entry["candidate_bound"], 1.0)
        self.assertIsNone(entry["exponent"])

    def test_power_of_two_rounding_still_applies_below_one(self) -> None:
        # The rule is conditional, not abolished: an envelope of 0.3 still bounds
        # at 0.5 = 2^-1, which leaves a documented margin.
        candidates, _ = G5.collect(self.report(terminal_top10_disagreement=0.3))
        entry = candidates["terminal_top10_disagreement"]
        self.assertEqual(entry["candidate_bound"], 0.5)
        self.assertEqual(entry["exponent"], -1)
        self.assertEqual(entry["notation"], "2^-1")

    def test_state_envelope_above_one_half_is_a_bound_below_one(self) -> None:
        # The two state metrics stay unapproved, but a *candidate* must not be
        # published as 1.0 either: an unapproved vacuous bound is still vacuous.
        candidates, escalations = G5.collect(self.report(max_state_rel_l2=0.7033198623450125))
        self.assertNotIn("max_state_rel_l2", escalations)
        entry = candidates["max_state_rel_l2"]
        self.assertAlmostEqual(entry["candidate_bound"], 0.7033198623450125, places=15)
        self.assertLess(entry["candidate_bound"], 1.0)

    def test_approval_is_transcribed_only_on_the_derivation_it_was_written_for(self) -> None:
        # The four bounds the architect approved on 2026-11-30, on the fixture the
        # decision refers to (the reported envelopes): approval is transcribed.
        candidates, _ = G5.collect(self.report(
            expert_set_divergence=0.3466128316128314,
            terminal_top1_disagreement=0.75,
            terminal_top10_disagreement=0.65,
            max_state_rel_l2=0.7033198623450125,
            min_layer_expert_jaccard=0.3045177045177045,
            deepest_state=0.7033198623450125,
        ))
        G5.stamp_approval(candidates)
        for metric in (
            "expert_set_divergence",
            "terminal_top1_disagreement",
            "terminal_top10_disagreement",
            "routing_layer_disagreement",
        ):
            entry = candidates[metric]
            self.assertEqual(entry["status"], G5.APPROVED_STATUS, metric)
            self.assertEqual(entry["approved_bound"], entry["candidate_bound"], metric)
            self.assertEqual(entry["approved_reference"], G5.ARCHITECT_DECISION_REFERENCE, metric)
        # The two state metrics stay unapproved, with the reason recorded.
        for metric in ("max_state_rel_l2", "per_layer_state_rel_l2"):
            self.assertEqual(candidates[metric]["status"], G5.UNAPPROVED_STATUS, metric)
            self.assertIn("reason", candidates[metric])

    def test_approval_is_not_re_stamped_on_a_different_measurement(self) -> None:
        # A different fixture must not inherit a decision written for another one:
        # the guard withholds the approval and says why.
        candidates, _ = G5.collect(
            self.report(terminal_top1_disagreement=0.9, min_layer_expert_jaccard=0.3045177045177045)
        )
        G5.stamp_approval(candidates)
        entry = candidates["terminal_top1_disagreement"]
        self.assertEqual(entry["status"], G5.UNAPPROVED_STATUS)
        self.assertNotIn("approved_bound", entry)
        self.assertIn("re-derived", entry["reason"])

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

    # --- a bound may never fall below the envelope it derives from ---
    # Architect erratum on issue #57 (2026-11-30, rule 3): a bound < envelope is a
    # derivation error — the control violates its own bound — and the tool must
    # refuse it. The comparison runs on the doubles: two values that print
    # identically at six decimals are still ordered.

    def test_check_refuses_a_truncation_below_the_measured_envelope(self) -> None:
        # The exact case the erratum names: the decision table wrote the envelope
        # truncated to six decimals. The two values collide at six decimals yet the
        # truncation is strictly smaller as a double, so it must be refused.
        envelope = 0.6954822954822955
        truncated = 0.695482
        self.assertEqual(f"{truncated:.6f}", f"{envelope:.6f}",
                         "the reproduction case: identical at six-decimal display")
        self.assertLess(truncated, envelope)

        bounds = {
            "proposed_bounds": {
                "routing_layer_disagreement": {
                    "measured_envelope": envelope,
                    "candidate_bound": truncated,
                }
            },
            "escalations": {},
        }
        violations = G5.bounds_below_envelope(bounds)
        self.assertEqual(len(violations), 1)
        self.assertIn("routing_layer_disagreement", violations[0])

        # Caught through the approved_bound field too, not just candidate_bound.
        entry = bounds["proposed_bounds"]["routing_layer_disagreement"]
        del entry["candidate_bound"]
        entry["approved_bound"] = truncated
        self.assertEqual(len(G5.bounds_below_envelope(bounds)), 1)

        # The envelope itself is never a violation: the bound only has to be >= it.
        entry["approved_bound"] = envelope
        self.assertEqual(G5.bounds_below_envelope(bounds), [])

    def test_cli_check_accepts_the_fixture_and_refuses_a_truncated_bound(self) -> None:
        # End to end on the committed pair: the tool accepts the committed bounds
        # file, and refuses it once routing_layer_disagreement is hand-lowered to
        # its six-decimal display truncation — the collision the erratum forbids.
        root = Path(__file__).resolve().parents[2]
        report = root / "docs/audits/fixtures/issue57-g3-noise-floor-combined-2026-11-30.json"
        fixture = root / "docs/audits/fixtures/issue57-g5-bounds-combined-2026-11-30.json"
        accepted = subprocess.run(
            [sys.executable, str(MODULE_PATH), "--report", str(report),
             "--out", str(fixture), "--check"],
            capture_output=True, text=True,
        )
        self.assertEqual(accepted.returncode, 0, accepted.stderr)

        doc = json.loads(fixture.read_text(encoding="utf-8"))
        entry = doc["proposed_bounds"]["routing_layer_disagreement"]
        self.assertEqual(entry["measured_envelope"], 0.6954822954822955)
        entry["candidate_bound"] = 0.695482
        entry["approved_bound"] = 0.695482
        with tempfile.TemporaryDirectory() as tmp:
            tampered = Path(tmp) / "tampered-bounds.json"
            tampered.write_text(
                json.dumps(doc, sort_keys=True, indent=2) + "\n", encoding="utf-8"
            )
            refused = subprocess.run(
                [sys.executable, str(MODULE_PATH), "--report", str(report),
                 "--out", str(tampered), "--check"],
                capture_output=True, text=True,
            )
        self.assertEqual(refused.returncode, 6, refused.stderr)
        self.assertIn("routing_layer_disagreement", refused.stderr)
        self.assertIn("strictly below the measured envelope", refused.stderr)


if __name__ == "__main__":
    unittest.main()
