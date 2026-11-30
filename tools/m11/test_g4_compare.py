#!/usr/bin/env python3
"""Regression tests for the issue #57 G4 natural-vs-control comparison."""

from __future__ import annotations

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path


MODULE_PATH = Path(__file__).with_name("g4_compare.py")
SPEC = importlib.util.spec_from_file_location("g4_compare", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
G4 = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(G4)


NATURAL_LOG = """\
diff,natural.prefill.gdn_conv_state#L03,48,1.000000e-1,1.000000e-2,2.000000e-1,0,0,0
diff,natural.prefill.gdn_ssm_state#L21,32,2.000000e-2,1.000000e-2,1.200000e0,0,0,0
diff,natural.prefill.kv_key#L39,32,1.000000e0,2.000000e-1,9.000000e-1,0,0,0
diff,natural.prefill.kv_value#L39,32,1.000000e0,2.000000e-1,9.500000e-1,0,0,0
routing natural/prefill: first set flip Some(1), 130 set mismatches, 17 order-only
routing natural/preview: first set flip Some(6), 120 set mismatches, 18 order-only
logits preview logits row 0: upstream_top=5566 claymore_top=48              top10_overlap=4/10 upstream_top10_rank_in_claymore=5
logits preview logits row 1: upstream_top=1167 claymore_top=1167            top10_overlap=9/10 upstream_top10_rank_in_claymore=1
logits preview logits row 2: upstream_top=198 claymore_top=198              top10_overlap=8/10 upstream_top10_rank_in_claymore=1
logits preview logits row 3: upstream_top=9707 claymore_top=9707            top10_overlap=4/10 upstream_top10_rank_in_claymore=1
"""


def report(variant_flip, top1, overlap, state_values):
    layers = [
        {
            "layer": layer,
            "conv_rel_l2": state_values.get("conv", 0.0),
            "ssm_rel_l2": state_values.get("ssm", 0.0),
            "kv_keys_rel_l2": state_values.get("keys", 0.0),
            "kv_values_rel_l2": state_values.get("values", 0.0),
        }
        for layer in (3, 21, 39)
    ]
    return {
        "gate": "G3",
        "prompts": [
            {
                "prompt": "P0",
                "variants": [
                    {
                        "variant": "baseline",
                        "first_expert_flip_layer": variant_flip,
                        "terminal_top1_agreement": top1,
                        "terminal_top10_mean_overlap": overlap,
                        "min_layer_expert_jaccard": 1.0,
                        "per_layer_state": layers,
                    }
                ],
            }
        ],
    }


class G4CompareTests(unittest.TestCase):
    def test_natural_inside_control_envelope_has_no_finding(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "natural.log"
            log.write_text(NATURAL_LOG, encoding="utf-8")
            natural = G4.parse_natural_log(log)
            control = G4.collect_control(
                report(
                    0,
                    0.25,
                    4.0,
                    {
                        "conv": 0.25,
                        "ssm": 1.25,
                        "keys": 0.95,
                        "values": 0.95,
                    },
                )
            )
            comparison = G4.compare(control, natural)

        self.assertEqual(comparison["outside_envelope"], [])

    def test_natural_state_above_control_is_reported(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "natural.log"
            log.write_text(NATURAL_LOG, encoding="utf-8")
            natural = G4.parse_natural_log(log)
            control = G4.collect_control(
                report(
                    0,
                    0.25,
                    4.0,
                    {
                        "conv": 0.25,
                        "ssm": 0.5,
                        "keys": 0.95,
                        "values": 0.95,
                    },
                )
            )
            comparison = G4.compare(control, natural)

        cases = [
            finding
            for finding in comparison["findings"]
            if finding["metric"] == "per_layer_state_rel_l2"
        ][0]["cases"]
        ssm = [case for case in cases if case["stage"] == "gdn_ssm_state"]
        self.assertEqual(ssm[0]["verdict"], "outside_envelope")
        self.assertTrue(comparison["outside_envelope"])

    def test_natural_flip_before_control_flip_is_reported(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "natural.log"
            log.write_text(NATURAL_LOG, encoding="utf-8")
            natural = G4.parse_natural_log(log)
            control = G4.collect_control(
                report(
                    3,
                    0.25,
                    4.0,
                    {
                        "conv": 0.25,
                        "ssm": 1.25,
                        "keys": 0.95,
                        "values": 0.95,
                    },
                )
            )
            comparison = G4.compare(control, natural)

        flip = [
            finding
            for finding in comparison["findings"]
            if finding["metric"] == "first_expert_flip_layer"
        ][0]
        self.assertEqual(flip["verdict"], "outside_envelope")

    def test_missing_state_layer_is_not_vacuous(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "natural.log"
            log.write_text(NATURAL_LOG, encoding="utf-8")
            natural = G4.parse_natural_log(log)
            control = G4.collect_control(
                report(
                    0,
                    0.25,
                    4.0,
                    {"conv": 0.25, "ssm": 1.25, "keys": 0.95, "values": 0.95},
                )
            )
            control["state_max_rel_l2"] = {}
            comparison = G4.compare(control, natural)

        cases = [
            finding
            for finding in comparison["findings"]
            if finding["metric"] == "per_layer_state_rel_l2"
        ][0]["cases"]
        self.assertTrue(all(case["verdict"] == "outside_envelope" for case in cases))

    def _state_case(self, natural_value: float, control_value: float | None):
        """One per-layer state case, built through the real log-parsing path."""
        line = (
            f"diff,natural.prefill.gdn_conv_state#L03,48,1.000000e-1,1.000000e-2,"
            f"{natural_value:.6e},0,0,0\n"
        )
        tail = "".join(
            f"{entry}\n"
            for entry in NATURAL_LOG.splitlines()
            if entry and not entry.startswith("diff,natural")
        )
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "natural.log"
            log.write_text(line + tail, encoding="utf-8")
            natural = G4.parse_natural_log(log)
        control = G4.collect_control(report(0, 0.25, 4.0, {"conv": 0.0}))
        control["state_max_rel_l2"] = (
            {"conv_rel_l2": {3: control_value}} if control_value is not None else {}
        )
        comparison = G4.compare(control, natural)
        cases = [
            finding
            for finding in comparison["findings"]
            if finding["metric"] == "per_layer_state_rel_l2"
        ][0]["cases"]
        case = next(case for case in cases if case["layer"] == 3)
        return case, comparison

    def test_bit_identical_pair_at_underflow_is_not_a_structural_breach(self) -> None:
        # A relL2 of ~2e-39 sits below the smallest positive normal F32 value: the
        # two state vectors are identical up to denormal noise in a handful of the
        # sampled elements. Reporting that as a structural divergence presents
        # numerical noise as a defect, which the #57 contract forbids.
        case, comparison = self._state_case(2.096744e-39, 0.0)
        self.assertEqual(case["verdict"], "not_comparable")
        self.assertFalse(comparison["outside_envelope"])

    def test_zero_control_with_a_real_gap_still_is_a_breach(self) -> None:
        # The underflow carve-out must not soften a genuine divergence: the control
        # was bit-identical while the natural run differs by half a norm.
        case, comparison = self._state_case(0.5, 0.0)
        self.assertEqual(case["verdict"], "outside_envelope")
        self.assertTrue(comparison["outside_envelope"])

    def test_zero_versus_zero_is_not_comparable(self) -> None:
        case, comparison = self._state_case(0.0, 0.0)
        self.assertEqual(case["verdict"], "not_comparable")
        self.assertFalse(comparison["outside_envelope"])


if __name__ == "__main__":
    unittest.main()
