#!/usr/bin/env python3
"""Tests for `g7_union_envelope.py` (issue #57, conditions G7.2 and G7.4).

Run: python3 tools/m11/test_g7_union_envelope.py
"""

from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import g7_union_envelope as tool  # noqa: E402

STATE = "gdn_ssm_state"


FIELDS = {
    "gdn_conv_state": "conv_rel_l2",
    "gdn_ssm_state": "ssm_rel_l2",
    "kv_key": "kv_keys_rel_l2",
    "kv_value": "kv_values_rel_l2",
}


def g3_report(rows_by_variant: list[dict[str, dict[int, float]]]) -> dict:
    """Synthetic G3 report; each entry is one variant's `per_layer_state` rows.

    Keys of an entry are the G3 field names themselves (`ssm_rel_l2`, …).
    """
    variants = []
    for index, per_field in enumerate(rows_by_variant):
        layers: dict[int, dict[str, float]] = {}
        for field, by_layer in per_field.items():
            for layer, value in by_layer.items():
                layers.setdefault(layer, {})[field] = value
        variants.append(
            {
                "variant": f"v{index}",
                "prompt": "P0",
                "tokens": 4,
                "per_layer_state": [
                    {"layer": layer, **fields} for layer, fields in sorted(layers.items())
                ],
            }
        )
    return {"prompts": [{"prompt": "P0", "variants": variants}]}


def g3_layer_metric(metric: str, values: dict[int, float]) -> dict:
    return g3_report([{FIELDS[metric]: values}])


def attribution(per_metric: dict[str, dict[int, float]], *, cuda_used: bool = False,
                effective: str = "f32") -> dict:
    comparison = []
    for metric, by_layer in per_metric.items():
        comparison.append(
            {
                "stage": metric,
                "pass": "prefill",
                "cases": [
                    {"layer": layer, "dtype_only_rel_l2": value, "natural_rel_l2": 0.0}
                    for layer, value in sorted(by_layer.items())
                ],
            }
        )
    return {
        "inputs": {
            "g3_report": {"path": "g3.json", "sha256": "recorded"},
            "upstream_f32": {
                "path": "/tmp/upstream-f32.json",
                "sha256": "deadbeef",
                "cuda_used": cuda_used,
                "attention_backend_pinned": "sdpa",
                "attention_backend_effective": effective,
            },
        },
        "comparison": comparison,
    }


def run_build(g3: dict, att: dict) -> dict:
    return tool.build(g3, att)


class UnionEnvelope(unittest.TestCase):
    def test_union_takes_the_worse_of_the_two_sources_per_layer_and_metric(self):
        g3 = g3_layer_metric(STATE, {5: 0.30, 7: 0.60})
        att = attribution({STATE: {5: 0.55, 7: 0.10}})
        rows = run_build(g3, att)["per_layer"][STATE]
        self.assertAlmostEqual(rows["5"]["envelope_union"], 0.55)
        self.assertEqual(rows["5"]["source"], "union")
        self.assertAlmostEqual(rows["7"]["envelope_union"], 0.60)

    def test_union_keeps_a_layer_measured_by_only_one_source(self):
        # L9 exists only in G3 and L2 only upstream: a max over the intersection of
        # layers would silently drop both, and the bound would then understate the
        # campaign it is supposed to cover.
        g3 = g3_layer_metric(STATE, {9: 0.40})
        att = attribution({STATE: {2: 0.20}})
        rows = run_build(g3, att)["per_layer"][STATE]
        self.assertAlmostEqual(rows["9"]["envelope_union"], 0.40)
        self.assertEqual(rows["9"]["source"], "g3_only")
        self.assertIsNone(rows["9"]["upstream_fp32"])
        self.assertAlmostEqual(rows["2"]["envelope_union"], 0.20)
        self.assertEqual(rows["2"]["source"], "upstream_fp32_only")

    def test_g3_side_is_the_worst_over_prompts_and_variants(self):
        g3 = g3_report([{"ssm_rel_l2": {5: 0.10}}, {"ssm_rel_l2": {5: 0.45}},
                        {"ssm_rel_l2": {5: 0.20}}])
        att = attribution({})
        rows = run_build(g3, att)["per_layer"][STATE]
        self.assertAlmostEqual(rows["5"]["envelope_union"], 0.45)

    def test_each_metric_stays_in_its_own_lane(self):
        g3 = g3_report([{"ssm_rel_l2": {3: 0.50}, "conv_rel_l2": {3: 0.05}}])
        att = attribution({"kv_key": {3: 0.90}})
        built = run_build(g3, att)
        self.assertAlmostEqual(built["per_layer"]["gdn_ssm_state"]["3"]["envelope_union"], 0.50)
        self.assertAlmostEqual(built["per_layer"]["gdn_conv_state"]["3"]["envelope_union"], 0.05)
        self.assertAlmostEqual(built["per_layer"]["kv_key"]["3"]["envelope_union"], 0.90)
        self.assertNotIn("kv_key", built["per_layer"]["gdn_conv_state"])


class BoundDerivation(unittest.TestCase):
    def test_bound_keeps_the_union_envelope_when_it_is_above_one_half(self):
        # The §1 rule: the envelope itself, without margin, never rounded up to a
        # vacuous 1.0. The value below is the real measured state envelope.
        att = attribution({STATE: {22: 0.7033198623450125}})
        g3 = g3_layer_metric(STATE, {22: 0.35})
        bound = run_build(g3, att)["bounds"][STATE]
        self.assertAlmostEqual(bound["candidate_bound"], 0.7033198623450125)
        self.assertIsNone(bound["exponent"])
        self.assertEqual(bound["notation"], "envelope (no margin)")

    def test_bound_rounds_up_only_below_one_half(self):
        att = attribution({STATE: {4: 0.30}})
        bound = run_build(g3_report([]), att)["bounds"][STATE]
        self.assertEqual(bound["candidate_bound"], 0.5)
        self.assertEqual(bound["notation"], "2^-1")

    def test_worst_layer_is_attributed_to_the_layer_that_sets_the_envelope(self):
        g3 = g3_layer_metric(STATE, {12: 0.20, 33: 0.66})
        att = attribution({STATE: {12: 0.61, 33: 0.10}})
        bound = run_build(g3, att)["bounds"][STATE]
        self.assertAlmostEqual(bound["envelope_union"], 0.66)
        self.assertEqual(bound["worst_layer"], 33)

    def test_an_envelope_at_or_above_one_is_escalated_not_bounded(self):
        # A relL2 of 1.0 means the deviation reaches the reference norm: a bound
        # there would mask something that is no longer numerical noise. The G5 tool
        # already refuses it, and the §1 decision did not abrogate that — it only
        # stopped rounding envelopes up to 1.0. Measured on the real artefacts, the
        # union does exceed 1.0 for gdn_ssm_state (2.6707 at L33) and kv_value
        # (1.3710 at L35), driven by the upstream FP32 branch.
        att = attribution({STATE: {33: 2.670733664618272}})
        built = run_build(g3_layer_metric(STATE, {33: 0.4}), att)
        self.assertNotIn(STATE, built["bounds"])
        self.assertIn(STATE, built["escalations"])
        self.assertAlmostEqual(
            built["escalations"][STATE]["envelope_union"], 2.670733664618272
        )
        self.assertEqual(built["escalations"][STATE]["worst_layer"], 33)

    def test_a_boundary_envelope_of_exactly_one_also_escalates(self):
        att = attribution({STATE: {5: 1.0}})
        built = run_build(g3_report([]), att)
        self.assertNotIn(STATE, built["bounds"])
        self.assertIn(STATE, built["escalations"])

    def test_below_one_is_bounded_while_above_one_escalates(self):
        # One metric must not contaminate the other: conv stays bounded, ssm does
        # not get a bound.
        g3 = g3_report([{"ssm_rel_l2": {33: 2.670733664618272}, "conv_rel_l2": {28: 0.5839099185610239}}])
        att = attribution({})
        built = run_build(g3, att)
        self.assertAlmostEqual(
            built["bounds"]["gdn_conv_state"]["candidate_bound"], 0.5839099185610239
        )
        self.assertNotIn("gdn_ssm_state", built["bounds"])
        self.assertIn("gdn_ssm_state", built["escalations"])

    def test_generate_and_check_exit_non_zero_when_a_metric_escalates(self):
        # Mirrors `g5_bounds.py`: an unbounded metric is a loud signal, not a
        # silently green table.
        att = attribution({STATE: {33: 1.4}})
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            g3_path = root / "g3.json"
            g3_path.write_text(json.dumps(g3_layer_metric(STATE, {33: 1.4})), encoding="utf-8")
            att["inputs"]["g3_report"]["sha256"] = tool.sha256_file(g3_path)
            (root / "g4.json").write_text(json.dumps(att), encoding="utf-8")
            out = root / "out.json"
            argv = [
                "g7_union_envelope.py",
                "--g3-report", str(g3_path),
                "--g4-attribution", str(root / "g4.json"),
                "--out", str(out),
            ]
            with contextlib.redirect_stderr(io.StringIO()) as err:
                code = _main_with_argv(argv)
            self.assertEqual(code, 6, err.getvalue())
            self.assertTrue(out.is_file(), "the escalation must still be recorded")
            with contextlib.redirect_stderr(io.StringIO()) as err:
                code = _main_with_argv(argv + ["--check"])
            self.assertEqual(code, 6, err.getvalue())

    def test_no_state_bound_is_self_approved(self):
        g3 = g3_layer_metric(STATE, {0: 0.40})
        att = attribution({STATE: {0: 0.30}})
        built = run_build(g3, att)
        self.assertEqual(built["status"], "proposed_unapproved")
        for metric, bound in built["bounds"].items():
            self.assertEqual(bound["status"], "proposed_unapproved", metric)
        # No approval may leak in, under any key shape: the architect decides (G7.5).
        blob = json.dumps(built)
        for key in ("approved_architect", "approved_bound", "approved_reference",
                    "approved_notation"):
            self.assertNotIn(key, blob)


class ProvenanceGuards(unittest.TestCase):
    def test_refuses_an_upstream_run_that_touched_cuda(self):
        att = attribution({STATE: {0: 0.1}}, cuda_used=True)
        with self.assertRaises(ValueError):
            run_build(g3_report([]), att)

    def test_refuses_an_upstream_run_that_is_not_the_f32_branch(self):
        att = attribution({STATE: {0: 0.1}}, effective="sdpa")
        with self.assertRaises(ValueError):
            run_build(g3_report([]), att)

    def test_check_rejects_a_report_that_no_longer_matches(self):
        # The union must not be re-derived from a G3 report that is not the one the
        # committed G4 record was computed against.
        g3 = g3_layer_metric(STATE, {1: 0.20})
        att = attribution({STATE: {1: 0.10}})
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            g3_path = root / "g3.json"
            g3_path.write_text(json.dumps(g3), encoding="utf-8")
            # The committed G4 record carries the digest of the report it was
            # computed against; make it truthful so only the drift is under test.
            att["inputs"]["g3_report"]["sha256"] = tool.sha256_file(g3_path)
            (root / "g4.json").write_text(json.dumps(att), encoding="utf-8")
            out = root / "out.json"
            argv = [
                "g7_union_envelope.py",
                "--g3-report", str(g3_path),
                "--g4-attribution", str(root / "g4.json"),
                "--out", str(out),
            ]
            stderr = io.StringIO()
            with contextlib.redirect_stderr(stderr):
                code = _main_with_argv(argv)
            self.assertEqual(code, 0, stderr.getvalue())
            self.assertTrue(out.is_file())
            with contextlib.redirect_stderr(io.StringIO()) as err:
                code = _main_with_argv(argv + ["--check"])
            self.assertEqual(code, 0, err.getvalue())
            # Drift the report: same path, different bytes.
            drifted = g3_layer_metric(STATE, {1: 0.21})
            g3_path.write_text(json.dumps(drifted), encoding="utf-8")
            with contextlib.redirect_stderr(io.StringIO()) as err:
                code = _main_with_argv(argv + ["--check"])
            self.assertEqual(code, 3, err.getvalue())


def _main_with_argv(argv: list[str]) -> int:
    original = sys.argv
    sys.argv = argv
    try:
        return tool.main()
    except SystemExit as exit_code:  # argparse / raise SystemExit
        return int(exit_code.code or 0)
    finally:
        sys.argv = original


if __name__ == "__main__":
    unittest.main(verbosity=2)
