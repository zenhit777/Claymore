#!/usr/bin/env python3
"""Regression tests for the issue #57 G4 attention-dtype attribution.

The attribution answers one question with a predeclared rule: does the attention
dtype axis alone reproduce the recurrent-state divergence that G4 placed outside
the G3 noise envelope? These tests pin the two properties that make the answer
trustworthy:

* a zero dtype effect with a non-zero natural gap is reported as *unexplained*
  (a division-by-zero shortcut would silently call it explained), and
* the verdict is only positive when every envelope-exceeding layer is reproduced
  by the dtype-only replay, so a single unattributed layer blocks the claim.
"""

from __future__ import annotations

import importlib.util
import json
import math
import tempfile
import unittest
from pathlib import Path


MODULE_PATH = Path(__file__).with_name("g4_dtype_attribution.py")
SPEC = importlib.util.spec_from_file_location("g4_dtype_attribution", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
G4D = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(G4D)


def sampled(values):
    return {"length": len(values), "sample_values": list(values)}


def sampled_matrix(rows):
    return {"rows": [sampled(row) for row in rows]}


def upstream_fixture(ssm_by_layer, *, backend_effective="f32"):
    """Minimal upstream fixture carrying only the state curves the tool reads."""
    states = []
    for layer, values in sorted(ssm_by_layer.items()):
        entry = {"layer": layer, "layer_type": "linear_attention"}
        entry["ssm_state"] = sampled(values)
        entry["conv_state"] = sampled([0.0] * len(values))
        states.append(entry)
    return {
        "attention_backend_effective": backend_effective,
        "attention_backend_pinned": "sdpa",
        "prompt_token_ids": [1, 2, 3, 4],
        "strides": {"ssm_state": 1},
        "source_sha256": "a" * 64,
        "torch_version": "2.0",
        "cuda_used": False,
        "prefill": {"states": states},
        "continuation": {"states": states},
    }


def natural_log(rows):
    """`rows` is a list of (pass, stage, layer, rel_l2) in log column order."""
    return "".join(
        f"diff,natural.{pass_name}.{stage}#L{layer:02d},32,0.0,0.0,{rel_l2:.6e},0,1,0\n"
        for pass_name, stage, layer, rel_l2 in rows
    )


def g3_report(control_by_layer):
    variants = [
        {
            "variant": "router_logits_ulp_up_s1",
            "per_layer_state": [
                {
                    "layer": layer,
                    "conv_rel_l2": 0.0,
                    "ssm_rel_l2": value,
                    "kv_keys_rel_l2": 0.0,
                    "kv_values_rel_l2": 0.0,
                }
                for layer, value in sorted(control_by_layer.items())
            ],
        }
    ]
    return {"prompts": [{"prompt": "P0", "variants": variants}]}


class RelL2Test(unittest.TestCase):
    def test_measures_the_other_run_against_the_baseline_norm(self):
        # rel_l2(baseline, other) = ||other - baseline|| / ||baseline||, which is
        # the convention of the Rust differential.
        self.assertEqual(G4D.rel_l2(sampled([1.0, 2.0]), sampled([1.0, 2.0])), 0.0)
        near = G4D.rel_l2(sampled([1.0, 2.0]), sampled([1.0, 1.0]))
        self.assertAlmostEqual(near, 1.0 / math.sqrt(5.0))
        # The asymmetry is the point: swapping the arguments changes the answer.
        swapped = G4D.rel_l2(sampled([1.0, 1.0]), sampled([1.0, 2.0]))
        self.assertAlmostEqual(swapped, 1.0 / math.sqrt(2.0))

    def test_returns_none_when_the_baseline_norm_is_zero(self):
        self.assertIsNone(G4D.rel_l2(sampled([0.0, 0.0]), sampled([1.0, 1.0])))
        self.assertEqual(G4D.rel_l2(sampled([0.0, 0.0]), sampled([0.0, 0.0])), 0.0)

    def test_rejects_records_that_do_not_share_a_length(self):
        self.assertIsNone(G4D.rel_l2(sampled([1.0, 2.0]), sampled([1.0])))

    def test_matrix_takes_the_worst_row(self):
        worst = G4D.rel_l2_matrix(
            sampled_matrix([[1.0, 1.0], [1.0, 2.0]]),
            sampled_matrix([[1.0, 1.0], [1.0, 1.0]]),
        )
        self.assertAlmostEqual(worst, 1.0 / math.sqrt(5.0))


class DtypeExplainsTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def _run(self, *, dtype_ssm, natural_ssm, control):
        sdpa = self.root / "sdpa.json"
        f32 = self.root / "f32.json"
        log = self.root / "natural.txt"
        report = self.root / "g3.json"
        out = self.root / "out.json"

        # `dtype_ssm[layer]` is the sampled ssm vector of the FP32 replay; the SDPA
        # replay is the all-ones baseline the two curves are measured against.
        layers = sorted(set(dtype_ssm) | set(natural_ssm))
        sdpa_fixture = upstream_fixture({layer: [1.0, 1.0] for layer in layers})
        f32_fixture = upstream_fixture(
            {layer: dtype_ssm.get(layer, [1.0, 1.0]) for layer in layers}
        )
        sdpa.write_text(json.dumps(sdpa_fixture))
        f32.write_text(json.dumps(f32_fixture))
        log.write_text(
            natural_log(
                [
                    ("continuation", "gdn_ssm_state", layer, natural_ssm[layer])
                    for layer in layers
                    if layer in natural_ssm
                ]
            )
        )
        report.write_text(json.dumps(g3_report(control)))

        import sys

        argv = [
            "g4_dtype_attribution.py",
            "--upstream-sdpa", str(sdpa),
            "--upstream-f32", str(f32),
            "--natural-log", str(log),
            "--g3-report", str(report),
            "--out", str(out),
        ]
        saved = sys.argv
        sys.argv = argv
        try:
            code = G4D.main()
        finally:
            sys.argv = saved
        self.assertEqual(code, 0)
        document = json.loads(out.read_text())
        entry = next(
            item
            for item in document["comparison"]
            if item["stage"] == "gdn_ssm_state" and item["pass"] == "continuation"
        )
        return entry, document["ssm_state_verdict"]

    def test_zero_dtype_effect_with_nonzero_gap_is_unexplained(self):
        # FP32 and SDPA agree bit-for-bit on the sample; Claymore still differs.
        # A ratio cannot be formed here; the case must read as unexplained.
        entry, verdict = self._run(
            dtype_ssm={22: [1.0, 1.0]},
            natural_ssm={22: 0.9},
            control={22: 0.5},
        )
        case = entry["cases"][0]
        self.assertEqual(case["dtype_only_rel_l2"], 0.0)
        self.assertFalse(case["dtype_explains"])
        self.assertIsNone(case["dtype_ratio"])
        self.assertEqual(entry["unexplained_layers"], [22])
        self.assertIsNone(entry["max_dtype_ratio"])
        self.assertFalse(verdict["attributed_to_attention_dtype"])

    def test_positive_verdict_needs_every_envelope_layer_reproduced(self):
        # L22 exceeds the control and the dtype axis reproduces it (0.707 >= 0.6);
        # L33 exceeds the control but the dtype axis barely moves it (0.007 < 0.5),
        # so the verdict must stay negative.
        entry, verdict = self._run(
            dtype_ssm={22: [1.0, 0.0], 33: [1.0, 0.99]},
            natural_ssm={22: 0.6, 33: 0.5},
            control={22: 0.1, 33: 0.1},
        )
        explained = {case["layer"] for case in entry["cases"] if case["dtype_explains"]}
        self.assertEqual(explained, {22})
        self.assertEqual(verdict["layers_outside_control_envelope"], [22, 33])
        self.assertEqual(verdict["layers_reproduced_by_dtype_only"], [22])
        self.assertFalse(verdict["attributed_to_attention_dtype"])

    def test_full_attribution_when_dtype_covers_every_outside_layer(self):
        entry, verdict = self._run(
            dtype_ssm={22: [1.0, 0.0]},
            natural_ssm={22: 0.6},
            control={22: 0.1},
        )
        self.assertEqual(entry["unexplained_layers"], [])
        self.assertEqual(verdict["layers_outside_control_envelope"], [22])
        self.assertEqual(verdict["layers_reproduced_by_dtype_only"], [22])
        self.assertTrue(verdict["attributed_to_attention_dtype"])

    def test_layers_inside_the_envelope_do_not_block_attribution(self):
        # A layer whose natural gap is below the control envelope contributes no
        # requirement: attribution only owes an explanation for envelope breaches.
        entry, verdict = self._run(
            dtype_ssm={22: [1.0, 0.0], 33: [1.0, 0.999]},
            natural_ssm={22: 0.6, 33: 0.001},
            control={22: 0.1, 33: 0.5},
        )
        self.assertEqual(verdict["layers_outside_control_envelope"], [22])
        self.assertTrue(verdict["attributed_to_attention_dtype"])


class FixtureGuardTest(unittest.TestCase):
    def test_rejects_a_fixture_that_did_not_override_the_backend(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            sdpa = root / "sdpa.json"
            f32 = root / "f32.json"
            log = root / "natural.txt"
            report = root / "g3.json"
            out = root / "out.json"
            sdpa.write_text(json.dumps(upstream_fixture({22: [1.0]})))
            f32.write_text(
                json.dumps(upstream_fixture({22: [1.0, 0.5]}, backend_effective="sdpa"))
            )
            log.write_text(natural_log([("continuation", "gdn_ssm_state", 22, 0.5)]))
            report.write_text(json.dumps(g3_report({22: 0.1})))

            import sys

            saved = sys.argv
            sys.argv = [
                "g4_dtype_attribution.py",
                "--upstream-sdpa", str(sdpa),
                "--upstream-f32", str(f32),
                "--natural-log", str(log),
                "--g3-report", str(report),
                "--out", str(out),
            ]
            try:
                code = G4D.main()
            finally:
                sys.argv = saved
            self.assertEqual(code, 2)
            self.assertFalse(out.exists())


if __name__ == "__main__":
    unittest.main()
