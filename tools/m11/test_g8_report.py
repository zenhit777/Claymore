#!/usr/bin/env python3
"""TDD tests for the G8 report builder (issue #57)."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import g8_report as tool  # noqa: E402


def row(pass_id, subpass, metric, layer, rel, ratio=1.0, gating=True, attention="sdpa_bf16"):
    return {
        "kind": "forced_layer",
        "pass": pass_id,
        "attention": attention,
        "subpass": subpass,
        "gating": gating,
        "layer": layer,
        "metric": metric,
        "values": 8192,
        "rel_l2": rel,
        "norm_ratio": ratio,
        "max_abs": rel,
        "reference_norm": 1.0,
        "actual_norm": ratio,
        "non_finite": 0,
        "bound": 0.0078125,
        "inside_bound": rel <= 0.0078125,
        "note": "x",
    }


class Verdict(unittest.TestCase):
    def test_all_inside_passes(self):
        rows = [row("run-a", "prefill", "layer_output", i, 1e-3) for i in range(40)]
        verdict = tool.verdict(rows)
        self.assertEqual(verdict["verdict"], "G8.4 satisfied")
        self.assertEqual(verdict["outside_bound"], 0)
        self.assertEqual(verdict["gated_pairs"], 40)

    def test_one_outside_fails(self):
        rows = [row("run-a", "prefill", "layer_output", 0, 1e-3),
                row("run-a", "prefill", "kv_key", 3, 0.02)]
        verdict = tool.verdict(rows)
        self.assertEqual(verdict["verdict"], "G8.4 NOT satisfied")
        self.assertEqual(verdict["outside_bound"], 1)

    def test_non_gating_rows_never_gate(self):
        rows = [row("run-a", "prefill", "moe_output", 0, 5.0, gating=False),
                row("run-a", "prefill", "layer_output", 0, 1e-4)]
        verdict = tool.verdict(rows)
        self.assertEqual(verdict["verdict"], "G8.4 satisfied")
        self.assertEqual(verdict["gated_pairs"], 1)

    def test_inf_rel_l2_is_outside(self):
        r = row("run-a", "prefill", "gdn_ssm_state", 39, 0.0)
        r["rel_l2"] = "inf"
        verdict = tool.verdict([r])
        self.assertEqual(verdict["verdict"], "G8.4 NOT satisfied")

    def test_empty_gated_set_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "empty"):
            tool.verdict([row("run-a", "prefill", "x", 0, 1.0, gating=False)])


class PerLayerTable(unittest.TestCase):
    def test_table_merges_passes_with_worst_wins(self):
        rows = [
            row("run-a", "prefill", "layer_output", 5, 1e-3, 1.00),
            row("run-b", "prefill", "layer_output", 5, 4e-3, 1.01),
            row("run-a", "prefill", "gdn_ssm_state", 5, 2e-3, 0.99),
        ]
        table = tool.per_layer_table(rows)
        entry = table["prefill"]["layer_output"][5]
        self.assertAlmostEqual(entry["rel_l2"], 4e-3)      # worst across passes
        self.assertAlmostEqual(entry["norm_ratio"], 1.01)  # ratio at the worst row
        self.assertEqual(sorted(table["prefill"]), ["gdn_ssm_state", "layer_output"])

    def test_markdown_contains_worst_and_bound(self):
        table = {"prefill": {"layer_output": {
            0: {"rel_l2": 1.5e-3, "norm_ratio": 1.0004, "max_abs": 1e-4, "values": 8192},
        }}}
        md = tool.render_markdown(table, {"verdict": "G8.4 satisfied", "gated_pairs": 40,
                                          "outside_bound": 0, "worst_rel_l2": 1.5e-3})
        self.assertIn("G8.4 satisfied", md)
        self.assertIn("0.0015", md)
        self.assertIn("prefill", md)


class ManifestCrossCheck(unittest.TestCase):
    def test_identical_manifests_report_ok(self):
        files = [{"file": "a", "sha256": "x"}, {"file": "b", "sha256": "y"}]
        self.assertEqual(tool.manifest_diff({"files": files}, {"files": list(reversed(files))}),
                         {"status": "identical", "files": 2, "drift": []})

    def test_drift_listed(self):
        a = {"files": [{"file": "a", "sha256": "x"}]}
        b = {"files": [{"file": "a", "sha256": "z"}]}
        out = tool.manifest_diff(a, b)
        self.assertEqual(out["status"], "drift")
        self.assertEqual(out["drift"], ["a"])


if __name__ == "__main__":
    unittest.main()
