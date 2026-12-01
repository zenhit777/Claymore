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
    LAYERS = tuple(range(40))

    def _matrix(self):
        return matrix(subpasses=("prefill",), gdn_layers=(39,), attn_layers=(),
                      all_layers=self.LAYERS)

    def test_all_inside_passes(self):
        rows = [row("run-a", "prefill", "layer_output", i, 1e-3) for i in self.LAYERS]
        rows += [row("run-a", "prefill", "gdn_conv_state", 39, 1e-3),
                 row("run-a", "prefill", "gdn_ssm_state", 39, 1e-3)]
        verdict = tool.verdict(rows, self._matrix())
        self.assertEqual(verdict["verdict"], "G8.4 satisfied")
        self.assertEqual(verdict["outside_bound"], 0)
        self.assertEqual(verdict["gated_pairs"], 42)

    def test_one_outside_fails(self):
        rows = [row("run-a", "prefill", "layer_output", i, 1e-3) for i in self.LAYERS]
        rows += [row("run-a", "prefill", "gdn_conv_state", 39, 1e-3),
                 row("run-a", "prefill", "gdn_ssm_state", 39, 0.02)]
        verdict = tool.verdict(rows, self._matrix())
        self.assertEqual(verdict["verdict"], "G8.4 NOT satisfied")
        self.assertEqual(verdict["outside_bound"], 1)

    def test_non_gating_rows_never_gate(self):
        rows = ([row("run-a", "prefill", "moe_output", 0, 5.0, gating=False)]
                + [row("run-a", "prefill", "layer_output", i, 1e-4) for i in self.LAYERS])
        rows += [row("run-a", "prefill", "gdn_conv_state", 39, 1e-4),
                 row("run-a", "prefill", "gdn_ssm_state", 39, 1e-4)]
        verdict = tool.verdict(rows, self._matrix())
        self.assertEqual(verdict["verdict"], "G8.4 satisfied")
        self.assertEqual(verdict["gated_pairs"], 42)

    def test_inf_rel_l2_is_outside(self):
        rows = [row("run-a", "prefill", "layer_output", i, 1e-4) for i in self.LAYERS]
        r = row("run-a", "prefill", "gdn_ssm_state", 39, 0.0)
        r["rel_l2"] = "inf"
        rows += [row("run-a", "prefill", "gdn_conv_state", 39, 1e-4), r]
        verdict = tool.verdict(rows, self._matrix())
        self.assertEqual(verdict["verdict"], "G8.4 NOT satisfied")

    def test_empty_gated_set_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "empty"):
            tool.verdict([row("run-a", "prefill", "x", 0, 1.0, gating=False)],
                         self._matrix())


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


def matrix(subpasses=("prefill",), gdn_layers=(0,), attn_layers=(1,),
           kv_preview_excluded=("preview",), all_layers=None):
    return {
        "subpasses": list(subpasses),
        "gdn_layers": list(gdn_layers),
        "attention_layers": list(attn_layers),
        "all_layers": sorted(set(all_layers or ()) | set(gdn_layers) | set(attn_layers)),
        "kv_preview_excluded": list(kv_preview_excluded),
    }


def gated_row(pass_id, subpass, metric, layer, attention="sdpa_bf16"):
    return row(pass_id, subpass, metric, layer, 1e-4, gating=True, attention=attention)


def journal(pass_id, rows, matrix_block):
    return {"pass_ids": [pass_id], "rows": rows, "g8_4_matrix": matrix_block}


class Completeness(unittest.TestCase):
    def _rows(self, pass_id="run-a"):
        return [
            gated_row(pass_id, "prefill", "layer_output", 0),
            gated_row(pass_id, "prefill", "layer_output", 1),
            gated_row(pass_id, "prefill", "gdn_conv_state", 0),
            gated_row(pass_id, "prefill", "gdn_ssm_state", 0),
            gated_row(pass_id, "prefill", "kv_key", 1),
            gated_row(pass_id, "prefill", "kv_value", 1),
        ]

    def test_complete_matrix_passes(self):
        summary = tool.verdict([dict(r) for r in self._rows()], matrix())
        self.assertEqual(summary["verdict"], "G8.4 satisfied")
        self.assertEqual(summary["missing_pairs"], 0)

    def test_missing_pair_rejected(self):
        rows = [r for r in self._rows() if r["metric"] != "kv_value"]
        with self.assertRaisesRegex(tool.IncompleteGateError, "missing"):
            tool.verdict(rows, matrix())

    def test_missing_g3_subpass_rejected(self):
        m = matrix(subpasses=("prefill", "g3_p8"))
        with self.assertRaisesRegex(tool.IncompleteGateError, "g3_p8"):
            tool.verdict(self._rows(), m)

    def test_duplicate_pair_rejected(self):
        rows = self._rows() + [gated_row("run-a", "prefill", "kv_key", 1)]
        with self.assertRaisesRegex(tool.IncompleteGateError, "duplicate"):
            tool.verdict(rows, matrix())

    def test_missing_journal_matrix_rejected(self):
        with self.assertRaisesRegex(ValueError, "g8_4_matrix"):
            tool.verdict(self._rows(), None)

    def test_duplicate_pass_ids_rejected(self):
        with self.assertRaisesRegex(ValueError, "distinct"):
            tool.assemble([journal("run-a", self._rows(), matrix()),
                           journal("run-a", self._rows(), matrix())])

    def test_non_distinct_pass_ids_detected(self):
        with self.assertRaisesRegex(ValueError, "distinct"):
            tool.assemble([journal("run-a", self._rows(), matrix()),
                           journal("run-a ", self._rows(), matrix())])


class PreregisteredGateContract(unittest.TestCase):
    def _two_complete_passes(self):
        m = matrix(subpasses=("preview", "prefill", "continuation",
                              "g3_p8", "g3_p16", "g3_p31"),
                   gdn_layers=tuple(range(30)),
                   attn_layers=tuple(range(30, 40)),
                   all_layers=tuple(range(40)))
        rows = []
        for pass_id in ("run-a", "run-b"):
            for subpass in m["subpasses"]:
                for layer in m["all_layers"]:
                    rows.append(gated_row(pass_id, subpass, "layer_output", layer))
                for layer in m["gdn_layers"]:
                    rows.append(gated_row(pass_id, subpass, "gdn_conv_state", layer))
                    rows.append(gated_row(pass_id, subpass, "gdn_ssm_state", layer))
                if subpass != "preview":
                    for layer in m["attention_layers"]:
                        rows.append(gated_row(pass_id, subpass, "kv_key", layer))
                        rows.append(gated_row(pass_id, subpass, "kv_value", layer))
        return m, rows

    def test_exactly_two_passes_required_by_verdict(self):
        m, rows = self._two_complete_passes()
        with self.assertRaisesRegex(ValueError, "exactly two"):
            tool.verdict([r for r in rows if r["pass"] == "run-a"], m)

    def test_canonical_six_subpasses_required(self):
        m, _ = self._two_complete_passes()
        m["subpasses"] = ["preview", "prefill", "continuation", "g3_p8", "g3_p16"]
        with self.assertRaisesRegex(ValueError, "canonical"):
            tool.expected_gated(m)

    def test_canonical_layer_partition_required(self):
        m, _ = self._two_complete_passes()
        m["all_layers"] = list(range(39))
        with self.assertRaisesRegex(ValueError, "40 layers"):
            tool.expected_gated(m)

    def test_exactly_two_journals_required(self):
        m, rows = self._two_complete_passes()
        one = [r for r in rows if r["pass"] == "run-a"]
        with self.assertRaisesRegex(ValueError, "exactly two"):
            tool.assemble([journal("run-a", one, m)])

    def test_rows_must_match_journal_pass_identity(self):
        m, rows = self._two_complete_passes()
        a = [r for r in rows if r["pass"] == "run-a"]
        b = [r for r in rows if r["pass"] == "run-b"]
        b[0]["pass"] = "run-c"
        with self.assertRaisesRegex(ValueError, "journal pass"):
            tool.assemble([journal("run-a", a, m), journal("run-b", b, m)])

    def test_manifest_drift_is_fatal(self):
        left = {"files": [{"file": "a", "sha256": "x"}]}
        right = {"files": [{"file": "a", "sha256": "y"}]}
        with self.assertRaisesRegex(ValueError, "manifest drift"):
            tool.require_identical_manifests(left, right)

    def test_complete_preregistered_matrix_is_1400_pairs(self):
        m, rows = self._two_complete_passes()
        summary = tool.verdict(rows, m)
        self.assertEqual(summary["gated_pairs"], 1400)
        self.assertEqual(summary["verdict"], "G8.4 satisfied")
