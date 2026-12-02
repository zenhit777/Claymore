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
        files = [{"file": "a", "sha256": "a" * 64}, {"file": "b", "sha256": "b" * 64}]
        self.assertEqual(tool.manifest_diff({"files": files}, {"files": list(reversed(files))}),
                         {"status": "identical", "files": 2, "drift": []})

    def test_drift_listed(self):
        a = {"files": [{"file": "a", "sha256": "a" * 64}]}
        b = {"files": [{"file": "a", "sha256": "c" * 64}]}
        out = tool.manifest_diff(a, b)
        self.assertEqual(out["status"], "drift")
        self.assertEqual(out["drift"], ["a"])

    def test_metadata_drift_is_reported_even_when_payload_digest_matches(self):
        digest = "a" * 64
        a = {"files": [{"file": "a", "sha256": digest, "dtype": "f32", "shape": [2]}]}
        b = {"files": [{"file": "a", "sha256": digest, "dtype": "bf16-u16", "shape": [1, 2]}]}
        out = tool.manifest_diff(a, b)
        self.assertEqual(out["status"], "drift")
        self.assertEqual(out["drift"], ["a"])

    def test_missing_sha256_is_rejected(self):
        malformed = {"files": [{"file": "a"}]}
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            tool.require_identical_manifests(malformed, malformed)

    def test_malformed_sha256_is_rejected(self):
        malformed = {"files": [{"file": "a", "sha256": "not-a-digest"}]}
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            tool.require_identical_manifests(malformed, malformed)


def manifest(pass_id, files=None, **provenance):
    base = {
        "tiny_smoke": False,
        "cuda_used": False,
        "attention_backend": "sdpa",
        "source_revision": "rev",
        "source_sha256": "s" * 64,
        "index_sha256": "i" * 64,
        "config_sha256": "c" * 64,
    }
    base.update(provenance)
    return {
        "provenance": {"pass_id": pass_id, **base},
        "files": files if files is not None else [{"file": "a", "sha256": "a" * 64}],
    }


class ManifestProvenanceBinding(unittest.TestCase):
    def test_manifest_binds_to_the_journal_of_its_own_pass(self):
        left = manifest("run-a")
        right = manifest("run-b")
        journals = [
            journal("run-a", [row("run-a", "prefill", "layer_output", 0, 1e-3)], matrix()),
            journal("run-b", [row("run-b", "prefill", "layer_output", 0, 1e-3)], matrix()),
        ]
        binding = tool.require_manifest_journal_binding([left, right], journals)
        self.assertEqual(binding["passes"], ["run-a", "run-b"])

    def test_manifest_pass_mismatch_with_journal_is_rejected(self):
        left = manifest("run-a")
        right = manifest("run-z")
        journals = [journal("run-a", [], matrix()), journal("run-b", [], matrix())]
        with self.assertRaisesRegex(ValueError, "do not match"):
            tool.require_manifest_journal_binding([left, right], journals)

    def test_manifest_without_provenance_block_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "provenance"):
            tool.manifest_pass_id({"files": []})

    def test_manifest_without_pass_id_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "pass_id"):
            tool.manifest_pass_id({"provenance": {"cuda_used": False}})

    def test_provenance_invariant_drift_is_fatal(self):
        left = manifest("run-a")
        right = manifest("run-b", source_sha256="d" * 64)
        with self.assertRaisesRegex(ValueError, "provenance drift"):
            tool.require_identical_manifests(left, right)

    def test_provenance_pass_id_difference_is_tolerated(self):
        # Two genuine passes: files identical, invariants identical, only pass_id differs.
        tool.require_identical_manifests(manifest("run-a"), manifest("run-b"))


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
        a = [dict(r) for r in rows if r["pass"] == "run-a"]
        b = [dict(r) for r in rows if r["pass"] == "run-b"]
        b[0]["pass"] = "run-c"
        with self.assertRaisesRegex(ValueError, "journal pass"):
            tool.assemble([journal("run-a", a, m), journal("run-b", b, m)])

    def test_manifest_drift_is_fatal(self):
        left = {"files": [{"file": "a", "sha256": "a" * 64}]}
        right = {"files": [{"file": "a", "sha256": "b" * 64}]}
        with self.assertRaisesRegex(ValueError, "manifest drift"):
            tool.require_identical_manifests(left, right)

    def test_complete_preregistered_matrix_is_1400_pairs(self):
        m, rows = self._two_complete_passes()
        summary = tool.verdict(rows, m)
        self.assertEqual(summary["gated_pairs"], 1400)
        self.assertEqual(summary["verdict"], "G8.4 satisfied")

    def test_gated_rows_cannot_hide_outside_the_preregistered_attention_arm(self):
        m, rows = self._two_complete_passes()
        rows.append(gated_row("run-a", "prefill", "layer_output", 0, attention="f32"))
        with self.assertRaisesRegex(tool.IncompleteGateError, "non-SdpaBf16"):
            tool.verdict(rows, m)


    def test_duplicate_manifest_entries_are_rejected(self):
        duplicate = {"files": [{"file": "a", "sha256": "a" * 64},
                               {"file": "a", "sha256": "a" * 64}]}
        with self.assertRaisesRegex(ValueError, "duplicate"):
            tool.require_identical_manifests(duplicate, duplicate)

    def test_two_journal_assembly_preserves_exact_passes(self):
        m, rows = self._two_complete_passes()
        a = [r for r in rows if r["pass"] == "run-a"]
        b = [r for r in rows if r["pass"] == "run-b"]
        merged, actual_matrix = tool.assemble([
            journal("run-a", a, m), journal("run-b", b, m)
        ])
        self.assertEqual(len(merged), 1400)
        self.assertEqual(actual_matrix, m)


if __name__ == "__main__":
    unittest.main()
