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
        "prompt_token_ids": [151644, 872, 198, 9707],
        "continuation_token_id": 9707,
        "g3_prompts": [{"subpass": "g3_p8", "token_ids": [151644, 872, 198, 9707]}],
        "sampling_source_sha256": "p" * 64,
        "torch_version": "2.12.0+cpu",
        "python_version": "3.12.3",
        "platform": "test-platform",
        "torch_num_threads": 8,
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

    def test_all_experiment_identity_fields_are_compared(self):
        changed_values = {
            "prompt_token_ids": [151644, 872, 198, 9708],
            "continuation_token_id": 9708,
            "g3_prompts": [{"subpass": "g3_p8", "token_ids": [1, 2, 3]}],
            "sampling_source_sha256": "q" * 64,
            "torch_version": "different-torch",
            "python_version": "different-python",
            "platform": "different-platform",
            "torch_num_threads": 7,
        }
        for field, value in changed_values.items():
            with self.subTest(field=field):
                left = manifest("run-a")
                right = manifest("run-b", **{field: value})
                with self.assertRaisesRegex(ValueError, "provenance drift"):
                    tool.require_identical_manifests(left, right)

    def test_missing_experiment_identity_field_is_rejected(self):
        incomplete = manifest("run-a")
        del incomplete["provenance"]["g3_prompts"]
        with self.assertRaisesRegex(ValueError, "missing required provenance field"):
            tool.require_identical_manifests(incomplete, manifest("run-b"))


class JournalReferenceValidation(unittest.TestCase):
    def _refs(self, protocol=tool.EXPECTED_PROTOCOL_SHA, base=tool.EXPECTED_BASE_SHA):
        return {"protocol_sha": protocol, "base_sha": base}

    def test_pinned_references_are_the_preregistered_revisions(self):
        self.assertEqual(tool.EXPECTED_PROTOCOL_SHA,
                         "53e7c53aacebd7c9d8dbff6a9a0bfceb5e793c09")
        self.assertEqual(tool.EXPECTED_BASE_SHA,
                         "d134681e37ab7246c051196580d87bd3e52fedfa")

    def test_preregistered_references_are_accepted(self):
        journals = [{"pass_ids": ["run-a"], **self._refs()},
                    {"pass_ids": ["run-b"], **self._refs()}]
        tool.require_journal_references(journals)

    def test_absent_protocol_reference_is_rejected(self):
        journals = [{"pass_ids": ["run-a"], **self._refs()},
                    {"pass_ids": ["run-b"], "base_sha": tool.EXPECTED_BASE_SHA}]
        with self.assertRaisesRegex(ValueError, "protocol_sha is missing"):
            tool.require_journal_references(journals)

    def test_incorrect_protocol_reference_is_rejected(self):
        journals = [{"pass_ids": ["run-a"], **self._refs(protocol="e" * 40)},
                    {"pass_ids": ["run-b"], **self._refs(protocol="e" * 40)}]
        with self.assertRaisesRegex(ValueError, "protocol_sha mismatch"):
            tool.require_journal_references(journals)

    def test_unknown_protocol_reference_is_rejected(self):
        journals = [{"pass_ids": ["run-a"], **self._refs(protocol="unknown")},
                    {"pass_ids": ["run-b"], **self._refs(protocol="unknown")}]
        with self.assertRaisesRegex(ValueError, "protocol_sha is 'unknown'"):
            tool.require_journal_references(journals)

    def test_absent_base_reference_is_rejected(self):
        journals = [{"pass_ids": ["run-a"], **self._refs()},
                    {"pass_ids": ["run-b"], "protocol_sha": tool.EXPECTED_PROTOCOL_SHA}]
        with self.assertRaisesRegex(ValueError, "base_sha is missing"):
            tool.require_journal_references(journals)

    def test_incorrect_base_reference_is_rejected(self):
        journals = [{"pass_ids": ["run-a"], **self._refs(base="f" * 40)},
                    {"pass_ids": ["run-b"], **self._refs(base="f" * 40)}]
        with self.assertRaisesRegex(ValueError, "base_sha mismatch"):
            tool.require_journal_references(journals)

    def test_references_differ_between_journals_is_rejected(self):
        journals = [{"pass_ids": ["run-a"], **self._refs(protocol="a" * 40)},
                    {"pass_ids": ["run-b"], **self._refs(protocol="b" * 40)}]
        with self.assertRaisesRegex(ValueError, "disagree on protocol_sha"):
            tool.require_journal_references(journals)

    def test_authentic_g8_journals_are_accepted(self):
        repo_root = Path(__file__).resolve().parents[2]
        paths = [repo_root / "docs/audits/logs/issue-57-g8-run-a-2026-12-01.json",
                 repo_root / "docs/audits/logs/issue-57-g8-run-b-2026-12-01.json"]
        journals = [json.loads(p.read_text(encoding="utf-8")) for p in paths]
        tool.require_journal_references(journals)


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
