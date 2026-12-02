#!/usr/bin/env python3
"""TDD tests for the fail-closed G7.5 natural-state comparison."""

from __future__ import annotations

import hashlib
import importlib
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import g7_state_compare as tool  # noqa: E402
import g4_compare  # noqa: E402


UNION_SHA = "a" * 64
DECISION_URL = "https://github.com/zenhit777/Claymore/issues/57#issuecomment-9999999999"

UNION = {
    "issue": 57,
    "gate": "G7.2 / G7.4",
    "per_layer": {
        "gdn_conv_state": {
            "0": {"envelope_union": 0.40},
            "1": {"envelope_union": 0.60},
        },
        "gdn_ssm_state": {
            "0": {"envelope_union": 0.20},
            "1": {"envelope_union": 1.20},
        },
        "kv_key": {
            "0": {"envelope_union": 0.30},
            "1": {"envelope_union": 0.70},
        },
        "kv_value": {
            "0": {"envelope_union": 0.10},
            "1": {"envelope_union": 1.30},
        },
    },
    "bounds": {
        "gdn_conv_state": {"candidate_bound": 0.60, "status": "proposed_unapproved"},
        "kv_key": {"candidate_bound": 0.70, "status": "proposed_unapproved"},
    },
    "escalations": {
        "gdn_ssm_state": {"envelope_union": 1.20, "status": "escalated_no_bound"},
        "kv_value": {"envelope_union": 1.30, "status": "escalated_no_bound"},
    },
}

APPROVAL = {
    "issue": 57,
    "gate": "G7.5",
    "decision_date": "2026-12-01",
    "decision_reference": DECISION_URL,
    "source_union_sha256": UNION_SHA,
    "decisions": {
        "gdn_conv_state": {"disposition": "approved_bound", "approved_bound": 0.60},
        "gdn_ssm_state": {"disposition": "diagnostic_only", "reason": "No state bound approved"},
        "kv_key": {"disposition": "approved_bound", "approved_bound": 0.70},
        "kv_value": {"disposition": "diagnostic_only", "reason": "Escalated; no bound approved"},
    },
}

NATURAL = {
    "states": {
        "prefill": {
            "gdn_conv_state": {0: 0.30, 1: 0.59},
            "gdn_ssm_state": {0: 0.10, 1: 1.10},
            "kv_key": {0: 0.20, 1: 0.68},
            "kv_value": {0: 0.10, 1: 1.40},
        },
        "continuation": {
            "gdn_conv_state": {0: 0.35, 1: 0.61},
            "gdn_ssm_state": {0: 0.12, 1: 1.25},
            "kv_key": {0: 0.25, 1: 0.69},
            "kv_value": {0: 0.12, 1: 1.50},
        },
    }
}


class G7StateCompareTests(unittest.TestCase):
    def test_approved_metrics_are_compared_and_diagnostic_metrics_are_not_gates(self):
        result = tool.build(UNION, APPROVAL, NATURAL, UNION_SHA, "b" * 64)

        self.assertEqual(result["status"], "outside_approved_bounds")
        self.assertEqual(result["summary"]["approved_cases"], 8)
        self.assertEqual(result["summary"]["outside_approved_bounds"], 1)
        self.assertEqual(len(result["diagnostic_cases"]), 8)
        self.assertEqual(len(result["outside_approved_bounds_cases"]), 1)

        failed = result["outside_approved_bounds_cases"][0]
        self.assertEqual(failed["metric"], "gdn_conv_state")
        self.assertEqual(failed["pass"], "continuation")
        self.assertEqual(failed["layer"], 1)
        self.assertEqual(failed["verdict"], "outside_approved_bound")

        self.assertTrue(all(
            case["verdict"] == "diagnostic_only"
            for case in result["diagnostic_cases"]
        ))

    def test_both_natural_passes_are_required(self):
        natural = {"states": {"prefill": NATURAL["states"]["prefill"]}}

        with self.assertRaisesRegex(ValueError, "missing natural pass continuation"):
            tool.build(UNION, APPROVAL, natural, UNION_SHA, "b" * 64)

    def test_missing_architect_decision_fails_closed(self):
        approval = dict(APPROVAL)
        approval["decisions"] = dict(APPROVAL["decisions"])
        del approval["decisions"]["kv_value"]

        with self.assertRaisesRegex(ValueError, "decision required for kv_value"):
            tool.build(UNION, approval, NATURAL, UNION_SHA, "b" * 64)

    def test_stale_union_digest_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "does not match the approved source union"):
            tool.build(UNION, APPROVAL, NATURAL, "c" * 64, "b" * 64)

    def test_approved_bound_cannot_be_below_the_measured_union(self):
        approval = dict(APPROVAL)
        approval["decisions"] = dict(APPROVAL["decisions"])
        approval["decisions"]["gdn_conv_state"] = {
            "disposition": "approved_bound",
            "approved_bound": 0.599999,
        }

        with self.assertRaisesRegex(ValueError, "below the union envelope"):
            tool.build(UNION, approval, NATURAL, UNION_SHA, "b" * 64)

    def test_escalated_metric_can_only_be_used_if_architect_explicitly_bounds_it(self):
        approval = dict(APPROVAL)
        approval["decisions"] = dict(APPROVAL["decisions"])
        approval["decisions"]["gdn_ssm_state"] = {
            "disposition": "approved_bound",
            "approved_bound": 1.2,
        }

        result = tool.build(UNION, approval, NATURAL, UNION_SHA, "b" * 64)
        self.assertTrue(any(
            case["metric"] == "gdn_ssm_state"
            for case in result["comparisons"]
        ))

    def test_missing_natural_layer_is_rejected_instead_of_silently_dropped(self):
        natural = {
            "states": {
                name: dict(pass_states)
                for name, pass_states in NATURAL["states"].items()
            }
        }
        natural["states"]["prefill"]["gdn_conv_state"] = {0: 0.30}

        with self.assertRaisesRegex(ValueError, "missing natural measurement"):
            tool.build(UNION, APPROVAL, natural, UNION_SHA, "b" * 64)

    def test_unknown_metric_decision_is_rejected(self):
        approval = dict(APPROVAL)
        approval["decisions"] = dict(APPROVAL["decisions"])
        approval["decisions"]["invented_state"] = {
            "disposition": "approved_bound",
            "approved_bound": 0.1,
        }

        with self.assertRaisesRegex(ValueError, "unknown metric"):
            tool.build(UNION, approval, NATURAL, UNION_SHA, "b" * 64)

    def test_approved_bound_must_have_a_written_architect_reference(self):
        approval = dict(APPROVAL)
        approval["decision_reference"] = ""

        with self.assertRaisesRegex(ValueError, "written architect decision reference"):
            tool.build(UNION, approval, NATURAL, UNION_SHA, "b" * 64)


# ---------------------------------------------------------------------------
# The architect's amended G7.5 decision of 2026-12-02, committed as
# `docs/audits/fixtures/issue57-g7-5-architect-decision-2026-12-01.json`.
# The filename and measured union remain historical; the current decision
# classifies all four state metrics as diagnostic-only.

REPO_ROOT = Path(__file__).resolve().parents[2]
FIXTURES = REPO_ROOT / "docs" / "audits" / "fixtures"
UNION_PATH = FIXTURES / "issue57-g7-state-envelope-union-2026-11-30.json"
APPROVAL_PATH = FIXTURES / "issue57-g7-5-architect-decision-2026-12-01.json"
ORIGINAL_APPROVAL_PATH = FIXTURES / "issue57-g7-5-architect-decision-original-2026-12-01.json"
DECISION_REFERENCE = ("https://github.com/zenhit777/Claymore/issues/57"
                      "#issuecomment-7341180136")
# The 40x4 union of 2026-11-30, superseded by the physically restricted one.
SUPERSEDED_UNION_SHA256 = "95b507e7a705664362999c44b277b1de9bcb035af968118e31d9ef0ac8b90e98"


def committed_union() -> tuple[dict, str]:
    raw = UNION_PATH.read_bytes()
    return json.loads(raw), hashlib.sha256(raw).hexdigest()


def committed_approval() -> dict:
    return json.loads(APPROVAL_PATH.read_text(encoding="utf-8"))


def superseded_union() -> dict:
    """Rebuild the 40x4 union the architect hashed as 95b507e7… from committed inputs."""
    g7_union_envelope = importlib.import_module("g7_union_envelope")
    g3 = json.loads((FIXTURES / "issue57-g3-noise-floor-combined-2026-11-30.json")
                    .read_text(encoding="utf-8"))
    attribution = json.loads((FIXTURES / "issue57-g4-dtype-attribution-2026-11-30.json")
                             .read_text(encoding="utf-8"))
    full = g7_union_envelope.build(g3, attribution)
    payload = json.dumps(full, sort_keys=True, indent=1) + "\n"
    assert hashlib.sha256(payload.encode("utf-8")).hexdigest() == SUPERSEDED_UNION_SHA256, \
        "the superseded union must still re-derive byte-for-byte from committed inputs"
    return full


class CommittedArchitectDecision(unittest.TestCase):
    def test_committed_approval_validates_against_the_committed_union(self):
        union, union_sha = committed_union()
        validated = tool.validate_approval(union, committed_approval(), union_sha)
        self.assertEqual(validated["decision_date"], "2026-12-02")
        self.assertEqual(validated["decision_reference"], DECISION_REFERENCE)
        decisions = validated["decisions"]
        for metric in ("gdn_conv_state", "gdn_ssm_state", "kv_key", "kv_value"):
            self.assertEqual(decisions[metric]["disposition"], "diagnostic_only")
            self.assertNotIn("approved_bound", decisions[metric])
            self.assertTrue(decisions[metric]["reason"].strip())
        # The inherited diagnostic rationales retain their measured envelopes.
        self.assertIn("2.6707336646182718", decisions["gdn_ssm_state"]["reason"])
        self.assertIn("1.3709930183681083", decisions["kv_value"]["reason"])
        for metric in ("gdn_conv_state", "gdn_ssm_state", "kv_key", "kv_value"):
            reason = decisions[metric]["reason"].lower()
            self.assertIn("c2 architectural decision", reason)
            self.assertIn("g8.4", reason)
            self.assertIn("non-discriminating", reason)

    def test_original_decision_snapshot_preserves_the_2026_12_01_record(self):
        original = json.loads(ORIGINAL_APPROVAL_PATH.read_text(encoding="utf-8"))
        self.assertEqual(original["decision_date"], "2026-12-01")
        self.assertEqual(original["decision_reference"],
                         "https://github.com/zenhit777/Claymore/issues/57#issuecomment-7297401994")
        self.assertEqual(original["decisions"]["gdn_conv_state"]["disposition"], "approved_bound")
        self.assertEqual(original["decisions"]["kv_key"]["disposition"], "approved_bound")
        union, union_sha = committed_union()
        tool.validate_approval(union, original, union_sha)

    def test_committed_decision_carries_the_union_fingerprint_it_approves(self):
        _union, union_sha = committed_union()
        approval = committed_approval()
        self.assertEqual(approval["source_union_sha256"], union_sha)
        self.assertNotEqual(union_sha, SUPERSEDED_UNION_SHA256)
        self.assertEqual(approval["issue"], 57)
        self.assertEqual(approval["gate"], "G7.5")

    def test_committed_approval_is_refused_against_the_superseded_union(self):
        # The decision is bound to the physically restricted union. The 40x4
        # artefact it replaced carries a different fingerprint and must be
        # refused, so the phantom-pair contract can never come back approved.
        full = superseded_union()
        with self.assertRaisesRegex(ValueError, "does not match the approved source union"):
            tool.validate_approval(full, committed_approval(), SUPERSEDED_UNION_SHA256)

    def test_committed_decision_keeps_all_four_metrics_diagnostic_only(self):
        union, union_sha = committed_union()
        approval = committed_approval()
        for metric in ("gdn_conv_state", "gdn_ssm_state", "kv_key", "kv_value"):
            self.assertEqual(approval["decisions"][metric]["disposition"], "diagnostic_only")
            self.assertNotIn("approved_bound", approval["decisions"][metric])
        tool.validate_approval(union, approval, union_sha)

    def test_diagnostic_decision_cannot_carry_a_hidden_approved_bound(self):
        # C2 explicitly makes all four G7.5 state metrics diagnostic-only.
        # A bound must not remain attached as dormant metadata.
        union, union_sha = committed_union()
        for metric in ("gdn_conv_state", "gdn_ssm_state", "kv_key", "kv_value"):
            approval = json.loads(json.dumps(committed_approval()))
            approval["decisions"][metric]["approved_bound"] = 10.0
            with self.assertRaisesRegex(ValueError, "must not carry a bound"):
                tool.validate_approval(union, approval, union_sha)


# ---------------------------------------------------------------------------
# The committed G7.5 journals and comparisons. These tests pin reproducibility
# and coverage. The original overrun reports remain immutable historical
# evidence; C2's new comparison snapshots carry the current diagnostic-only
# interpretation. The informative F32 replay remains outside the CI exit gate.

SDPA_JOURNAL = REPO_ROOT / "docs" / "audits" / "logs" \
    / "issue-57-checkpoint-differential-sdpa-bf16-2026-12-01.txt"
F32_JOURNAL = REPO_ROOT / "docs" / "audits" / "logs" \
    / "issue-57-checkpoint-differential-2026-11-30.txt"
SDPA_COMPARISON = FIXTURES / "issue57-g7-5-natural-comparison-sdpa-bf16-c2-2026-12-02.json"
HISTORICAL_SDPA_COMPARISON = FIXTURES / "issue57-g7-5-natural-comparison-sdpa-bf16-2026-12-01.json"
F32_COMPARISON = FIXTURES / "issue57-g7-5-natural-comparison-f32-informative-c2-2026-12-02.json"
HISTORICAL_F32_COMPARISON = FIXTURES / "issue57-g7-5-natural-comparison-f32-informative-2026-12-01.json"


class CommittedJournalsAndComparisons(unittest.TestCase):
    def test_committed_journals_cover_thirty_thirty_ten_ten_on_both_passes(self):
        # Natural coverage is the physical set: 30 GDN layers carry conv/ssm,
        # 10 full-attention layers carry kv, on both causal passes — no pair
        # missing, no fictitious pair on a layer that owns no such tensor.
        union, _sha = committed_union()
        for journal in (SDPA_JOURNAL, F32_JOURNAL):
            natural = g4_compare.parse_natural_log(journal)
            for pass_name in ("prefill", "continuation"):
                self.assertIn(pass_name, natural["states"], journal.name)
                for metric, rows in union["per_layer"].items():
                    measured = natural["states"][pass_name][metric]
                    self.assertEqual(
                        {int(k) for k in measured},
                        {int(k) for k in rows},
                        f"{journal.name} {pass_name} {metric}",
                    )

    def test_historical_sdpa_overrun_report_remains_reproducible(self):
        # The original published overrun report and its 2026-12-01 decision
        # are immutable historical evidence; C2 gets a separate output file.
        union, union_sha = committed_union()
        approval = json.loads(ORIGINAL_APPROVAL_PATH.read_text(encoding="utf-8"))
        natural = g4_compare.parse_natural_log(SDPA_JOURNAL)
        rebuilt = tool.build(union, approval, natural, union_sha,
                             hashlib.sha256(SDPA_JOURNAL.read_bytes()).hexdigest())
        published = json.loads(HISTORICAL_SDPA_COMPARISON.read_text(encoding="utf-8"))
        self.assertEqual(published, rebuilt)
        self.assertEqual(published["summary"]["outside_approved_bounds"], 16)

    def test_historical_f32_overrun_report_remains_reproducible(self):
        union, union_sha = committed_union()
        approval = json.loads(ORIGINAL_APPROVAL_PATH.read_text(encoding="utf-8"))
        natural = g4_compare.parse_natural_log(F32_JOURNAL)
        rebuilt = tool.build(union, approval, natural, union_sha,
                             hashlib.sha256(F32_JOURNAL.read_bytes()).hexdigest())
        published = json.loads(HISTORICAL_F32_COMPARISON.read_text(encoding="utf-8"))
        self.assertEqual(published, rebuilt)
        self.assertEqual(published["summary"]["outside_approved_bounds"], 12)

    def test_committed_c2_sdpa_comparison_re_derives_from_committed_inputs(self):
        # `g7_state_compare.py ... --check` as a unit test: the C2 diagnostic
        # snapshot is exactly what the committed union, decision and journal
        # produce. Reproducibility, not a numerical acceptance verdict.
        union, union_sha = committed_union()
        natural = g4_compare.parse_natural_log(SDPA_JOURNAL)
        rebuilt = tool.build(union, committed_approval(), natural, union_sha,
                             hashlib.sha256(SDPA_JOURNAL.read_bytes()).hexdigest())
        published = json.loads(SDPA_COMPARISON.read_text(encoding="utf-8"))
        self.assertEqual(published, rebuilt)

    def test_committed_informative_f32_comparison_re_derives_without_gating(self):
        # Same reproducibility pin on the informative F32 replay: the committed
        # JSON must keep re-deriving from the committed journal and approval —
        # while the test asserts no inside/outside verdict, so the informative
        # measurement stays off any CI gate.
        union, union_sha = committed_union()
        natural = g4_compare.parse_natural_log(F32_JOURNAL)
        rebuilt = tool.build(union, committed_approval(), natural, union_sha,
                             hashlib.sha256(F32_JOURNAL.read_bytes()).hexdigest())
        published = json.loads(F32_COMPARISON.read_text(encoding="utf-8"))
        self.assertEqual(published, rebuilt)
        # The published informative result is marked as such, and its status
        # never claims approval of anything.
        self.assertNotEqual(published["status"], "approved")

    def test_measurement_on_a_layer_the_union_does_not_own_is_refused(self):
        # "Absence de mesure fictive sur des couches inexistantes": a natural
        # state value at a layer the physical union does not carry is either a
        # fabricated measurement or a stale journal — fail closed on both.
        natural = {
            "states": {
                name: {metric: dict(rows) for metric, rows in pass_states.items()}
                for name, pass_states in NATURAL["states"].items()
            }
        }
        natural["states"]["prefill"]["kv_key"]["2"] = 0.30
        with self.assertRaisesRegex(ValueError, "unmeasured union layer"):
            tool.build(UNION, APPROVAL, natural, UNION_SHA, "b" * 64)


if __name__ == "__main__":
    unittest.main()
