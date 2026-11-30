#!/usr/bin/env python3
"""TDD tests for the fail-closed G7.5 natural-state comparison."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import g7_state_compare as tool  # noqa: E402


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


if __name__ == "__main__":
    unittest.main()
