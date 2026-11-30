#!/usr/bin/env python3
"""Issue #57 G7.5: compare natural state divergence only with written approvals.

The G7.2/G7.4 union is a measurement artifact, not an approval. This tool
requires a separate architect decision file tied to the exact SHA-256 of that
union. Every state metric must be explicitly classified as either
approved_bound or diagnostic_only. No candidate or escalated metric is
silently consumed as a tolerance.

This comparison is CPU/log-only. It does not load a checkpoint, initialize
CUDA, query a device, or change any primitive tolerance.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from pathlib import Path

from g4_compare import F32_MIN_NORMAL, STATE_STAGES, parse_natural_log

SCHEMA_VERSION = 1
DECISION_DISPOSITIONS = {"approved_bound", "diagnostic_only"}
DECISION_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
METRICS = tuple(STATE_STAGES)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def finite_nonnegative(value: object, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field} must be a finite non-negative number")
    number = float(value)
    if not math.isfinite(number) or number < 0.0:
        raise ValueError(f"{field} must be a finite non-negative number")
    return number


def validate_approval(union: dict, approval: dict, union_sha256: str) -> dict:
    """Validate the written G7.5 decision against the exact committed union."""
    if union.get("issue") != 57 or union.get("gate") != "G7.2 / G7.4":
        raise ValueError("source union is not the issue #57 G7.2/G7.4 artifact")
    if approval.get("issue") != 57 or approval.get("gate") != "G7.5":
        raise ValueError("approval is not an issue #57 G7.5 decision")
    if approval.get("source_union_sha256") != union_sha256:
        raise ValueError("approval source_union_sha256 does not match the approved source union")

    decision_date = approval.get("decision_date")
    if not isinstance(decision_date, str) or not DECISION_DATE.fullmatch(decision_date):
        raise ValueError("decision_date must be an ISO YYYY-MM-DD date")
    reference = approval.get("decision_reference")
    if not isinstance(reference, str) or not reference.startswith("https://github.com/"):
        raise ValueError("a written architect decision reference is required")

    decisions = approval.get("decisions")
    if not isinstance(decisions, dict):
        raise ValueError("decisions must be an object")
    missing = sorted(set(METRICS) - set(decisions))
    if missing:
        raise ValueError(f"decision required for {missing[0]}")
    unknown = sorted(set(decisions) - set(METRICS))
    if unknown:
        raise ValueError(f"unknown metric {unknown[0]}")

    per_layer = union.get("per_layer")
    if not isinstance(per_layer, dict) or set(per_layer) != set(METRICS):
        raise ValueError("source union must contain exactly the four G7 state metrics")

    normalized: dict[str, dict] = {}
    for metric in METRICS:
        decision = decisions[metric]
        if not isinstance(decision, dict):
            raise ValueError(f"decision for {metric} must be an object")
        disposition = decision.get("disposition")
        if disposition not in DECISION_DISPOSITIONS:
            raise ValueError(f"unsupported disposition for {metric}: {disposition!r}")

        layers = per_layer[metric]
        if not isinstance(layers, dict) or not layers:
            raise ValueError(f"union has no layer measurements for {metric}")
        envelope = max(
            finite_nonnegative(row.get("envelope_union"), f"{metric} envelope")
            for row in layers.values()
        )

        if disposition == "approved_bound":
            bound = finite_nonnegative(
                decision.get("approved_bound"), f"{metric} approved_bound"
            )
            if bound < envelope:
                raise ValueError(
                    f"approved bound for {metric} is below the union envelope "
                    f"({bound:.17g} < {envelope:.17g})"
                )
            normalized[metric] = {
                "disposition": disposition,
                "approved_bound": bound,
                "union_envelope": envelope,
            }
        else:
            reason = decision.get("reason")
            if not isinstance(reason, str) or not reason.strip():
                raise ValueError(f"diagnostic_only decision for {metric} needs a reason")
            if "approved_bound" in decision:
                raise ValueError(f"diagnostic_only decision for {metric} must not carry a bound")
            normalized[metric] = {
                "disposition": disposition,
                "reason": reason.strip(),
                "union_envelope": envelope,
            }
    return {
        "decision_date": decision_date,
        "decision_reference": reference,
        "decisions": normalized,
    }


def build(
    union: dict,
    approval: dict,
    natural: dict,
    union_sha256: str,
    natural_sha256: str,
) -> dict:
    """Build the G7.5 comparison; fail closed on missing decisions or coverage."""
    validated = validate_approval(union, approval, union_sha256)
    states = natural.get("states")
    if not isinstance(states, dict) or not states:
        raise ValueError("natural log contains no state passes")
    missing_passes = sorted({"prefill", "continuation"} - set(states))
    if missing_passes:
        raise ValueError(f"missing natural pass {missing_passes[0]}")
    unknown_passes = sorted(set(states) - {"prefill", "continuation"})
    if unknown_passes:
        raise ValueError(f"unknown natural pass {unknown_passes[0]}")

    comparisons: list[dict] = []
    diagnostic_cases: list[dict] = []
    union_layers = {
        metric: {int(layer) for layer in rows}
        for metric, rows in union["per_layer"].items()
    }

    for pass_name, pass_states in sorted(states.items()):
        if not isinstance(pass_states, dict):
            raise ValueError(f"natural state pass {pass_name} is malformed")
        unknown_stages = sorted(set(pass_states) - set(METRICS))
        if unknown_stages:
            raise ValueError(f"unknown natural state metric {unknown_stages[0]} in {pass_name}")

        for metric in METRICS:
            layer_values = pass_states.get(metric)
            if not isinstance(layer_values, dict):
                raise ValueError(f"missing natural measurement for {metric} in {pass_name}")
            expected = union_layers[metric]
            actual = {int(layer) for layer in layer_values}
            missing = sorted(expected - actual)
            if missing:
                raise ValueError(
                    f"missing natural measurement for {metric} in {pass_name} at L{missing[0]:02d}"
                )
            extra = sorted(actual - expected)
            if extra:
                raise ValueError(
                    f"natural measurement for {metric} in {pass_name} has unmeasured "
                    f"union layer L{extra[0]:02d}"
                )

            decision = validated["decisions"][metric]
            for layer in sorted(expected):
                raw_value = layer_values[layer] if layer in layer_values else layer_values[str(layer)]
                value = finite_nonnegative(
                    raw_value, f"{pass_name} {metric} L{layer} natural_rel_l2"
                )
                common = {
                    "pass": pass_name,
                    "metric": metric,
                    "layer": layer,
                    "natural_rel_l2": value,
                    "union_envelope": decision["union_envelope"],
                }
                if decision["disposition"] == "diagnostic_only":
                    diagnostic_cases.append({
                        **common,
                        "verdict": "diagnostic_only",
                        "reason": decision["reason"],
                    })
                    continue

                bound = decision["approved_bound"]
                if value < F32_MIN_NORMAL and bound < F32_MIN_NORMAL:
                    verdict = "not_comparable"
                    reason = (
                        "natural value and approved bound are below the smallest positive "
                        "normal F32 value"
                    )
                elif value <= bound:
                    verdict = "inside_approved_bound"
                    reason = "natural relative L2 is within the architect-approved bound"
                else:
                    verdict = "outside_approved_bound"
                    reason = "natural relative L2 exceeds the architect-approved bound"
                comparisons.append({
                    **common,
                    "approved_bound": bound,
                    "verdict": verdict,
                    "reason": reason,
                })

    outside = [case for case in comparisons if case["verdict"] == "outside_approved_bound"]
    return {
        "schema_version": SCHEMA_VERSION,
        "issue": 57,
        "gate": "G7.5",
        "status": "outside_approved_bounds" if outside else "measured_pending_architect_review",
        "decision": {
            "date": validated["decision_date"],
            "reference": validated["decision_reference"],
        },
        "source_union": {"sha256": union_sha256},
        "source_natural_log": {"sha256": natural_sha256},
        "comparisons": comparisons,
        "diagnostic_cases": diagnostic_cases,
        "outside_approved_bounds_cases": outside,
        "summary": {
            "approved_cases": len(comparisons),
            "inside_approved_bounds": sum(
                1 for case in comparisons if case["verdict"] == "inside_approved_bound"
            ),
            "not_comparable": sum(
                1 for case in comparisons if case["verdict"] == "not_comparable"
            ),
            "outside_approved_bounds": len(outside),
            "diagnostic_only_cases": len(diagnostic_cases),
        },
        "note": (
            "This is a measurement against the architect's explicit G7.5 decision, not an "
            "automatic approval or issue closure. Diagnostic-only metrics are reported but "
            "never used as acceptance gates. No primitive tolerance is changed."
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--union", type=Path, required=True, help="committed G7.2/G7.4 union JSON")
    parser.add_argument("--approval", type=Path, required=True, help="separate written G7.5 architect decision JSON")
    parser.add_argument("--natural-log", type=Path, required=True, help="natural CPU differential log")
    parser.add_argument("--out", type=Path, required=True, help="G7.5 comparison JSON")
    parser.add_argument("--check", action="store_true", help="re-derive and compare with --out")
    args = parser.parse_args()

    union_bytes = args.union.read_bytes()
    natural_bytes = args.natural_log.read_bytes()
    union = json.loads(union_bytes)
    approval = json.loads(args.approval.read_text(encoding="utf-8"))
    natural = parse_natural_log(args.natural_log)
    result = build(
        union,
        approval,
        natural,
        hashlib.sha256(union_bytes).hexdigest(),
        hashlib.sha256(natural_bytes).hexdigest(),
    )
    payload = json.dumps(result, sort_keys=True, indent=2) + "\n"

    if args.check:
        if not args.out.is_file():
            print(f"missing {args.out}", file=sys.stderr)
            return 2
        if args.out.read_text(encoding="utf-8") != payload:
            print(f"{args.out} does not re-derive from the approved inputs", file=sys.stderr)
            return 3
        print(f"check ok: {args.out} matches the approved G7.5 decision and natural log")
    else:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(payload, encoding="utf-8")
        print(
            f"G7.5: {result['summary']['inside_approved_bounds']} inside, "
            f"{result['summary']['outside_approved_bounds']} outside, "
            f"{result['summary']['diagnostic_only_cases']} diagnostic-only"
        )
    return 1 if result["outside_approved_bounds_cases"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
