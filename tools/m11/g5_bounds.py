#!/usr/bin/env python3
"""Issue #57 gate G5: derive *candidate* numerical bounds from the G3 envelope.

G5 is a derivation step, not a decision. It reads the G3 noise-floor report
(produced by ``crates/claymore-model-clover/tests/issue_57_g3_noise_floor.rs``)
and turns the measured worst-case deviations into power-of-two candidates, in
the same notation as the bounds already pinned by the audit (``2^-7`` BF16
primitive spacing, ``1e-6`` FP32 gate, ``2e-6`` FP32 recurrent state, relative
L2 ``1.0``).

What this tool guarantees:

* **Only relative metrics are derived from.** Absolute quantities are not
  comparable across layers and would smuggle a scale choice into a bound.
* **A candidate is never below what was measured.** On a metric that is a
  proportion capped by 1, rounding *up* to the next power of two collapses every
  envelope above 0.5 onto ``1.0`` — a bound nothing can ever cross, so it
  certifies nothing. The rounding therefore applies **only while it stays
  strictly below 1.0** (architect decision on issue #57, 2026-11-30, which
  replaces the earlier unconditional rule); otherwise the measured envelope
  itself is the candidate, with no margin, and can only be tightened by more
  measurement, never by rounding down.
* **The pinned bounds are recorded, untouched.** ``pinned_unchanged`` repeats the
  values the audit already fixed; nothing here relaxes them.
* **Provenance is sealed.** The report digest, the variant set and the prompt
  digests are written into the output. ``--check`` re-verifies them, so a bounds
  file can never silently drift away from the run that produced it.
* **A bound is never below the envelope it derives from.** The envelope is the
  maximum of the controls, so a bound under it is violated by the control
  itself. Display rounding can never lower a bound: ``0.695482`` prints
  identically to ``0.6954822954822955`` at six decimals yet is strictly smaller
  as a double. Both the write and the ``--check`` paths refuse such a derivation
  (non-zero exit); comparisons run on the doubles, never on formatted strings
  (architect erratum on issue #57, 2026-11-30, permanent precedence rule).
* **Anything at or above 1.0 is escalated, not bounded.** A relative deviation
  of that size means the quantity stopped resembling its reference: a bound
  would hide it. The tool says so and marks the metric ``escalate``.
* **An envelope of exactly 0.0 is escalated too.** Nothing observed is not a
  tolerance: rounding zero up would hand out ``2**-126``, i.e. "bit-identical",
  as a bound the campaign never established. The metric goes to ``escalations``
  with no candidate, which makes the run exit non-zero (also under ``--check``),
  so a short campaign cannot silently pass as a derivation.

The output file is labelled with the architect's decision of 2026-11-30: bounds
he approved in writing on issue #57 carry ``approved_architect_2026-11-30`` per
metric, the rest stay ``proposed_unapproved``. The decision table wrote
``routing_layer_disagreement`` as a six-decimal display truncation of its
envelope; the architect's erratum of the same day (comment 7284920880) settles
the normative value as the exact machine value ``0.6954822954822955``, compared
in double precision with ``<=``, and gives the truncated figure no normative
value. **No test may consume a bound that is not approved**, and recording the
decision here (rather than by hand-editing the JSON) is what keeps ``--check``
able to re-derive the file: an approval lost by regeneration would silently
reopen the gate.

CPU only; reads JSON, writes JSON, touches nothing else.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

SCHEMA_VERSION = 1
STATUS = "partially_approved_architect_2026-11-30"
REQUIRES = (
    "written architect approval on issue #57 (gate G6) before any test consumes "
    "these values; only metrics carrying an approved status may be consumed, and "
    "the audit and the CI gate keep pointing at this file only after that approval"
)

ARCHITECT_DECISION_REFERENCE = (
    "https://github.com/zenhit777/Claymore/issues/57#issuecomment-7278141224"
)

# Architect erratum of 2026-11-30: corrects the display truncation written in
# the decision table for routing_layer_disagreement and states the permanent
# precedence rules (machine value wins; a display rounding never lowers a
# bound; a bound below its envelope is a derivation error).
ARCHITECT_ERRATUM_REFERENCE = (
    "https://github.com/zenhit777/Claymore/issues/57#issuecomment-7284920880"
)

# The architect's written decision on issue #57 (2026-11-30). This is a record of
# a decision, not a derivation: the tool only transcribes it onto the metrics it
# re-derives, and refuses to claim approval for anything else.
APPROVED_STATUS = "approved_architect_2026-11-30"
UNAPPROVED_STATUS = "proposed_unapproved"

APPROVALS: dict = {
    "expert_set_divergence": {
        "status": APPROVED_STATUS,
        "approved_bound": 0.5,
        "approved_notation": "2^-1",
        "scope": (
            "characterises routing-decision sensitivity on the 8-prompt G3 fixture; "
            "judges a natural comparison (Claymore vs upstream, later CUDA vs CPU); "
            "no fidelity claim on recurrent states; another fixture needs a new derivation"
        ),
    },
    "terminal_top1_disagreement": {
        "status": APPROVED_STATUS,
        "approved_bound": 0.75,
        "approved_notation": "envelope (no margin)",
        "scope": (
            "same scope as expert_set_divergence; the exact routing parity of natural "
            "runs is never an acceptance criterion"
        ),
    },
    "terminal_top10_disagreement": {
        "status": APPROVED_STATUS,
        "approved_bound": 0.65,
        "approved_notation": "envelope (no margin)",
        "scope": "same scope as expert_set_divergence",
    },
    "routing_layer_disagreement": {
        "status": APPROVED_STATUS,
        # The decision table wrote this bound as a six-decimal display truncation
        # of the measured envelope. The architect's erratum of
        # 2026-11-30 (comment 7284920880) rules that the normative value is the
        # exact machine value of the envelope in the committed G3 report, compared
        # in double precision with `<=`, and that the truncated figure has no
        # normative value. It is therefore recorded nowhere as a bound; the note
        # below keeps the provenance of the correction.
        "approved_bound": 0.6954822954822955,
        "approved_notation": "envelope (no margin)",
        "approval_note": (
            "the decision table wrote this bound as a six-decimal display truncation "
            "of the measured envelope; the architect's erratum of 2026-11-30 "
            f"({ARCHITECT_ERRATUM_REFERENCE}) fixes the normative value to the exact "
            "machine value of the envelope in the committed G3 report, compared in "
            "double precision with <=, and gives the truncated figure no normative "
            "value"
        ),
        "scope": "same scope as expert_set_divergence",
    },
    "max_state_rel_l2": {
        "status": UNAPPROVED_STATUS,
        "reason": (
            "not approved: approving it would ratify a bound that natural divergence "
            "already violates, and 1.0 means decorrelation; replaced at G7 from the "
            "layer-wise union of G3 and the upstream FP32 branch"
        ),
    },
    "per_layer_state_rel_l2": {
        "status": UNAPPROVED_STATUS,
        "reason": (
            "not approved, same ground as max_state_rel_l2; derived at G7 from the "
            "layer-wise union, and committed before any natural re-comparison"
        ),
    },
}

# Notation used when the bound is the measured envelope itself.
ENVELOPE_NOTATION = "envelope (no margin)"
ROUNDING_RULE = (
    "measured envelope; rounded up to the next power of two only while that stays "
    "strictly below 1.0, otherwise the envelope itself without margin "
    "(architect decision on issue #57, 2026-11-30)"
)

# Bounds already pinned by the #57 audit. Recorded for contrast: G5 proposes
# noise-floor bounds for the *routing decision*, it does not move these.
PINNED_UNCHANGED = {
    "bf16_primitive_relative_spacing": {"value": 2.0**-7, "notation": "2^-7"},
    "fp32_gate_absolute": {"value": 1e-6, "notation": "1e-6"},
    "fp32_recurrent_state_absolute": {"value": 2e-6, "notation": "2e-6"},
    "relative_l2": {"value": 1.0, "notation": "1.0"},
}

# The relative metrics G3 reports and G5 may bound.
RELATIVE_METRICS = (
    "expert_set_divergence",
    "terminal_top1_disagreement",
    "terminal_top10_disagreement",
    "max_state_rel_l2",
)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def next_power_of_two(value: float) -> tuple[int, float]:
    """Smallest ``2**exponent`` that is >= ``value``.

    Callers must screen an empty envelope first (see :func:`empty_envelope_entry`): a
    bound of ``2**-126`` derived from a measurement of exactly ``0.0`` would
    present "must be bit-identical" as a tolerance, which is not a bound at all.
    """
    if value <= 0.0:
        raise ValueError("an empty envelope yields no candidate bound")
    exponent = math.ceil(math.log2(value))
    return exponent, 2.0**exponent


def relative_bound(measured: float) -> tuple[int | None, float, str]:
    """Candidate bound for a relative metric: ``(exponent, bound, notation)``.

    Every metric here is a proportion capped by ``1.0``, so the unconditional
    power-of-two rounding maps any envelope above ``0.5`` onto ``1.0``. A bound of
    ``1.0`` on such a metric is empty — no measurement can cross it — which is why
    the architect replaced the rule (issue #57, 2026-11-30): round up to the next
    power of two **only while the result stays strictly below 1.0**, otherwise the
    measured envelope is the bound, without margin. ``exponent`` is ``None`` in
    that second case, because the bound is then not a power of two.
    """
    exponent, rounded = next_power_of_two(measured)
    if rounded < 1.0:
        return exponent, rounded, notation(exponent, rounded)
    return None, measured, ENVELOPE_NOTATION


def empty_envelope_entry(measured: float, rule: str, measured_at: dict | None = None) -> dict:
    """The verdict for a metric whose measured envelope is exactly zero."""
    entry = {
        "measured_envelope": measured,
        "exponent": None,
        "candidate_bound": None,
        "notation": "none",
        "rule": rule,
        "escalate": True,
        "reason": EMPTY_ENVELOPE_REASON,
    }
    if measured_at is not None:
        entry["measured_at"] = measured_at
    return entry


EMPTY_ENVELOPE_REASON = (
    "the measured envelope is exactly 0.0: no deviation was observed in this sample, "
    "which is a missing measurement rather than a tolerance — deriving a bound from it "
    "would assert bit-exactness the campaign did not establish. Run the full 8 prompt x "
    "9 variant campaign, or have the architect state an explicit floor."
)


def notation(exponent: int, value: float) -> str:
    if value == 0.0:
        return "0"
    if exponent <= 0:
        return f"2^-{-exponent}"
    return f"2^{exponent}"


def collect(report: dict) -> tuple[dict, dict]:
    envelope = report.get("envelope", {}).get("worst_deviation")
    if not isinstance(envelope, dict) or not envelope:
        raise SystemExit(
            "the report carries no envelope.worst_deviation: run the G3 campaign first "
            "(issue_57_g3_noise_floor, --ignored)"
        )
    missing = [metric for metric in RELATIVE_METRICS if metric not in envelope]
    if missing:
        raise SystemExit(f"report envelope is missing relative metrics: {missing}")

    candidates: dict = {}
    escalations: dict = {}
    for metric in RELATIVE_METRICS:
        measured = float(envelope[metric])
        if measured <= 0.0:
            entry = empty_envelope_entry(
                measured,
                "measured envelope; power-of-two rounding while strictly below 1.0 "
                "(not applied: the envelope is empty)",
            )
            escalations[metric] = entry
            continue
        exponent, bound, nota = relative_bound(measured)
        entry = {
            "measured_envelope": measured,
            "exponent": exponent,
            "candidate_bound": bound,
            "notation": nota,
            "rule": ROUNDING_RULE,
        }
        if measured >= 1.0:
            entry["escalate"] = True
            entry["reason"] = (
                "the measured relative deviation reaches the reference magnitude: a "
                "bound here would mask a divergence that is no longer numerical noise"
            )
            escalations[metric] = entry
        else:
            candidates[metric] = entry

    # Worst per-layer state growth, recomputed from the per-prompt detail so the
    # bound cannot be looser than the deepest layer actually measured.
    deepest = 0.0
    deepest_where: dict = {}
    for prompt in report.get("prompts", []):
        for variant in prompt.get("variants", []):
            for layer_state in variant.get("per_layer_state", []):
                for key in ("conv_rel_l2", "ssm_rel_l2", "kv_keys_rel_l2", "kv_values_rel_l2"):
                    value = float(layer_state.get(key, 0.0))
                    if value > deepest:
                        deepest = value
                        deepest_where = {
                            "prompt": prompt.get("prompt"),
                            "variant": variant.get("variant"),
                            "layer": layer_state.get("layer"),
                            "state": key,
                        }
    if deepest <= 0.0:
        escalations["per_layer_state_rel_l2"] = empty_envelope_entry(
            deepest,
            "deepest per-layer state relative L2 across all prompts and variants; "
            "power-of-two rounding while strictly below 1.0 (not applied: the envelope is empty)",
            deepest_where,
        )
    else:
        exponent, bound, nota = relative_bound(deepest)
        state_entry = {
            "measured_envelope": deepest,
            "exponent": exponent,
            "candidate_bound": bound,
            "notation": nota,
            "measured_at": deepest_where,
            "rule": "deepest per-layer state relative L2 across all prompts and variants; "
                    + ROUNDING_RULE,
        }
        if deepest >= 1.0:
            state_entry["escalate"] = True
            state_entry["reason"] = (
                "state relative L2 reached the reference magnitude: confront the G4 "
                "divergence chain before proposing any bound"
            )
            escalations[f"per_layer_state:{deepest_where.get('state')}"] = state_entry
        else:
            candidates["per_layer_state_rel_l2"] = state_entry

    # Per-layer expert-set agreement: the routing decision bound is the complement
    # of the *minimum* per-layer Jaccard ever observed (worst layer, worst prompt).
    worst_jaccard = 1.0
    worst_where: dict = {}
    for prompt in report.get("prompts", []):
        for variant in prompt.get("variants", []):
            value = float(variant.get("min_layer_expert_jaccard", 1.0))
            if value < worst_jaccard:
                worst_jaccard = value
                worst_where = {
                    "prompt": prompt.get("prompt"),
                    "variant": variant.get("variant"),
                }
    divergence = 1.0 - worst_jaccard
    if divergence <= 0.0:
        escalations["routing_layer_disagreement"] = empty_envelope_entry(
            divergence,
            "one minus the minimum per-layer expert-set Jaccard; power-of-two rounding "
            "while strictly below 1.0 (not applied: no layer ever disagreed in this sample)",
            worst_where,
        )
    else:
        exponent, bound, nota = relative_bound(divergence)
        routing_entry = {
            "measured_envelope": divergence,
            "worst_layer_jaccard": worst_jaccard,
            "measured_at": worst_where,
            "exponent": exponent,
            "candidate_bound": bound,
            "notation": nota,
            "rule": "one minus the minimum per-layer expert-set Jaccard; " + ROUNDING_RULE,
        }
        if divergence >= 1.0:
            routing_entry["escalate"] = True
            routing_entry["reason"] = (
                "at least one layer selected a completely disjoint expert set under a "
                "one-ULP or reduction-order change: report it to the architect instead of "
                "bounding it"
            )
            escalations["routing_layer_disagreement"] = routing_entry
        else:
            candidates["routing_layer_disagreement"] = routing_entry

    return candidates, escalations


def bounds_below_envelope(bounds: dict) -> list[str]:
    """Derivation errors: any bound strictly below the envelope it derives from.

    The envelope is the maximum of the controls, so a bound under it is crossed by
    the control itself — the bound is unmeasurable, not tighter. A display rounding
    can never lower a bound: ``0.695482`` prints identically to
    ``0.6954822954822955`` at six decimals and is still strictly smaller as a
    double. The comparison therefore runs on the doubles, never on formatted
    strings (architect erratum on issue #57, 2026-11-30, rule 3: a bound below the
    envelope is a derivation error and the tool must refuse it).
    """
    violations: list[str] = []
    for section in ("proposed_bounds", "escalations"):
        for metric, entry in bounds.get(section, {}).items():
            measured = entry.get("measured_envelope")
            if not isinstance(measured, (int, float)):
                continue
            for key in ("candidate_bound", "approved_bound"):
                bound = entry.get(key)
                if isinstance(bound, (int, float)) and bound < measured:
                    violations.append(
                        f"{section}[{metric}].{key} = {bound!r} is strictly below the "
                        f"measured envelope {measured!r}: the control violates its own "
                        "bound (a display truncation cannot lower a bound — see the "
                        f"architect erratum, {ARCHITECT_ERRATUM_REFERENCE})"
                    )
    return violations


def stamp_approval(entries: dict) -> None:
    """Transcribe the architect's written decision onto derived entries, in place.

    Approval is never invented here: a metric the decision does not mention stays
    ``proposed_unapproved``, and a metric it approves only carries the approved
    value when **this very derivation** reproduces it. If a future run derives a
    different envelope, the approval is withheld with an explicit reason instead of
    being re-stamped onto unrelated numbers — otherwise a new measurement would
    inherit a decision written for another fixture.
    """
    for metric, entry in entries.items():
        decision = APPROVALS.get(metric)
        if decision is None:
            entry["status"] = UNAPPROVED_STATUS
            continue
        if decision["status"] != APPROVED_STATUS:
            entry["status"] = UNAPPROVED_STATUS
            entry.setdefault("reason", decision["reason"])
            continue
        expected = decision["approved_bound"]
        derived = entry.get("candidate_bound")
        if derived != expected:
            entry["status"] = UNAPPROVED_STATUS
            entry["reason"] = (
                f"the architect approved {expected} on the 2026-11-30 G3 fixture, but this "
                f"derivation yields {derived}: the approval does not apply to this run and "
                "must be re-derived, not transcribed"
            )
            continue
        entry["status"] = APPROVED_STATUS
        entry["approved_bound"] = expected
        entry["approved_notation"] = decision["approved_notation"]
        entry["approved_reference"] = ARCHITECT_DECISION_REFERENCE
        entry["scope"] = decision["scope"]
        if "approval_note" in decision:
            entry["approval_note"] = decision["approval_note"]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", type=Path, required=True,
                        help="G3 noise-floor report JSON")
    parser.add_argument("--out", type=Path,
                        default=Path("docs/audits/fixtures/issue57-g5-proposed-bounds.json"))
    parser.add_argument("--check", action="store_true",
                        help="verify an existing bounds file against the report instead "
                             "of writing one")
    args = parser.parse_args()

    report_bytes = args.report.read_bytes()
    report = json.loads(report_bytes)
    if report.get("gate") != "G3":
        raise SystemExit(f"{args.report}: not a G3 report (gate={report.get('gate')!r})")
    digest = hashlib.sha256(report_bytes).hexdigest()

    bounds = {
        "schema_version": SCHEMA_VERSION,
        "issue": 57,
        "gate": "G5",
        "status": STATUS,
        "requires": REQUIRES,
        "derivation": {
            "metric_domain": "relative metrics only",
            "rounding": ROUNDING_RULE,
            "escalation_threshold": 1.0,
            "source_variants": report.get("variants", []),
            "prompt_count": len(report.get("prompts", [])),
            "prompt_digests": [
                {"prompt": prompt.get("prompt"), "sha256": prompt.get("prompt_sha256")}
                for prompt in report.get("prompts", [])
            ],
        },
        "architect_decision": {
            "date": "2026-11-30",
            "reference": ARCHITECT_DECISION_REFERENCE,
            "scope_note": (
                "partial approval (gate G6): the four approved bounds characterise "
                "routing-decision sensitivity on this 8-prompt fixture and judge natural "
                "comparisons only; max_state_rel_l2 and per_layer_state_rel_l2 stay "
                "proposed_unapproved and are re-derived at G7. The earlier G5 rounding rule "
                "is superseded; exact natural routing parity is never an acceptance criterion."
            ),
        },
        "source_report": {
            "path": str(args.report),
            "sha256": digest,
            "config_sha256": report.get("config_sha256"),
            "index_sha256": report.get("index_sha256"),
            "prompt_fixture": report.get("prompt_fixture"),
            "prompt_fixture_sha256": report.get("prompt_fixture_sha256"),
        },
        "pinned_unchanged": PINNED_UNCHANGED,
        "proposed_bounds": {},
        "escalations": {},
    }
    candidates, escalations = collect(report)
    stamp_approval(candidates)
    stamp_approval(escalations)
    bounds["proposed_bounds"] = candidates
    bounds["escalations"] = escalations

    violations = bounds_below_envelope(bounds)
    if violations:
        print("derivation error: bound strictly below the measured envelope "
              "(architect erratum on issue #57, 2026-11-30):", file=sys.stderr)
        for violation in violations:
            print(f"  {violation}", file=sys.stderr)
        return 6

    print(f"G5 candidate bounds from {args.report} (report sha256 {digest[:16]}):")
    for metric, entry in sorted(candidates.items()):
        print(
            f"  {metric:32s} measured={entry['measured_envelope']:.6g} "
            f"-> candidate {entry['notation']} ({entry['candidate_bound']:.6g}) "
            f"[{entry['status']}]"
        )
    for metric, entry in sorted(escalations.items()):
        print(
            f"  ESCALATE {metric:23s} measured={entry['measured_envelope']:.6g} "
            f"— {entry['reason']}"
        )
    print("  pinned bounds recorded unchanged: "
          + ", ".join(PINNED_UNCHANGED))

    if args.check:
        if not args.out.is_file():
            print(f"{args.out}: no bounds file to check", file=sys.stderr)
            return 2
        existing = json.loads(args.out.read_text())
        if existing.get("source_report", {}).get("sha256") != digest:
            print(
                f"{args.out}: bound to report sha256 "
                f"{existing.get('source_report', {}).get('sha256')}, not {digest}",
                file=sys.stderr,
            )
            return 3
        existing_violations = bounds_below_envelope(existing)
        if existing_violations:
            print("derivation error in the checked file: bound strictly below the "
                  "measured envelope (architect erratum on issue #57, 2026-11-30):",
                  file=sys.stderr)
            for violation in existing_violations:
                print(f"  {violation}", file=sys.stderr)
            return 6
        if existing.get("proposed_bounds") != candidates:
            print(
                f"{args.out}: proposed bounds differ from this derivation; the report "
                "or the tool changed since the file was written",
                file=sys.stderr,
            )
            return 4
        print(f"check ok: {args.out} matches this report")
        if escalations:
            # A file that only escalates is not a derivation the pipeline may rest
            # on: report it as non-final even when it matches the report.
            print(
                f"{args.out}: {len(escalations)} metric(s) escalated, no bound to consume",
                file=sys.stderr,
            )
            return 5
        return 0

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(bounds, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.out} ({STATUS}; {REQUIRES})")
    if escalations:
        # An escalation is a finding, not a bound: the run must not look green.
        return 5
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
