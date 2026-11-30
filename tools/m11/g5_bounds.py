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
* **A candidate is never below what was measured.** It is the measured envelope
  rounded *up* to the next power of two, so the floor can only be tightened by
  more measurement, never by rounding down.
* **The pinned bounds are recorded, untouched.** ``pinned_unchanged`` repeats the
  values the audit already fixed; nothing here relaxes them.
* **Provenance is sealed.** The report digest, the variant set and the prompt
  digests are written into the output. ``--check`` re-verifies them, so a bounds
  file can never silently drift away from the run that produced it.
* **Anything at or above 1.0 is escalated, not bounded.** A relative deviation
  of that size means the quantity stopped resembling its reference: a bound
  would hide it. The tool says so and marks the metric ``escalate``.
* **An envelope of exactly 0.0 is escalated too.** Nothing observed is not a
  tolerance: rounding zero up would hand out ``2**-126``, i.e. "bit-identical",
  as a bound the campaign never established. The metric goes to ``escalations``
  with no candidate, which makes the run exit non-zero (also under ``--check``),
  so a short campaign cannot silently pass as a derivation.

The output file is labelled ``proposed_unapproved``. **No test may consume it
before the architect approves it in writing on issue #57** (gate G6), and
approving it is the architect's act, not this tool's.

CPU only; reads JSON, writes JSON, touches nothing else.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

SCHEMA_VERSION = 1
STATUS = "proposed_unapproved"
REQUIRES = (
    "written architect approval on issue #57 (gate G6) before any test consumes "
    "these values; the audit and the CI gate keep pointing at this file only "
    "after that approval"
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
                "measured envelope rounded up to the next power of two "
                "(not applied: the envelope is empty)",
            )
            escalations[metric] = entry
            continue
        exponent, bound = next_power_of_two(measured)
        entry = {
            "measured_envelope": measured,
            "exponent": exponent,
            "candidate_bound": bound,
            "notation": notation(exponent, bound),
            "rule": "measured envelope rounded up to the next power of two",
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
            "deepest per-layer state relative L2 across all prompts and variants, "
            "rounded up to the next power of two (not applied: the envelope is empty)",
            deepest_where,
        )
    else:
        exponent, bound = next_power_of_two(deepest)
        state_entry = {
            "measured_envelope": deepest,
            "exponent": exponent,
            "candidate_bound": bound,
            "notation": notation(exponent, bound),
            "measured_at": deepest_where,
            "rule": "deepest per-layer state relative L2 across all prompts and variants, "
                    "rounded up to the next power of two",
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
            "one minus the minimum per-layer expert-set Jaccard, rounded up to the "
            "next power of two (not applied: no layer ever disagreed in this sample)",
            worst_where,
        )
    else:
        exponent, bound = next_power_of_two(divergence)
        routing_entry = {
            "measured_envelope": divergence,
            "worst_layer_jaccard": worst_jaccard,
            "measured_at": worst_where,
            "exponent": exponent,
            "candidate_bound": bound,
            "notation": notation(exponent, bound),
            "rule": "one minus the minimum per-layer expert-set Jaccard, rounded up to the "
                    "next power of two",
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
            "rounding": "measured envelope rounded up to the next power of two",
            "escalation_threshold": 1.0,
            "source_variants": report.get("variants", []),
            "prompt_count": len(report.get("prompts", [])),
            "prompt_digests": [
                {"prompt": prompt.get("prompt"), "sha256": prompt.get("prompt_sha256")}
                for prompt in report.get("prompts", [])
            ],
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
    bounds["proposed_bounds"] = candidates
    bounds["escalations"] = escalations

    print(f"G5 candidate bounds from {args.report} (report sha256 {digest[:16]}):")
    for metric, entry in sorted(candidates.items()):
        print(
            f"  {metric:32s} measured={entry['measured_envelope']:.6g} "
            f"-> candidate {entry['notation']} ({entry['candidate_bound']:.6g})"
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
            print(f"{args.out}: no bounds file to check", file=__import__("sys").stderr)
            return 2
        existing = json.loads(args.out.read_text())
        if existing.get("source_report", {}).get("sha256") != digest:
            print(
                f"{args.out}: bound to report sha256 "
                f"{existing.get('source_report', {}).get('sha256')}, not {digest}",
                file=__import__("sys").stderr,
            )
            return 3
        if existing.get("proposed_bounds") != candidates:
            print(
                f"{args.out}: proposed bounds differ from this derivation; the report "
                "or the tool changed since the file was written",
                file=__import__("sys").stderr,
            )
            return 4
        print(f"check ok: {args.out} matches this report")
        if escalations:
            # A file that only escalates is not a derivation the pipeline may rest
            # on: report it as non-final even when it matches the report.
            print(
                f"{args.out}: {len(escalations)} metric(s) escalated, no bound to consume",
                file=__import__("sys").stderr,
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
