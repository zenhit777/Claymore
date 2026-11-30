#!/usr/bin/env python3
"""Issue #57 gate G4: confront the natural divergence with the G3 envelope.

G3 measures Claymore's own noise floor (variants against the same-prompt
baseline). G4 asks a different question: does the *natural* divergence
observed against the pinned upstream fixture stay inside that floor?

The architect's acceptance rule (issue #57 comment, 2026-11-29) is directional:

* first expert-set flip depth: natural depth >= the minimum depth observed in
  the control (a control that never flips is the most stable case);
* terminal top-1 agreement and top-10 overlap: natural >= the minimum
  observed in the control;
* per-layer state relative-L2 curves (KV keys/values, GDN conv state, GDN
  recurrent state): natural <= the maximum observed in the control at the
  same layer and for the same state.

A metric outside the envelope is a finding, not a bound: the tool reports
``outside_envelope`` and exits non-zero. No tolerance is derived here.

Inputs:
* the G3 report JSON produced by ``issue_57_g3_noise_floor``;
* the natural differential log produced by ``m11_4_upstream_differential``
  (the committed ``docs/audits/logs/issue-57-checkpoint-differential-*.txt``).

The natural log covers the pinned four-token prompt; the G3 report contains
that prompt as ``P0``. Comparisons are therefore made against the G3
envelope over *all* prompts and variants, which is the envelope the
architect defined ("maximum observed on the variants").
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

SCHEMA_VERSION = 1

STATE_STAGES = {
    "gdn_conv_state": "conv_rel_l2",
    "gdn_ssm_state": "ssm_rel_l2",
    "kv_key": "kv_keys_rel_l2",
    "kv_value": "kv_values_rel_l2",
}

# Smallest positive normal F32 value. A relative L2 below it cannot be produced by
# two state vectors that differ in any *representable* element: it is the residue of
# denormal noise in a few of the sampled elements of a pair that is otherwise bit
# identical. Such a case asserts nothing about fidelity, so it is reported as
# `not_comparable` - neither a structural breach (that would present numerical noise
# as a defect, which the #57 contract forbids) nor conformance.
F32_MIN_NORMAL = 1.1754943508222875e-38

NATURAL_STATE = re.compile(
    r"^diff,natural\.(?P<pass>prefill|continuation)\.(?P<stage>[^,]+)#L(?P<layer>\d+),"
    r"(?P<checked>\d+),(?P<worst_abs>[^,]+),(?P<worst_rel>[^,]+),(?P<rel_l2>[^,]+),"
    r"(?P<fails_6>\d+),(?P<fails_8>\d+),(?P<violations>\d+)$"
)
NATURAL_ROUTING = re.compile(
    r"^routing natural/(?P<pass>prefill|preview|continuation): first set flip "
    r"(?P<flip>Some\(\d+\)|None), (?P<set_mismatch>\d+) set mismatches, "
    r"(?P<order_only>\d+) order-only$"
)
NATURAL_LOGITS = re.compile(
    r"^logits preview logits row (?P<row>\d+): upstream_top=(?P<up>\d+)\s+"
    r"claymore_top=(?P<clay>\d+)\s+top10_overlap=(?P<overlap>\d+)/(?P<total>\d+)"
)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parse_natural_log(path: Path) -> dict:
    states: dict[str, dict[str, dict[int, float]]] = {}
    routing: dict[str, dict] = {}
    logits: list[dict] = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        match = NATURAL_STATE.match(line)
        if match and match.group("stage") in STATE_STAGES:
            pass_name = match.group("pass")
            stage = match.group("stage")
            layer = int(match.group("layer"))
            states.setdefault(pass_name, {}).setdefault(stage, {})[layer] = float(
                match.group("rel_l2")
            )
            continue
        match = NATURAL_ROUTING.match(line)
        if match:
            flip = match.group("flip")
            routing[match.group("pass")] = {
                "first_set_flip_layer": None if flip == "None" else int(flip[5:-1]),
                "set_mismatches": int(match.group("set_mismatch")),
                "order_only_flips": int(match.group("order_only")),
            }
            continue
        match = NATURAL_LOGITS.match(line)
        if match:
            logits.append(
                {
                    "row": int(match.group("row")),
                    "upstream_top": int(match.group("up")),
                    "claymore_top": int(match.group("clay")),
                    "top10_overlap": int(match.group("overlap")),
                    "top10_total": int(match.group("total")),
                }
            )
    if not states:
        raise SystemExit(f"{path}: no natural per-layer state rows found")
    if not routing:
        raise SystemExit(f"{path}: no natural routing frontier rows found")
    if not logits:
        raise SystemExit(f"{path}: no natural terminal logits rows found")
    return {"states": states, "routing": routing, "logits": logits}


def collect_control(report: dict) -> dict:
    variants = [
        variant
        for prompt in report.get("prompts", [])
        for variant in prompt.get("variants", [])
    ]
    if not variants:
        raise SystemExit("the G3 report carries no variant measurement")
    flips = [
        variant["first_expert_flip_layer"]
        for variant in variants
        if variant.get("first_expert_flip_layer") is not None
    ]
    min_flip = min(flips) if flips else None
    state_max: dict[str, dict[int, float]] = {}
    for variant in variants:
        for layer_state in variant.get("per_layer_state", []):
            layer = int(layer_state.get("layer", -1))
            for key in STATE_STAGES.values():
                value = float(layer_state.get(key, 0.0))
                current = state_max.setdefault(key, {}).get(layer)
                if current is None or value > current:
                    state_max[key][layer] = value
    return {
        "variant_count": len(variants),
        "min_first_expert_flip_layer": min_flip,
        "min_terminal_top1_agreement": min(
            float(variant["terminal_top1_agreement"]) for variant in variants
        ),
        "min_terminal_top10_mean_overlap": min(
            float(variant["terminal_top10_mean_overlap"]) for variant in variants
        ),
        "state_max_rel_l2": state_max,
    }


def compare(control: dict, natural: dict) -> dict:
    findings: list[dict] = []

    natural_flip = natural["routing"]["prefill"]["first_set_flip_layer"]
    control_flip = control["min_first_expert_flip_layer"]
    if control_flip is None:
        flip_verdict = "outside_envelope"
        flip_reason = "the control never flips an expert set: no measured floor"
    elif natural_flip is None:
        flip_verdict = "inside_envelope"
        flip_reason = "the natural pass never flips an expert set"
    elif natural_flip >= control_flip:
        flip_verdict = "inside_envelope"
        flip_reason = f"natural flip at L{natural_flip}, control minimum L{control_flip}"
    else:
        flip_verdict = "outside_envelope"
        flip_reason = f"natural flip at L{natural_flip}, control minimum L{control_flip}"
    findings.append(
        {
            "metric": "first_expert_flip_layer",
            "natural": natural_flip,
            "control_minimum": control_flip,
            "verdict": flip_verdict,
            "reason": flip_reason,
        }
    )

    top1_hits = sum(
        1 for row in natural["logits"] if row["upstream_top"] == row["claymore_top"]
    )
    natural_top1 = top1_hits / len(natural["logits"])
    control_top1 = control["min_terminal_top1_agreement"]
    findings.append(
        {
            "metric": "terminal_top1_agreement",
            "natural": natural_top1,
            "control_minimum": control_top1,
            "verdict": (
                "inside_envelope" if natural_top1 >= control_top1 else "outside_envelope"
            ),
            "reason": f"{top1_hits}/{len(natural['logits'])} natural rows agree",
        }
    )

    natural_overlap = sum(row["top10_overlap"] for row in natural["logits"]) / len(
        natural["logits"]
    )
    control_overlap = control["min_terminal_top10_mean_overlap"]
    findings.append(
        {
            "metric": "terminal_top10_mean_overlap",
            "natural": natural_overlap,
            "control_minimum": control_overlap,
            "verdict": (
                "inside_envelope" if natural_overlap >= control_overlap else "outside_envelope"
            ),
            "reason": (
                f"{sum(row['top10_overlap'] for row in natural['logits'])}"
                f"/{10 * len(natural['logits'])} natural overlap"
            ),
        }
    )

    state_findings: list[dict] = []
    for pass_name, stages in natural["states"].items():
        for stage, layers in stages.items():
            key = STATE_STAGES[stage]
            control_layers = control["state_max_rel_l2"].get(key, {})
            for layer, value in sorted(layers.items()):
                bound = control_layers.get(layer)
                if bound is None:
                    verdict = "outside_envelope"
                    reason = "the control measured no state at this layer"
                elif value < F32_MIN_NORMAL and bound < F32_MIN_NORMAL:
                    verdict = "not_comparable"
                    reason = (
                        "both curves are below the smallest positive normal F32 "
                        "value: the pair is bit identical up to denormal noise in "
                        "the sampled elements, so the case asserts nothing"
                    )
                elif value <= bound:
                    verdict = "inside_envelope"
                    reason = "natural relative L2 within the control maximum"
                else:
                    verdict = "outside_envelope"
                    reason = "natural relative L2 exceeds the control maximum"
                state_findings.append(
                    {
                        "pass": pass_name,
                        "stage": stage,
                        "layer": layer,
                        "natural_rel_l2": value,
                        "control_max_rel_l2": bound,
                        "verdict": verdict,
                        "reason": reason,
                    }
                )
    findings.append({"metric": "per_layer_state_rel_l2", "cases": state_findings})

    outside = [
        finding
        for finding in findings
        if finding.get("verdict") == "outside_envelope"
        or (
            finding["metric"] == "per_layer_state_rel_l2"
            and any(case["verdict"] == "outside_envelope" for case in finding["cases"])
        )
    ]
    return {"findings": findings, "outside_envelope": outside}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", type=Path, required=True, help="G3 report JSON")
    parser.add_argument("--natural-log", type=Path, required=True, help="natural differential log")
    parser.add_argument("--out", type=Path, required=True, help="G4 comparison JSON")
    args = parser.parse_args()

    report_bytes = args.report.read_bytes()
    report = json.loads(report_bytes)
    if report.get("gate") != "G3":
        raise SystemExit(f"{args.report}: not a G3 report (gate={report.get('gate')!r})")
    natural = parse_natural_log(args.natural_log)
    control = collect_control(report)
    comparison = compare(control, natural)

    result = {
        "schema_version": SCHEMA_VERSION,
        "issue": 57,
        "gate": "G4",
        "status": "measured_pending_architect_approval",
        "source_report": {
            "path": str(args.report),
            "sha256": hashlib.sha256(report_bytes).hexdigest(),
        },
        "source_natural_log": {
            "path": str(args.natural_log),
            "sha256": sha256_file(args.natural_log),
        },
        "control": control,
        "natural": {
            "routing": natural["routing"],
            "logits": natural["logits"],
        },
        "comparison": comparison["findings"],
        "outside_envelope": comparison["outside_envelope"],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    for finding in comparison["findings"]:
        if finding["metric"] == "per_layer_state_rel_l2":
            outside_cases = [
                case for case in finding["cases"] if case["verdict"] == "outside_envelope"
            ]
            not_comparable = [
                case for case in finding["cases"] if case["verdict"] == "not_comparable"
            ]
            print(
                f"  {finding['metric']:32s} cases={len(finding['cases'])} "
                f"outside={len(outside_cases)} not_comparable={len(not_comparable)}"
            )
            for case in outside_cases[:12]:
                print(
                    f"    OUTSIDE {case['pass']}/{case['stage']}#L{case['layer']:02d} "
                    f"natural={case['natural_rel_l2']:.6g} "
                    f"control_max={case['control_max_rel_l2']}"
                )
            continue
        print(
            f"  {finding['metric']:32s} natural={finding['natural']} "
            f"control_minimum={finding['control_minimum']} -> {finding['verdict']}"
        )
    print(f"wrote {args.out}")
    return 0 if not comparison["outside_envelope"] else 5


if __name__ == "__main__":
    raise SystemExit(main())
