#!/usr/bin/env python3
"""Issue #57: tabulate the pinned first-divergence evidence (no model, JSON only).

Two questions the Tech-Lead review asked, answered from the recorded fixtures:

1. *How much does the reference move by itself?* The stage fixture
   (`gen_issue57_stage_reference.py`) contains a second causal replay with a
   different intra-op thread count. Diffing it against the main replay measures
   the reduction-order noise floor of the pinned upstream implementation on the
   real weights — the floor below which no independent reimplementation can be
   held, and the quantity that turns "the drift is accumulation order" from an
   assumption into a measurement.

2. *How close to a tie is the routing decision?* For every recorded row the
   full 256 router logits are in the fixture, so the top-k boundary margin is
   exact: the gap between the k-th and (k+1)-th logit, expressed in BF16 units
   of last place of the k-th logit, plus the count of exact ties. A natural
   routing flip is expected wherever that margin is of the same order as the
   measured router-logit drift, and is not excusable anywhere else.

Usage:
    python3 tools/m11/analyze_issue57_first_divergence.py \
        --fixture docs/audits/fixtures/m114-issue57-first-divergence.json \
        --reference docs/audits/fixtures/m114-upstream-reference.json \
        --top-k 8
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def bf16_to_f32(bits: int) -> float:
    import struct

    return struct.unpack(">f", struct.pack(">I", int(bits) << 16))[0]


def ulp(value: float) -> float:
    """Spacing of the BF16 grid at |value| (unit in the last place)."""
    if value == 0.0:
        return 2.0 ** -133  # smallest BF16 subnormal step
    exponent = math.floor(math.log2(abs(value)))
    return max(2.0 ** (exponent - 7), 2.0 ** -133)


def ordering_key(bits: int) -> int:
    """Monotone integer key of a BF16 pattern (IEEE total order trick)."""
    value = int(bits) & 0xFFFF
    return (value ^ 0xFFFF) if value & 0x8000 else value | 0x8000


def bf16_distance(a_bits: int, b_bits: int) -> int:
    """BF16 steps between two bit patterns, on the monotone ordered axis."""
    return abs(ordering_key(a_bits) - ordering_key(b_bits))


def router_margins(row_bits: list[int], top_k: int) -> dict:
    ordered = sorted(row_bits, key=lambda bits: (-bf16_to_f32(bits), bits))
    values = [bf16_to_f32(bits) for bits in ordered]
    kth, next_kth = values[top_k - 1], values[top_k]
    gap = kth - next_kth
    ties = sum(1 for index in range(1, len(values)) if values[index] == values[index - 1])
    boundary_tie = 1 if next_kth == kth else 0
    return {
        "margin": gap,
        "margin_ulp": gap / ulp(kth) if kth != 0 else gap / ulp(next_kth),
        "margin_rel": abs(gap) / max(abs(kth), 1e-30),
        "boundary_tie": boundary_tie,
        "ties_in_row": ties,
    }


def compare_sample(reference: dict, actual: dict) -> dict:
    """Max absolute/relative difference of two recorded strided samples."""
    worst_abs = 0.0
    worst_rel = 0.0
    differ = 0
    scale = max(reference["absmax"], actual["absmax"], 1e-30)
    for left, right in zip(reference["sample_values"], actual["sample_values"]):
        delta = abs(left - right)
        if delta != 0.0:
            differ += 1
        worst_abs = max(worst_abs, delta)
        worst_rel = max(worst_rel, delta / max(abs(left), scale * 1e-6))
    return {
        "differing": differ,
        "max_abs": worst_abs,
        "max_rel": worst_rel / scale if scale else 0.0,
    }


def compare_rows(reference: dict, actual: dict) -> dict:
    differ = 0
    worst_rel = 0.0
    rows_ref = reference["rows"]
    rows_act = actual["rows"]
    if len(rows_ref) != len(rows_act):
        return {"differing": -1, "max_rel": float("nan")}
    scale = max(
        max(abs(value) for row in rows_ref for value in row),
        max(abs(value) for row in rows_act for value in row),
        1e-30,
    )
    for row_ref, row_act in zip(rows_ref, rows_act):
        for left, right in zip(row_ref, row_act):
            if left != right:
                differ += 1
                worst_rel = max(worst_rel, abs(left - right) / scale)
    return {"differing": differ, "max_rel": worst_rel}


def compare_bits(reference_rows: list[int], actual_rows: list[int], stride: int) -> dict:
    differ = 0
    worst_ulp = 0
    total = 0
    for reference, actual in zip(reference_rows, actual_rows):
        sampled = actual[::stride]
        for left, right in zip(reference, sampled):
            total += 1
            if left != right:
                differ += 1
                worst_ulp = max(worst_ulp, bf16_distance(left, right))
    return {"differing": differ, "total": total, "max_ulp": worst_ulp}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fixture", required=True, type=Path)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--top-k", type=int, default=8)
    args = parser.parse_args()

    fixture = json.loads(args.fixture.read_text())
    reference = json.loads(args.reference.read_text())
    router_stride = reference["strides"]["router"]

    print("== noise floor: same upstream build, main vs alternate intra-op threading ==")
    print(f"main_threads={fixture['main_threads']} noise_threads={fixture['noise_threads']}")
    noise = {entry["layer"]: entry for entry in fixture["noise_floor"]}
    for entry in fixture["prefill"][: fixture["noise_threads"] and len(noise)]:
        layer = entry["layer"]
        counterpart = noise.get(layer)
        if counterpart is None:
            continue
        row = [
            str(layer),
            entry["layer_type"][:6],
        ]
        for stage in ("router_logits", "attention_output", "moe_output", "layer_output"):
            if stage in entry and stage in counterpart:
                if stage == "router_logits":
                    delta = compare_bits(
                        [row_bits[::router_stride] for row_bits in entry[stage]["rows"]],
                        [row_bits[::router_stride] for row_bits in counterpart[stage]["rows"]],
                        1,
                    )
                    row.append(f"{stage}: {delta['differing']}/{delta['total']} bits, "
                               f"max {delta['max_ulp']} ulp")
                else:
                    delta = compare_rows(entry[stage], counterpart[stage])
                    row.append(f"{stage}: {delta['differing']} elems, rel {delta['max_rel']:.2e}")
        print("  " + " | ".join(row))
        for stage_key, stage in (("per_token_stages", "recurrent"),):
            if stage_key in entry and stage_key in counterpart:
                for token, (a, b) in enumerate(
                    zip(entry[stage_key], counterpart[stage_key])
                ):
                    deltas = {
                        key: compare_sample(a[key], b[key])
                        for key in ("remembered", "y", "state_after")
                        if key in a and key in b
                    }
                    summary = ", ".join(
                        f"{name}: {value['differing']} diffs rel {value['max_rel']:.1e}"
                        for name, value in deltas.items()
                    )
                    print(f"      token {token} {stage}: {summary}")

    print()
    print(f"== top-{args.top_k} boundary margins of the pinned router logits (BF16 ulp) ==")
    for pass_name in ("preview", "prefill", "continuation"):
        rows_summary = []
        for entry in fixture[pass_name]:
            layer = entry["layer"]
            stage = entry.get("router_logits")
            if stage is None:
                continue
            margins = [router_margins(row_bits, args.top_k) for row_bits in stage["rows"]]
            tightest = min(margins, key=lambda margin: margin["margin_ulp"])
            exact_ties = sum(margin["boundary_tie"] for margin in margins)
            rows_summary.append((layer, tightest, exact_ties))
        worst_layer = min(rows_summary, key=lambda item: item[1]["margin_ulp"])
        print(f"{pass_name}: tightest boundary over all layers "
              f"L{worst_layer[0]:02d} = {worst_layer[1]['margin_ulp']:.2f} ulp "
              f"(rel {worst_layer[1]['margin_rel']:.2e}, boundary ties {worst_layer[2]})")
        for layer, margin, ties in rows_summary[:12]:
            print(
                f"  L{layer:02d} margin {margin['margin_ulp']:6.2f} ulp "
                f"rel {margin['margin_rel']:.2e} ties_in_row {ties}"
            )

    print()
    print("== pinned routing decisions recorded with the logits (sanity) ==")
    for pass_name in ("preview", "prefill", "continuation"):
        reference_layers = reference[pass_name]["layers"]
        layers_with_ids = sum(
            1 for layer in reference_layers if layer["routing"]["expert_ids"]
        )
        print(f"{pass_name}: {layers_with_ids} layers carry pinned expert ids")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
