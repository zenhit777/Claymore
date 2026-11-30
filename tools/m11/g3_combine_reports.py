#!/usr/bin/env python3
"""Merge admissible G3 control families into one envelope.

The architect's G3 ruling admits several families of admissible variants of the
same computation - alternative reduction orders, and a deterministic +/-1 ULP BF16
injection either on the layer-0 router logits or on the layer-0 block input. Each
family is expensive to run, so the campaign is executed as separate reports; G5,
which derives bounds, consumes exactly one report. This tool produces that single
report from the family reports, so the envelope G5 sees is the union of every
family that was actually measured.

The envelope is not read from the inputs and never averaged: it is recomputed from
the merged variant observations with the same rule the harness uses,

    worst_deviation[key] = max over every merged variant of
        expert_set_divergence      = 1 - mean_expert_jaccard
        terminal_top1_disagreement = 1 - terminal_top1_agreement
        terminal_top10_disagreement= 1 - terminal_top10_mean_overlap / 10
        max_state_rel_l2           = max_state_rel_l2

so a merged envelope can only be as wide as a measurement that was really taken,
never wider.

Merging is refused, rather than guessed, when two reports cannot describe the same
campaign:

* different pinned checkpoint (`config_sha256` / `index_sha256`) or different prompt
  fixture (`prompt_fixture_sha256`), or different model geometry - the runs would not
  be comparable;
* different prompt id sets - one family would silently measure prompts the other
  never saw;
* the same variant label in two reports - the envelope would double-count, or worse,
  hide which run produced a value.

Usage:
    python3 tools/m11/g3_combine_reports.py \
        --report docs/audits/fixtures/issue57-g3-noise-floor-2026-11-30.json \
        --report /tmp/g3-layer0-input.json \
        --out docs/audits/fixtures/issue57-g3-noise-floor-combined-2026-11-30.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

ENVELOPE_STATUS = "proposed_unapproved"
ENVELOPE_NOTE = (
    "G3 measured envelope, union of the merged admissible variant families: G5 turns "
    "these worst-case deviations into candidate bounds and the architect approves or "
    "rejects them. Nothing here relaxes an existing tolerance."
)

# Fields that must agree for two reports to describe the same campaign.
IDENTITY_FIELDS = (
    "issue",
    "gate",
    "reference_kind",
    "config_sha256",
    "index_sha256",
    "prompt_fixture_sha256",
    "block_size",
    "layers",
    "hidden_size",
    "num_experts",
)


def worst_deviation(variants: list[dict]) -> dict[str, float]:
    """The harness envelope rule, recomputed over the given variant records."""
    envelope: dict[str, float] = {}
    for variant in variants:
        values = {
            "expert_set_divergence": 1.0 - variant["mean_expert_jaccard"],
            "terminal_top1_disagreement": 1.0 - variant["terminal_top1_agreement"],
            "terminal_top10_disagreement": (
                1.0 - variant["terminal_top10_mean_overlap"] / 10.0
            ),
            "max_state_rel_l2": variant["max_state_rel_l2"],
        }
        for key, value in values.items():
            if value > envelope.get(key, 0.0):
                envelope[key] = value
    return envelope


def combine(reports: list[dict]) -> dict:
    """Merge same-campaign G3 reports into one report with a recomputed envelope."""
    if not reports:
        raise ValueError("no G3 report to combine")

    reference = reports[0]
    for other in reports[1:]:
        for field in IDENTITY_FIELDS:
            left = reference.get(field)
            right = other.get(field)
            if left != right:
                raise ValueError(
                    f"cannot merge reports from different campaigns: {field} is "
                    f"{left!r} in the first report and {right!r} in another"
                )
        if reference.get("gate") != "G3":
            raise ValueError(f"not a G3 report (gate={reference.get('gate')!r})")

    merged_prompts = []
    for index, prompt_reference in enumerate(
        sorted(reference["prompts"], key=lambda item: item["prompt"])
    ):
        prompt_id = prompt_reference["prompt"]
        variants = list(prompt_reference["variants"])
        for other in reports[1:]:
            peer = next(
                (
                    item
                    for item in sorted(other["prompts"], key=lambda x: x["prompt"])
                    if item["prompt"] == prompt_id
                ),
                None,
            )
            if peer is None:
                raise ValueError(
                    f"prompt {prompt_id!r} is missing from a merged report"
                )
            if peer.get("prompt_sha256") != prompt_reference.get("prompt_sha256"):
                raise ValueError(
                    f"prompt {prompt_id!r} has different digests across reports"
                )
            if peer.get("tokens") != prompt_reference.get("tokens"):
                raise ValueError(
                    f"prompt {prompt_id!r} has different token counts across reports"
                )
            variants.extend(peer["variants"])
        labels = [variant["variant"] for variant in variants]
        duplicates = sorted({label for label in labels if labels.count(label) > 1})
        if duplicates:
            raise ValueError(
                f"prompt {prompt_id!r} carries variant labels from more than one "
                f"report: {duplicates}"
            )
        merged_prompts.append(
            {
                "prompt": prompt_id,
                "tokens": prompt_reference["tokens"],
                "prompt_sha256": prompt_reference.get("prompt_sha256"),
                "variants": variants,
            }
        )
    del index

    all_variants = [
        variant for prompt in merged_prompts for variant in prompt["variants"]
    ]
    labels = sorted(
        {
            variant["variant"]
            for prompt in reports
            for entry in prompt["prompts"]
            for variant in entry["variants"]
        }
    )

    combined = dict(reference)
    combined["variants"] = labels
    combined["prompts"] = merged_prompts
    combined["envelope"] = {
        "status": ENVELOPE_STATUS,
        "note": ENVELOPE_NOTE,
        "worst_deviation": worst_deviation(all_variants),
    }
    return combined


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", action="append", type=Path, required=True,
                        help="a family report; repeat once per admissible family")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    reports = [json.loads(path.read_bytes()) for path in args.report]
    try:
        combined = combine(reports)
    except ValueError as error:
        print(str(error), file=__import__("sys").stderr)
        return 2

    variants = [
        variant for prompt in combined["prompts"] for variant in prompt["variants"]
    ]
    print(
        f"merged {len(args.report)} reports: {len(combined['prompts'])} prompts, "
        f"{len(variants)} variant observations, {len(combined['variants'])} labels"
    )
    for key, value in sorted(combined["envelope"]["worst_deviation"].items()):
        print(f"  envelope {key:28s} {value:.6f}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(combined, sort_keys=True, indent=2) + "\n", encoding="utf-8"
    )
    digest = hashlib.sha256(args.out.read_bytes()).hexdigest()
    print(f"wrote {args.out} sha256={digest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
