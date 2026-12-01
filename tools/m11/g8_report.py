#!/usr/bin/env python3
"""Issue #57 G8: assemble the per-layer report and the G8.4 verdict.

Reads the machine-readable journals written by
`crates/claymore-model-clover/tests/issue_57_g8_forced_layer.rs` plus the two
G8.1 pass manifests, and emits a compact Markdown report: the verdict, the
two-pass reproducibility comparison, and the worst per (sub-pass, metric,
layer) values across passes (worst wins — averaging across passes or layers is
expressly forbidden by the protocol).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


class IncompleteGateError(Exception):
    """The gated set does not match the pre-committed matrix exactly.

    G8.4 has no aggregate-only pass: a report must never conclude
    "satisfied" on a set that is missing pairs, repeats pairs, or omits a
    required sub-pass. This error makes that structural, not advisory.
    """


def as_float(value):
    if isinstance(value, str):  # journals serialize "inf" as a string
        return float(value)
    return float(value)


def expected_gated(matrix: dict) -> set:
    """The exact gated (sub-pass, metric, layer) set the harness promised."""
    if not isinstance(matrix, dict) or not all(
        key in matrix
        for key in ("subpasses", "gdn_layers", "attention_layers", "all_layers",
                    "kv_preview_excluded")
    ):
        raise ValueError("journal must carry a complete g8_4_matrix metadata block")
    expected = set()
    for subpass in matrix["subpasses"]:
        for layer in matrix["all_layers"]:
            expected.add((subpass, "layer_output", layer))
        for layer in matrix["gdn_layers"]:
            expected.add((subpass, "gdn_conv_state", layer))
            expected.add((subpass, "gdn_ssm_state", layer))
        if subpass not in matrix["kv_preview_excluded"]:
            for layer in matrix["attention_layers"]:
                expected.add((subpass, "kv_key", layer))
                expected.add((subpass, "kv_value", layer))
    return expected


def assemble(journals: list[dict]) -> tuple[list[dict], dict]:
    """Merge pass journals, enforcing distinct pass IDs and one shared matrix."""
    pass_ids = []
    for document in journals:
        pass_ids.extend(str(pass_id).strip() for pass_id in document.get("pass_ids", []))
    if len(pass_ids) != len(set(pass_ids)):
        raise ValueError(f"pass IDs must be distinct across journals, got {pass_ids}")
    matrices = {json.dumps(document.get("g8_4_matrix"), sort_keys=True)
                for document in journals}
    if len(matrices) != 1:
        raise ValueError("journals disagree on the g8_4_matrix; passes are not comparable")
    matrix = journals[0].get("g8_4_matrix")
    if matrix is None:
        raise ValueError("journal must carry a g8_4_matrix metadata block")
    rows = [row for document in journals for row in document.get("rows", [])]
    return rows, matrix


def verdict(rows: list[dict], matrix: dict) -> dict:
    if matrix is None:
        raise ValueError("journal must carry a g8_4_matrix metadata block")
    gated = [r for r in rows if r.get("gating") and r.get("attention") == "sdpa_bf16"]
    if not gated:
        raise ValueError("the gated G8.4 set is empty; a run without gated pairs is not evidence")
    seen: set = set()
    duplicates = []
    for record in gated:
        key = (record["pass"], record["subpass"], record["metric"], record["layer"])
        if key in seen:
            duplicates.append(key)
        seen.add(key)
    if duplicates:
        raise IncompleteGateError(
            f"duplicate gated pairs: {sorted(set(duplicates))[:5]}")
    passes = sorted({key[0] for key in seen})
    expected = {(pass_id, subpass, metric, layer)
                for pass_id in passes
                for (subpass, metric, layer) in expected_gated(matrix)}
    missing = expected - seen
    if missing:
        sample = sorted(missing)[:5]
        raise IncompleteGateError(
            f"missing {len(missing)} gated pair(s), e.g. {sample}")
    outside = 0
    worst = 0.0
    for record in gated:
        rel = as_float(record["rel_l2"])
        worst = max(worst, rel)
        if not (rel <= as_float(record["bound"])):
            outside += 1
    return {
        "gated_pairs": len(gated),
        "outside_bound": outside,
        "worst_rel_l2": worst,
        "missing_pairs": 0,
        "verdict": "G8.4 satisfied" if outside == 0 else "G8.4 NOT satisfied",
    }


def per_layer_table(rows: list[dict]) -> dict:
    """Merge passes/dtypes: for each (sub-pass, metric, layer) keep the worst row."""
    table: dict[str, dict[str, dict[int, dict]]] = {}
    for record in rows:
        if not record.get("gating"):
            continue
        rel = as_float(record["rel_l2"])
        sub = table.setdefault(record["subpass"], {}).setdefault(record["metric"], {})
        current = sub.get(record["layer"])
        if current is None or rel > current["rel_l2"]:
            sub[record["layer"]] = {
                "rel_l2": rel,
                "norm_ratio": record["norm_ratio"],
                "max_abs": record["max_abs"],
                "values": record["values"],
            }
    return table


def render_markdown(table: dict, summary: dict) -> str:
    lines = [
        f"**Verdict: {summary['verdict']}** — gated pairs {summary['gated_pairs']}, "
        f"outside 2^-7: {summary['outside_bound']}, worst relL2 {summary['worst_rel_l2']:.6g}",
        "",
        "Worst across the two independent passes (worst wins; no averaging).",
        "",
        "| sub-pass | metric | layer | values | relL2 | norm ratio | max abs |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for subpass in sorted(table):
        for metric in sorted(table[subpass]):
            for layer in sorted(table[subpass][metric]):
                entry = table[subpass][metric][layer]
                ratio = "null" if entry["norm_ratio"] is None else f"{entry['norm_ratio']:.6f}"
                lines.append(
                    f"| {subpass} | {metric} | {layer:02d} | {entry['values']} "
                    f"| {entry['rel_l2']:.6g} | {ratio} | {entry['max_abs']:.3e} |"
                )
    return "\n".join(lines) + "\n"


def manifest_diff(first: dict, second: dict) -> dict:
    left = {entry["file"]: entry["sha256"] for entry in first["files"]}
    right = {entry["file"]: entry["sha256"] for entry in second["files"]}
    drift = sorted(name for name in left if left[name] != right.get(name))
    drift += sorted(name for name in right if name not in left)
    return {"status": "identical" if not drift else "drift",
            "files": len(left),
            "drift": drift[:20]}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--journal", required=True, action="append", type=Path,
                        help="machine-readable journal from the G8 harness (repeatable)")
    parser.add_argument("--manifest", required=True, action="append", type=Path,
                        help="G8.1 pass manifest (repeat exactly twice for the two passes)")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    rows = []
    journals = []
    for journal in args.journal:
        document = json.loads(journal.read_text(encoding="utf-8"))
        journals.append(document)
    if len(args.manifest) != 2:
        print("exactly two pass manifests are required", file=sys.stderr)
        return 2
    summaries = manifest_diff(*(json.loads(p.read_text(encoding="utf-8")) for p in args.manifest[:2]))

    try:
        rows, matrix = assemble(journals)
        table = per_layer_table(rows)
        summary = verdict(rows, matrix)
    except (IncompleteGateError, ValueError) as error:
        print(f"G8.4 verdict refused: {error}", file=sys.stderr)
        return 2
    report = [
        render_markdown(table, summary),
        f"\nTwo-pass reproducibility: **{summaries['status']}** "
        f"({summaries['files']} files; drift entries: {summaries['drift'] or 'none'})",
    ]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(report) + "\n", encoding="utf-8")
    print(f"wrote {args.out}")
    return 0 if summary["verdict"] == "G8.4 satisfied" else 1


if __name__ == "__main__":
    raise SystemExit(main())
