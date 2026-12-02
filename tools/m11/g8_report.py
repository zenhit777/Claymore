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


# Pre-registered protocol and base revisions. These mirror the Rust harness
# (issue_57_g8_forced_layer.rs) and are deliberately hardcoded: the report must
# refuse journals produced against any other revision. Not configurable.
EXPECTED_PROTOCOL_SHA = "53e7c53aacebd7c9d8dbff6a9a0bfceb5e793c09"
EXPECTED_BASE_SHA = "d134681e37ab7246c051196580d87bd3e52fedfa"
JOURNAL_REFERENCES = (
    ("protocol_sha", EXPECTED_PROTOCOL_SHA),
    ("base_sha", EXPECTED_BASE_SHA),
)


def as_float(value):
    if isinstance(value, str):  # journals serialize "inf" as a string
        return float(value)
    return float(value)


def expected_gated(matrix: dict) -> set:
    """Validate the immutable G8.4 matrix before deriving expected pairs."""
    required = ("subpasses", "gdn_layers", "attention_layers", "all_layers",
                "kv_preview_excluded")
    if not isinstance(matrix, dict) or not all(key in matrix for key in required):
        raise ValueError("journal must carry a complete g8_4_matrix metadata block")
    canonical = ["preview", "prefill", "continuation", "g3_p8", "g3_p16", "g3_p31"]
    if matrix["subpasses"] != canonical:
        raise ValueError("G8.4 matrix must contain the canonical six sub-passes")
    if matrix["all_layers"] != list(range(40)):
        raise ValueError("G8.4 matrix must cover exactly 40 layers (L00-L39)")
    gdn, attention = matrix["gdn_layers"], matrix["attention_layers"]
    if (len(gdn) != 30 or len(set(gdn)) != 30 or len(attention) != 10
            or len(set(attention)) != 10 or set(gdn) & set(attention)
            or set(gdn) | set(attention) != set(range(40))):
        raise ValueError("G8.4 matrix must partition 40 layers into 30 GDN and 10 attention layers")
    if matrix["kv_preview_excluded"] != ["preview"]:
        raise ValueError("G8.4 KV exclusion must be exactly preview")
    expected = set()
    for subpass in canonical:
        for layer in range(40):
            expected.add((subpass, "layer_output", layer))
        for layer in gdn:
            expected.add((subpass, "gdn_conv_state", layer))
            expected.add((subpass, "gdn_ssm_state", layer))
        if subpass != "preview":
            for layer in attention:
                expected.add((subpass, "kv_key", layer))
                expected.add((subpass, "kv_value", layer))
    if len(expected) != 700:
        raise ValueError(f"internal G8.4 matrix error: expected 700 pairs, got {len(expected)}")
    return expected


def assemble(journals: list[dict]) -> tuple[list[dict], dict]:
    """Merge exactly two independent pass journals and validate their identity."""
    if len(journals) != 2:
        raise ValueError("exactly two independent pass journals are required")
    pass_ids = []
    for document in journals:
        ids = [str(value).strip() for value in document.get("pass_ids", [])]
        if len(ids) != 1 or not ids[0]:
            raise ValueError("each journal must identify exactly one pass")
        pass_ids.extend(ids)
    if len(set(pass_ids)) != 2:
        raise ValueError(f"pass IDs must be distinct across journals, got {pass_ids}")
    matrices = {json.dumps(document.get("g8_4_matrix"), sort_keys=True) for document in journals}
    if len(matrices) != 1:
        raise ValueError("journals disagree on the g8_4_matrix; passes are not comparable")
    matrix = journals[0].get("g8_4_matrix")
    expected_gated(matrix)
    rows = []
    for document, pass_id in zip(journals, pass_ids):
        document_rows = document.get("rows", [])
        if not document_rows or any(row.get("pass") != pass_id for row in document_rows):
            raise ValueError(f"journal pass identity mismatch for {pass_id}")
        rows.extend(document_rows)
    return rows, matrix


def verdict(rows: list[dict], matrix: dict) -> dict:
    expected_pairs = expected_gated(matrix)
    declared_gated = [record for record in rows if record.get("gating")]
    wrong_attention = [record for record in declared_gated
                       if record.get("attention") != "sdpa_bf16"]
    if wrong_attention:
        sample = wrong_attention[0]
        raise IncompleteGateError(
            "a gated row uses non-SdpaBf16 attention: "
            f"{sample.get('pass')}/{sample.get('subpass')}/"
            f"{sample.get('layer')}/{sample.get('metric')}"
        )
    gated = declared_gated
    if not gated:
        raise ValueError("the gated G8.4 set is empty; a run without gated pairs is not evidence")
    seen = set()
    for record in gated:
        key = (record["pass"], record["subpass"], record["metric"], record["layer"])
        if key in seen:
            raise IncompleteGateError(f"duplicate gated pair: {key}")
        seen.add(key)
        if as_float(record["bound"]) != 2 ** -7:
            raise IncompleteGateError(f"gated row uses an unregistered bound: {key}")
    passes = sorted({key[0] for key in seen})
    if len(passes) != 2:
        raise ValueError(f"G8.4 requires exactly two independent passes, got {passes}")
    expected = {(pass_id, subpass, metric, layer)
                for pass_id in passes
                for (subpass, metric, layer) in expected_pairs}
    missing = expected - seen
    unexpected = seen - expected
    if missing:
        raise IncompleteGateError(f"missing {len(missing)} gated pair(s), e.g. {sorted(missing)[:5]}")
    if unexpected:
        raise IncompleteGateError(f"unexpected gated pair(s), e.g. {sorted(unexpected)[:5]}")
    outside = 0
    worst = 0.0
    for record in gated:
        rel = as_float(record["rel_l2"])
        worst = max(worst, rel)
        if not (rel <= 2 ** -7) or int(record.get("non_finite", 0)) != 0:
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
    # Compare complete per-file records, not only payload digests: dtype,
    # shape and byte-count metadata are part of the dump's interpretation.
    left = {entry["file"]: entry for entry in first["files"]}
    right = {entry["file"]: entry for entry in second["files"]}
    drift = sorted(name for name in left if left[name] != right.get(name))
    drift += sorted(name for name in right if name not in left)
    return {"status": "identical" if not drift else "drift",
            "files": len(left),
            "drift": drift[:20]}


def require_identical_manifests(first: dict, second: dict) -> dict:
    """Fail closed if either manifest is malformed, duplicated, or differs."""
    for label, manifest in (("first", first), ("second", second)):
        files = manifest.get("files")
        if not isinstance(files, list):
            raise ValueError(f"{label} manifest has no files list")
        names = []
        for entry in files:
            if not isinstance(entry, dict):
                raise ValueError(f"{label} manifest contains a malformed file entry")
            name = entry.get("file")
            if not isinstance(name, str) or not name:
                raise ValueError(f"{label} manifest contains an invalid file name")
            digest = entry.get("sha256")
            if (not isinstance(digest, str) or len(digest) != 64
                    or any(char not in "0123456789abcdefABCDEF" for char in digest)):
                raise ValueError(f"{label} manifest contains an invalid SHA-256 for {name}")
            names.append(name)
        if len(names) != len(set(names)):
            raise ValueError(f"{label} manifest contains duplicate file entries")
    result = manifest_diff(first, second)
    if result["status"] != "identical":
        raise ValueError(f"manifest drift: {result['drift']}")
    drift = provenance_drift(first, second)
    if drift:
        raise ValueError(f"provenance drift between passes: {drift}")
    return result


# Every provenance field that defines the experiment must be identical
# across the two independent passes. Only pass_id is intentionally excluded.
# Keeping prompt/tokenizer and execution-environment identity here prevents a
# metadata-only drift from passing merely because the raw tensor files match.
PROVENANCE_INVARIANTS = (
    "prompt_token_ids",
    "continuation_token_id",
    "g3_prompts",
    "tiny_smoke",
    "cuda_used",
    "attention_backend",
    "source_revision",
    "source_sha256",
    "sampling_source_sha256",
    "index_sha256",
    "config_sha256",
    "torch_version",
    "python_version",
    "platform",
    "torch_num_threads",
)


def manifest_pass_id(manifest: dict) -> str:
    """Return the manifest's provenance pass_id, refusing to default it."""
    provenance = manifest.get("provenance")
    if not isinstance(provenance, dict):
        raise ValueError("manifest has no provenance block")
    pass_id = provenance.get("pass_id")
    if not isinstance(pass_id, str) or not pass_id.strip():
        raise ValueError("manifest provenance has no pass_id")
    return pass_id.strip()


def provenance_drift(first: dict, second: dict) -> list:
    """Report provenance fields that must be identical for two manifests to be
    the same experiment. pass_id is excluded: it legitimately differs per pass."""
    p1 = first.get("provenance")
    p2 = second.get("provenance")
    for label, provenance in (("first", p1), ("second", p2)):
        if not isinstance(provenance, dict):
            raise ValueError(f"{label} manifest has no provenance block")
        missing = [key for key in PROVENANCE_INVARIANTS if key not in provenance]
        if missing:
            raise ValueError(
                f"{label} manifest provenance missing required provenance field(s): {missing}"
            )
    return [key for key in PROVENANCE_INVARIANTS if p1[key] != p2[key]]


def _journal_pass_ids(journals: list[dict]) -> list[str]:
    """Extract the single pass_id each journal identifies, refusing ambiguity."""
    pass_ids = []
    for document in journals:
        ids = [str(value).strip() for value in document.get("pass_ids", [])]
        if len(ids) != 1 or not ids[0]:
            raise ValueError("each journal must identify exactly one pass")
        pass_ids.extend(ids)
    if len(set(pass_ids)) != len(pass_ids):
        raise ValueError(f"pass IDs must be distinct across journals, got {pass_ids}")
    return pass_ids


def require_manifest_journal_binding(manifests: list[dict], journals: list[dict]) -> dict:
    """Fail closed unless every manifest binds bijectively to the journal of the
    same pass; a manifest from one pass must never report a journal from another."""
    manifest_ids = sorted(manifest_pass_id(manifest) for manifest in manifests)
    journal_ids = sorted(_journal_pass_ids(journals))
    if len(manifest_ids) != len(set(manifest_ids)):
        raise ValueError(f"manifest pass IDs must be distinct, got {manifest_ids}")
    if manifest_ids != journal_ids:
        raise ValueError(
            f"manifest passes {manifest_ids} do not match journal passes {journal_ids}"
        )
    return {"passes": manifest_ids}


def _present_reference(field: str, value):
    """Refuse an absent, blank or 'unknown' reference value."""
    if value is None:
        raise ValueError(f"{field} is missing")
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} is empty")
    value = value.strip()
    if value == "unknown":
        raise ValueError(f"{field} is 'unknown'")
    return value


def require_journal_references(journals: list[dict]) -> dict:
    """Refuse journals whose pre-registered protocol/base references are absent,
    blank, 'unknown', differ between the two passes, or disagree with the pin."""
    references = {}
    for field, _expected in JOURNAL_REFERENCES:
        references[field] = {_present_reference(field, document.get(field))
                             for document in journals}
    for field, values in references.items():
        if len(values) != 1:
            raise ValueError(f"journals disagree on {field}: {sorted(values)}")
    for field, expected in JOURNAL_REFERENCES:
        value = next(iter(references[field]))
        if value != expected:
            raise ValueError(f"{field} mismatch: got {value}, expected {expected}")
    return {field: next(iter(values)) for field, values in references.items()}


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
    try:
        for journal in args.journal:
            document = json.loads(journal.read_text(encoding="utf-8"))
            journals.append(document)
    except (OSError, ValueError, TypeError) as error:
        print(f"G8.4 journal check refused: {error}", file=sys.stderr)
        return 2
    try:
        require_journal_references(journals)
    except (ValueError, TypeError) as error:
        print(f"G8.4 journal reference check refused: {error}", file=sys.stderr)
        return 2
    if len(args.manifest) != 2:
        print("exactly two pass manifests are required", file=sys.stderr)
        return 2
    try:
        manifest_docs = [json.loads(p.read_text(encoding="utf-8")) for p in args.manifest]
    except (OSError, ValueError) as error:
        print(f"G8.4 manifest check refused: {error}", file=sys.stderr)
        return 2
    try:
        summaries = require_identical_manifests(*manifest_docs)
        require_manifest_journal_binding(manifest_docs, journals)
    except (ValueError, KeyError, TypeError, AttributeError) as error:
        print(f"G8.4 manifest check refused: {error}", file=sys.stderr)
        return 2

    try:
        rows, matrix = assemble(journals)
        table = per_layer_table(rows)
        summary = verdict(rows, matrix)
    except (IncompleteGateError, ValueError, KeyError, TypeError, IndexError, AttributeError, OverflowError) as error:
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
