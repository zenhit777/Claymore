#!/usr/bin/env python3
"""G7.2/G7.4 (issue #57): per-layer, per-metric state envelope as a **union**.

The architect's condition G7.2 requires the state envelope to be the union, per
layer and per metric, of two measurements:

  * the G3 noise-floor campaign (Claymore production path re-derived under ULP
    and reduction-order variants) — its `per_layer_state` records;
  * the pinned upstream release executed on its **FP32 attention branch** — whose
    per-layer deviations are carried by the G4 dtype attribution (`dtype_only`).

Condition G7.4 then derives the candidate state bounds from that union with the
rounding rule of §1, which `g5_bounds.relative_bound` owns. Both are committed
**before** any natural re-comparison, and both stay `proposed_unapproved`: only
the architect's written decision moves that (G7.5).

The raw upstream FP32 fixture is not committed; its digest, torch/CPU evidence
and backend pinning are taken from the committed G4 attribution record, so the
union can be re-derived and re-verified from committed artefacts alone.

Condition G7.5 (architect decision of 2026-12-01, option A) restricts the
contract to the **(metric, layer) pairs the layer type physically owns**:
`gdn_conv_state`/`gdn_ssm_state` on the `linear_attention` layers, `kv_key`/
`kv_value` on the `full_attention` layers, the sets taken from `clover-config.json`
(`layer_types`), never hard-coded. The 40x4 table's other pairs were `0.0`
records for state tensors that do not exist at those layers — phantom coverage
the G7.5 comparator had to refuse. The regenerated file records the superseded
union's SHA-256 as provenance; restriction never alters a retained pair.

Usage:
    python3 tools/m11/g7_union_envelope.py \
      --g3-report docs/audits/fixtures/issue57-g3-noise-floor-combined-2026-11-30.json \
      --g4-attribution docs/audits/fixtures/issue57-g4-dtype-attribution-2026-11-30.json \
      --config docs/audits/fixtures/clover-config.json \
      --out docs/audits/fixtures/issue57-g7-state-envelope-union-2026-11-30.json
    # re-verify without rewriting:
    ... --check
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

from g5_bounds import ROUNDING_RULE, relative_bound

GATE = "G7.2 / G7.4"
STATUS = "proposed_unapproved"
METRIC_ALIASES = {
    # canonical metric -> (G3 `per_layer_state` key, G4 attribution stage)
    "gdn_conv_state": ("conv_rel_l2", "gdn_conv_state"),
    "gdn_ssm_state": ("ssm_rel_l2", "gdn_ssm_state"),
    "kv_key": ("kv_keys_rel_l2", "kv_key"),
    "kv_value": ("kv_values_rel_l2", "kv_value"),
}
NOTE = (
    "Union, per layer and per metric, of the G3 measured envelope and of the pinned "
    "upstream release run on its FP32 attention branch (carried by the G4 dtype "
    "attribution). A layer/metric present in only one source keeps that source's "
    "value: the union never drops a measurement. No tolerance is proposed here; the "
    "bounds below are candidates derived by the §1 rule and stay unapproved until the "
    "architect decides in writing (G7.5)."
)
# The unrestricted (40x4) NOTE is untouched so the superseded union's payload keeps
# re-deriving byte-for-byte; the physical restriction states its own scope.
PHYSICAL_NOTE = NOTE + (
    " G7.5 (option A, 2026-12-01): coverage is restricted to the pairs the layer "
    "type physically owns — the state tensors a layer does not own cannot carry a "
    "contract pair, and the 0.0 records the G3 fixture keeps for them are absence "
    "of measurement, not measurement."
)
PHYSICAL_KIND_FOR_METRIC = {
    "gdn_conv_state": "linear_attention",
    "gdn_ssm_state": "linear_attention",
    "kv_key": "full_attention",
    "kv_value": "full_attention",
}
# The 40x4 union this file supersedes. It still re-derives byte-for-byte from the
# same committed inputs (`build`), which is what makes the fingerprint verifiable
# from the repository alone.
SUPERSEDED_UNION = {
    "path": "docs/audits/fixtures/issue57-g7-state-envelope-union-2026-11-30.json",
    "sha256": "95b507e7a705664362999c44b277b1de9bcb035af968118e31d9ef0ac8b90e98",
    "superseded_on": "2026-12-01",
    "decision_reference":
        "https://github.com/zenhit777/Claymore/issues/57#issuecomment-7297401994",
    "reason": (
        "The 40x4 table carried 0.0 records for state tensors the layer type does "
        "not own (KV at linear layers, conv/ssm at full layers). Architect decision "
        "G7.5 option A: the contract covers only physically existing pairs; the "
        "restriction removes those phantom pairs and alters no retained value."
    ),
}


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def g3_per_layer(report: dict) -> dict[tuple[int, str], float]:
    """Worst G3 deviation per (layer, metric), over every prompt and variant."""
    worst: dict[tuple[int, str], float] = {}
    for prompt in report["prompts"]:
        for variant in prompt["variants"]:
            for row in variant.get("per_layer_state", []):
                layer = row["layer"]
                for metric, (g3_key, _stage) in METRIC_ALIASES.items():
                    if g3_key not in row:
                        continue
                    key = (layer, metric)
                    worst[key] = max(worst.get(key, 0.0), float(row[g3_key]))
    return worst


def upstream_fp32_per_layer(attribution: dict) -> dict[tuple[int, str], float]:
    """Worst upstream-FP32-branch deviation per (layer, metric), over both passes."""
    worst: dict[tuple[int, str], float] = {}
    for entry in attribution["comparison"]:
        stage = entry["stage"]
        for metric, (_g3_key, g4_stage) in METRIC_ALIASES.items():
            if stage != g4_stage:
                continue
            for case in entry["cases"]:
                key = (case["layer"], metric)
                worst[key] = max(worst.get(key, 0.0), float(case["dtype_only_rel_l2"]))
    return worst


def union(g3: dict, upstream: dict) -> dict[str, dict]:
    """Per-layer, per-metric union envelope, keeping both sources traceable."""
    keys = set(g3) | set(upstream)
    rows: dict[str, dict] = {}
    for layer, metric in sorted(keys):
        g3_value = g3.get((layer, metric))
        upstream_value = upstream.get((layer, metric))
        candidates = [value for value in (g3_value, upstream_value) if value is not None]
        envelope = max(candidates)
        rows.setdefault(metric, {})[str(layer)] = {
            "g3": g3_value,
            "upstream_fp32": upstream_value,
            "envelope_union": envelope,
            "source": (
                "union"
                if g3_value is not None and upstream_value is not None
                else ("g3_only" if g3_value is not None else "upstream_fp32_only")
            ),
        }
    return rows


def derive_bounds(rows: dict[str, dict]) -> tuple[dict[str, dict], dict[str, dict]]:
    """Condition G7.4: candidate bound per metric from the union envelope (§1 rule).

    A metric whose union envelope reaches or exceeds 1.0 is **escalated**, not
    bounded — a bound there would mask a deviation as large as the reference norm.
    That is `g5_bounds.py`'s standing policy; the architect's §1 decision replaced
    only the rounding that produced vacuous 1.0 bounds, it did not authorise
    bounding past 1.0.
    """
    bounds: dict[str, dict] = {}
    escalations: dict[str, dict] = {}
    for metric, layers in rows.items():
        envelope = max(row["envelope_union"] for row in layers.values())
        worst_layer = max(
            int(layer) for layer, row in layers.items() if row["envelope_union"] == envelope
        )
        dominant = max(
            (
                (row["source"], layer)
                for layer, row in layers.items()
                if row["envelope_union"] == envelope
            ),
            key=lambda pair: pair[1],
        )[0]
        if envelope >= 1.0:
            escalations[metric] = {
                "envelope_union": envelope,
                "worst_layer": worst_layer,
                "dominant_source": dominant,
                "status": "escalated_no_bound",
                "reason": (
                    "union envelope reaches or exceeds 1.0: the deviation is as large as "
                    "the reference norm, so no tolerance can be derived from it. Escalated "
                    "to the architect (G7.5) instead of bounded, as `g5_bounds.py` does."
                ),
            }
            continue
        exponent, bound, notation = relative_bound(envelope)
        bounds[metric] = {
            "envelope_union": envelope,
            "worst_layer": worst_layer,
            "dominant_source": dominant,
            "candidate_bound": bound,
            "exponent": exponent,
            "notation": notation,
            "status": STATUS,
            "reason": (
                "derived from the G3 ∥ upstream-FP32 union by the §1 rounding rule; "
                "the architect has not approved any state bound"
            ),
        }
    return bounds, escalations


def _coverage(rows: dict[str, dict]) -> dict[str, dict]:
    return {
        metric: {
            "layers": len(layers),
            "layer_min": min(int(layer) for layer in layers),
            "layer_max": max(int(layer) for layer in layers),
            "from_union": sum(1 for row in layers.values() if row["source"] == "union"),
            "from_g3_only": sum(1 for row in layers.values()
                                if row["source"] == "g3_only"),
            "from_upstream_only": sum(1 for row in layers.values()
                                      if row["source"] == "upstream_fp32_only"),
        }
        for metric, layers in rows.items()
    }


def build(g3_report: dict, attribution: dict) -> dict:
    g3 = g3_per_layer(g3_report)
    upstream = upstream_fp32_per_layer(attribution)
    rows = union(g3, upstream)
    bounds, escalations = derive_bounds(rows)
    inputs = attribution["inputs"]
    upstream_run = inputs.get("upstream_f32", {})
    if upstream_run.get("cuda_used") is not False:
        raise ValueError("upstream FP32 run does not assert cuda_used=false")
    if upstream_run.get("attention_backend_effective") != "f32":
        raise ValueError("upstream run is not the FP32 attention branch")
    return {
        "issue": 57,
        "gate": GATE,
        "status": STATUS,
        "note": NOTE,
        "rounding_rule": ROUNDING_RULE,
        "metric_aliases": {
            metric: {"g3_field": g3_key, "g4_stage": stage}
            for metric, (g3_key, stage) in METRIC_ALIASES.items()
        },
        "inputs": {
            "g3_report": {"path": inputs["g3_report"]["path"],
                          "sha256": inputs["g3_report"]["sha256"]},
            "g4_attribution_stage_records": True,
            "upstream_f32_run": upstream_run,
        },
        "coverage": _coverage(rows),
        "per_layer": rows,
        "bounds": bounds,
        "escalations": escalations,
        "verdict": (
            f"{len(bounds)} state metric(s) bounded from the union, "
            f"{len(escalations)} escalated without a bound"
            if escalations
            else f"{len(bounds)} state metric(s) bounded from the union"
        ),
    }


def physical_union(artifact: dict, layer_types: list[str]) -> dict:
    """Restrict a built union to the (metric, layer) pairs the layer owns (G7.5).

    A pair is kept only when its layer's `layer_types` entry is the kind that
    physically carries the metric's state tensor. Restriction removes phantom
    pairs and never rewrites a retained one; bounds, escalations and coverage
    are re-derived from the retained rows, not carried over. The superseded
    union's fingerprint is recorded as provenance (I5).

    Refuses (fail closed) a pair whose measurement a physical layer implies but
    upstream never produced — a `null` there is a coverage hole, not a zero.
    """
    if not layer_types:
        raise ValueError("layer_types is empty: the config carries no layers")
    unknown_kinds = {kind for kind in layer_types if kind not in
                     ("linear_attention", "full_attention")}
    if unknown_kinds:
        raise ValueError(f"unrecognised layer type(s) {sorted(unknown_kinds)}")
    per_layer = artifact.get("per_layer")
    if not isinstance(per_layer, dict):
        raise ValueError("artifact carries no per_layer table")

    restricted: dict[str, dict] = {}
    for metric, rows in per_layer.items():
        kind = PHYSICAL_KIND_FOR_METRIC.get(metric)
        if kind is None:
            raise ValueError(f"no physical layer kind for metric {metric}")
        kept: dict[str, dict] = {}
        for layer, pair in rows.items():
            index = int(layer)
            if index >= len(layer_types):
                raise ValueError(f"{metric} L{layer} is beyond the config's layer count")
            if layer_types[index] != kind:
                continue
            if pair.get("upstream_fp32") is None:
                raise ValueError(
                    f"physically owned pair {metric} L{layer} has no upstream_fp32 "
                    "measurement: the contract cannot cover a state the upstream "
                    "run never measured"
                )
            kept[layer] = dict(pair)
        if not kept:
            raise ValueError(f"{metric} keeps no physical layer")
        restricted[metric] = kept

    bounds, escalations = derive_bounds(restricted)
    return {
        **artifact,
        "note": PHYSICAL_NOTE,
        "coverage": _coverage(restricted),
        "per_layer": restricted,
        "bounds": bounds,
        "escalations": escalations,
        "verdict": (
            f"{len(bounds)} state metric(s) bounded from the union, "
            f"{len(escalations)} escalated without a bound"
            if escalations
            else f"{len(bounds)} state metric(s) bounded from the union"
        ),
        "provenance": {"superseded_union": SUPERSEDED_UNION},
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--g3-report", type=Path, required=True)
    parser.add_argument("--g4-attribution", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True,
                        help="pinned Clover config; supplies layer_types (never hard-coded)")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()

    g3_report = json.loads(args.g3_report.read_text(encoding="utf-8"))
    attribution = json.loads(args.g4_attribution.read_text(encoding="utf-8"))
    layer_types = json.loads(args.config.read_text(encoding="utf-8"))["layer_types"]

    # The G3 digest recorded inside the G4 record must match the report actually
    # used, otherwise the union silently mixes two different campaigns.
    recorded = attribution["inputs"]["g3_report"]["sha256"]
    actual = sha256_file(args.g3_report)
    if recorded != actual:
        print(
            f"G3 report digest mismatch: G4 record says {recorded}, file is {actual}",
            file=sys.stderr,
        )
        return 3

    derived = physical_union(build(g3_report, attribution), layer_types)
    payload = json.dumps(derived, sort_keys=True, indent=1) + "\n"

    escalations = derived["escalations"]
    # A metric with no derivable bound is a loud signal, not a green table: same
    # contract as `g5_bounds.py`, which exits non-zero on escalation.
    escalation_code = 6 if escalations else 0

    if args.check:
        if not args.out.is_file():
            print(f"missing {args.out}", file=sys.stderr)
            return 4
        if args.out.read_text(encoding="utf-8") != payload:
            print(f"{args.out} does not re-derive from these inputs", file=sys.stderr)
            return 5
        if escalations:
            for metric, row in sorted(escalations.items()):
                print(
                    f"escalade {metric}: enveloppe union={row['envelope_union']:.16g} "
                    f"couche={row['worst_layer']:02d} — aucune borne dérivable",
                    file=sys.stderr,
                )
            print("check ok: la fixture se re-dérive, avec des métriques sans borne",
                  file=sys.stderr)
            return escalation_code
        print("check ok: the union envelope re-derives from the committed inputs")
        return 0

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(payload, encoding="utf-8")
    for metric, bound in sorted(derived["bounds"].items()):
        print(
            f"  {metric:16s} enveloppe union={bound['envelope_union']:.16g} "
            f"couche={bound['worst_layer']:02d} -> borne candidate={bound['candidate_bound']:.16g} "
            f"[{bound['status']}]",
            file=sys.stderr,
        )
    for metric, row in sorted(escalations.items()):
        print(
            f"  {metric:16s} enveloppe union={row['envelope_union']:.16g} "
            f"couche={row['worst_layer']:02d} -> ESCALADE, aucune borne dérivable "
            f"[{row['status']}]",
            file=sys.stderr,
        )
    print(f"  {derived['verdict']}", file=sys.stderr)
    return escalation_code


if __name__ == "__main__":
    raise SystemExit(main())
