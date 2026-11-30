#!/usr/bin/env python3
"""G4 root-cause attribution: how much of the natural divergence is the attention dtype.

G2 left one question open and explicitly out of reach of its own measurements:
is the attention/GDN divergence a *dtype* difference (the pinned release computes
attention through `F.scaled_dot_product_attention` on BF16 tensors, while the
Claymore CPU reference computes it in FP32) or a *computation* difference? The
audit's own words: "La distinguer demande une exécution amont avec le noyau
d'attention forcé en F32 - à ordonner par l'architecte, pas à improviser."

G4 then asked a numeric question with a predeclared answer rule: if the natural
recurrent state exceeds 1.0 around L21-L22, the admissible-perturbation control
must show the same phenomenon at comparable depth, otherwise the recurrence is
amplifying faster than noise explains and the divergence is a defect to correct,
not a bound to propose. The measured control (the G3 router-logit family) never
exceeds 0.70 anywhere; the natural run reaches 1.39 at L22. So G4 reports the
deep states as outside the envelope, and the cause has to be attributed before
any bound can be proposed.

This tool closes that gap without touching Claymore. It compares, per layer and
per state tensor, two relL2 curves measured over the *same* strided sample of
the *same* pinned checkpoint:

* `natural` - Claymore (FP32 attention) vs the pinned upstream release (BF16 SDPA
  attention). Read from the committed differential log: this is the divergence
  G4 put outside the envelope.
* `dtype_only` - the pinned upstream release against *itself*, run once with
  `attention_backend="sdpa"` (the release default) and once with
  `attention_backend` overridden to the upstream FP32 branch by
  `gen_m114_attention_dtype_reference.py`. Same weights, same prompt, same
  routing, same convolution, same recurrence: the only thing that differs is the
  attention kernel's accumulation dtype.

`dtype_ratio = natural / dtype_only` is the fraction of the natural divergence
that the attention dtype alone accounts for. `dtype_ratio <= 1` at a layer means
the dtype difference by itself produces *at least* as much divergence as the
whole Claymore-vs-upstream gap at that layer: the gap is a dtype choice, not a
defect in the recurrence. A layer with `dtype_ratio` far above 1 means the dtype
does not explain the gap and something else is going on there.

The dtype fixture is a diagnostic observation of upstream, not a reference for
any test: it never enters a comparison policy, a bound, or a tolerance. It is
kept outside `docs/audits/fixtures/` on purpose so it cannot be mistaken for one.

Caveat recorded for the reader: the upstream FP32 branch computes the *scores*
in FP32 but casts the attention probabilities back to `v.dtype` (BF16) before
`probs @ v`. So `dtype_only` isolates "fused BF16 SDPA vs explicit FP32-score
two-step", not "attention entirely in FP32". It is a lower bound on the width of
the attention-dtype axis, which is the conservative direction for the conclusion.

Usage:
    python3 tools/m11/g4_dtype_attribution.py \
        --upstream-sdpa docs/audits/fixtures/m114-upstream-reference.json \
        --upstream-f32  /tmp/m114-upstream-f32-attention.json \
        --natural-log   docs/audits/logs/issue-57-checkpoint-differential-2026-11-30.txt \
        --g3-report     docs/audits/fixtures/issue57-g3-noise-floor-2026-11-30.json \
        --out           docs/audits/fixtures/issue57-g4-dtype-attribution-2026-11-30.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import sys
from collections import defaultdict
from pathlib import Path

# State kinds: the fixture key, the differential-log stage name, and whether the
# tensor is sampled as a strided vector (states) or as per-token rows (KV cache).
STATE_KINDS = (
    ("conv_state", "gdn_conv_state", "vector"),
    ("ssm_state", "gdn_ssm_state", "vector"),
    ("key", "kv_key", "matrix"),
    ("value", "kv_value", "matrix"),
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def rel_l2(baseline: dict, other: dict) -> float | None:
    """relL2 of `other` measured against `baseline`.

    The denominator is the *baseline* norm, matching the Rust differential, which
    reports `rel_l2 = ||claymore - upstream|| / ||upstream||`. Both curves compared
    here are measured against the same upstream SDPA run, so their denominators
    agree and the ratio of the two curves is meaningful.
    """
    if baseline.get("length") != other.get("length"):
        return None
    left = other["sample_values"]
    right = baseline["sample_values"]
    numerator = sum((a - b) ** 2 for a, b in zip(left, right))
    denominator = sum(b * b for b in right)
    if denominator == 0.0:
        return 0.0 if numerator == 0.0 else None
    return math.sqrt(numerator / denominator)


def rel_l2_matrix(baseline: dict, other: dict) -> float | None:
    """Worst-row relL2 of a sampled `[token, features]` record."""
    rows = [
        value
        for value in (
            rel_l2(a, b) for a, b in zip(baseline["rows"], other["rows"])
        )
        if value is not None
    ]
    return max(rows) if rows else None


def dtype_curves(sdpa: dict, f32: dict) -> dict[str, dict[str, dict[int, float]]]:
    """relL2(upstream-FP32, upstream-SDPA) per pass, kind and layer."""
    curves: dict[str, dict[str, dict[int, float]]] = {}
    for pass_name in ("prefill", "continuation"):
        entry_a = sdpa.get(pass_name)
        entry_b = f32.get(pass_name)
        if not entry_a or not entry_b:
            continue
        per_kind: dict[str, dict[int, float]] = {}
        for state_a, state_b in zip(entry_a["states"], entry_b["states"]):
            if state_a["layer"] != state_b["layer"]:
                continue
            layer = state_a["layer"]
            for fixture_key, _log_stage, shape in STATE_KINDS:
                if fixture_key not in state_a or fixture_key not in state_b:
                    continue
                value = (
                    rel_l2_matrix(state_a[fixture_key], state_b[fixture_key])
                    if shape == "matrix"
                    else rel_l2(state_a[fixture_key], state_b[fixture_key])
                )
                if value is None:
                    continue
                per_kind.setdefault(fixture_key, {})[layer] = value
        curves[pass_name] = per_kind
    return curves


def natural_curves(log_path: Path) -> dict[str, dict[str, dict[int, float]]]:
    """relL2(Claymore, upstream) per pass, log stage and layer."""
    curves: dict[str, dict[str, dict[int, float]]] = {}
    for line in log_path.read_text(errors="replace").splitlines():
        if not line.startswith("diff,natural."):
            continue
        fields = line.strip().split(",")
        if len(fields) < 6:
            continue
        try:
            _prefix, pass_name, stage_layer = fields[1].split(".", 2)
            stage, layer_text = stage_layer.split("#L")
            rel = float(fields[5])
        except ValueError:
            continue
        curves.setdefault(pass_name, {}).setdefault(stage, {})[int(layer_text)] = rel
    return curves


def control_curve(report_path: Path) -> dict[int, float]:
    """G3 admissible-control maximum of `ssm_state` relL2 per layer."""
    report = json.loads(report_path.read_text())
    control: dict[int, float] = defaultdict(float)
    for prompt in report["prompts"]:
        for variant in prompt["variants"]:
            for state in variant.get("per_layer_state", ()):
                control[state["layer"]] = max(
                    control[state["layer"]], state["ssm_rel_l2"]
                )
    return dict(control)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--upstream-sdpa", required=True, type=Path)
    parser.add_argument("--upstream-f32", required=True, type=Path)
    parser.add_argument("--natural-log", required=True, type=Path)
    parser.add_argument("--g3-report", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    sdpa = json.loads(args.upstream_sdpa.read_text())
    f32 = json.loads(args.upstream_f32.read_text())
    if f32.get("attention_backend_effective") == "sdpa":
        print("the FP32 fixture did not override the attention backend", file=sys.stderr)
        return 2
    if f32.get("prompt_token_ids") != sdpa.get("prompt_token_ids"):
        print("the two upstream fixtures were not produced from the same prompt",
              file=sys.stderr)
        return 2
    if f32.get("strides") != sdpa.get("strides"):
        print("the two upstream fixtures use different sampling strides", file=sys.stderr)
        return 2
    if f32.get("source_sha256") != sdpa.get("source_sha256"):
        print("the two upstream fixtures come from different upstream sources",
              file=sys.stderr)
        return 2

    dtype = dtype_curves(sdpa, f32)
    natural = natural_curves(args.natural_log)
    control = control_curve(args.g3_report)

    comparison: list[dict] = []
    summary: list[dict] = []
    for fixture_key, log_stage, _shape in STATE_KINDS:
        for pass_name in ("prefill", "continuation"):
            per_dtype = dtype.get(pass_name, {}).get(fixture_key, {})
            per_natural = natural.get(pass_name, {}).get(log_stage, {})
            layers = sorted(set(per_dtype) & set(per_natural))
            if not layers:
                continue
            cases = []
            for layer in layers:
                dtype_value = per_dtype[layer]
                natural_value = per_natural[layer]
                # A dtype effect of exactly zero with a non-zero natural gap cannot
                # be expressed as a ratio; it is reported as unexplained rather
                # than as an infinite one, so the artifact stays strict JSON.
                if dtype_value is None or dtype_value <= 0.0:
                    ratio = None if natural_value > 0.0 else 0.0
                    explained = natural_value == 0.0
                else:
                    ratio = natural_value / dtype_value
                    explained = dtype_value >= natural_value
                cases.append(
                    {
                        "layer": layer,
                        "natural_rel_l2": natural_value,
                        "dtype_only_rel_l2": dtype_value,
                        "dtype_ratio": ratio,
                        "natural_above_one": natural_value > 1.0,
                        "dtype_only_above_one": bool(
                            dtype_value is not None and dtype_value > 1.0
                        ),
                        "control_max_rel_l2": (
                            control.get(layer) if fixture_key == "ssm_state" else None
                        ),
                        # The attribution question, stated per case: at this layer,
                        # does the attention dtype alone account for the natural gap?
                        "dtype_explains": explained,
                    }
                )
            explained_count = sum(1 for case in cases if case["dtype_explains"])
            finite_ratios = [
                case["dtype_ratio"] for case in cases if case["dtype_ratio"] is not None
            ]
            natural_over_one = [c["layer"] for c in cases if c["natural_above_one"]]
            dtype_over_one = [c["layer"] for c in cases if c["dtype_only_above_one"]]
            unexplained = [c["layer"] for c in cases if not c["dtype_explains"]]
            comparison.append(
                {
                    "pass": pass_name,
                    "stage": log_stage,
                    "cases": cases,
                    "layers": len(cases),
                    "dtype_explains_layers": explained_count,
                    "natural_above_one_layers": natural_over_one,
                    "dtype_only_above_one_layers": dtype_over_one,
                    "unexplained_layers": unexplained,
                    "max_dtype_ratio": max(finite_ratios) if finite_ratios else None,
                }
            )
            summary.append(
                {
                    "pass": pass_name,
                    "stage": log_stage,
                    "layers": len(cases),
                    "dtype_explains_layers": explained_count,
                    "max_dtype_ratio": max(finite_ratios) if finite_ratios else None,
                    "median_dtype_ratio": (
                        sorted(finite_ratios)[len(finite_ratios) // 2]
                        if finite_ratios
                        else None
                    ),
                    "natural_max": max(c["natural_rel_l2"] for c in cases),
                    "dtype_only_max": max(
                        (
                            c["dtype_only_rel_l2"]
                            for c in cases
                            if c["dtype_only_rel_l2"] is not None
                        ),
                        default=None,
                    ),
                    "unexplained_layers": unexplained,
                }
            )

    # The verdict G4 needs, in the architect's own terms. A stage is attributed to
    # the attention dtype when every layer that leaves the control envelope is also
    # reproduced (at least as strongly) by the dtype-only replay.
    verdict: dict[str, object] = {}
    for entry in comparison:
        if entry["stage"] != "gdn_ssm_state":
            continue
        outside = [
            case["layer"]
            for case in entry["cases"]
            if case["control_max_rel_l2"] is not None
            and case["natural_rel_l2"] > case["control_max_rel_l2"]
        ]
        covered = [
            layer
            for layer in outside
            if any(
                case["layer"] == layer and case["dtype_explains"]
                for case in entry["cases"]
            )
        ]
        verdict = {
            "pass": entry["pass"],
            "layers_outside_control_envelope": outside,
            "layers_reproduced_by_dtype_only": covered,
            "attributed_to_attention_dtype": bool(outside) and outside == covered,
        }
        break

    document = {
        "schema_version": 1,
        "issue": 57,
        "gate": "G4",
        "tool": "tools/m11/g4_dtype_attribution.py",
        "inputs": {
            "upstream_sdpa": {
                "path": str(args.upstream_sdpa),
                "sha256": sha256_file(args.upstream_sdpa),
                "attention_backend": sdpa.get("attention_backend_effective", "sdpa"),
            },
            "upstream_f32": {
                "path": str(args.upstream_f32),
                "sha256": sha256_file(args.upstream_f32),
                "attention_backend_pinned": f32.get("attention_backend_pinned"),
                "attention_backend_effective": f32.get("attention_backend_effective"),
                "torch_version": f32.get("torch_version"),
                "cuda_used": f32.get("cuda_used"),
            },
            "natural_log": {
                "path": str(args.natural_log),
                "sha256": sha256_file(args.natural_log),
            },
            "g3_report": {
                "path": str(args.g3_report),
                "sha256": sha256_file(args.g3_report),
            },
        },
        "platform": platform.platform(),
        "method": (
            "natural = relL2(Claymore, upstream BF16-SDPA) from the committed "
            "differential log. dtype_only = relL2(upstream FP32-attention branch, "
            "upstream BF16-SDPA) over the same strided sample of the same pinned "
            "checkpoint; weights, prompt, routing, convolution and recurrence are "
            "identical, only the attention kernel differs. dtype_ratio = "
            "natural / dtype_only; a value <= 1 means the attention dtype alone "
            "produces at least the whole natural gap at that layer."
        ),
        "caveat": (
            "the upstream FP32 branch keeps `probs @ v` in BF16, so dtype_only "
            "isolates fused-BF16-SDPA vs FP32-score-two-step and is a lower bound "
            "on the width of the attention-dtype axis"
        ),
        "comparison": comparison,
        "ssm_state_verdict": verdict,
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(document, sort_keys=True, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )

    def fmt(value: float | None, spec: str) -> str:
        return "n/a" if value is None else format(value, spec)

    for entry in summary:
        print(
            f"{entry['stage']:14s} {entry['pass']:12s} layers={entry['layers']:3d} "
            f"dtype_explains={entry['dtype_explains_layers']:3d}/{entry['layers']:3d} "
            f"median_dtype_ratio={fmt(entry['median_dtype_ratio'], '.2f')} "
            f"max_dtype_ratio={fmt(entry['max_dtype_ratio'], '.2f')} "
            f"natural_max={fmt(entry['natural_max'], '.4f')} "
            f"dtype_only_max={fmt(entry['dtype_only_max'], '.4f')}"
        )
    print()
    print("ssm_state verdict:", json.dumps(verdict, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
