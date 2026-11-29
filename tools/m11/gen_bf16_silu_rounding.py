#!/usr/bin/env python3
"""Issue #57: BF16 rounding fixture for the SiLU(gate) * up contract (CPU only).

The pinned upstream SwiGLU and gated-norm paths (`CloverMLP.forward:511`,
`CloverExperts.forward:529`, `CloverRMSNorm.forward:246` of
`modeling_clover_moe.py` at the pinned revision) all evaluate
`F.silu(gate.float()) * up.float()` in FP32 and round to BF16 **once**, after
the multiplication. Rounding the SiLU output to BF16 *before* the
multiplication is a different arithmetic contract, and on operands whose
product sits near a BF16 rounding boundary it produces different bits.

This tool enumerates BF16 operand pairs, classifies them by value class, and
records for each pair both orders:

    single = bf16( silu_fp32(fp32(gate)) * fp32(up) )      # upstream contract
    alt    = bf16( bf16(silu_fp32(fp32(gate))) * fp32(up) )

The Rust test asserts production reproduces `single` for every recorded case,
and that the fixture is not vacuous: every value class must contribute
separators (cases with `single != alt`), so a production path that rounded the
gate early would fail somewhere in every class.

Values come from torch on CPU; nothing comes from the Rust code under test.
Operands are BF16 because that is what the upstream linear layers hand to the
gate, and BF16 -> FP32 is exact, so the FP32 arithmetic is fully determined by
the recorded bit patterns.

Usage:
    python3 tools/m11/gen_bf16_silu_rounding.py \
        --out docs/audits/fixtures/issue57-bf16-silu-rounding.json
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
from pathlib import Path

import torch

CLASSES = (
    "rounding_boundary",
    "negative_gate",
    "negative_up",
    "small_amplitude",
    "large_amplitude",
    "near_zero",
    "typical_amplitude",
)
PER_CLASS = 6
PER_CLASS_SEPARATORS = 2
CHUNK = 250_000
MAX_SAMPLES = 8_000_000
# Products whose discarded BF16 bits are within this many units of the
# halfway point count as rounding-boundary operands.
BOUNDARY_WINDOW = 8

UPSTREAM_CONTRACTS = (
    "CloverMLP.forward:511",
    "CloverExperts.forward:529",
    "CloverRMSNorm.forward:246",
)
UPSTREAM_SOURCE_SHA256 = (
    "2584bd5502d6109c2cea9bee2f2ec98f147bbb8954c43858c0315eb4af9ffb0c"
)


def classify_masks(gate: torch.Tensor, up: torch.Tensor, product: torch.Tensor) -> dict:
    """Value-class masks over a chunk of pairs, most specific first."""
    magnitude = product.abs()
    discarded = product.view(torch.int32) & 0xFFFF
    boundary = (discarded >= 0x8000 - BOUNDARY_WINDOW) & (
        discarded <= 0x8000 + BOUNDARY_WINDOW
    )
    near_zero = (magnitude < 1e-20) | ((gate < 0) & (magnitude < 1e-8))
    masks = {
        "rounding_boundary": boundary,
        "near_zero": near_zero,
        "negative_gate": gate < 0,
        "negative_up": up < 0,
        "small_amplitude": magnitude < 1e-3,
        "large_amplitude": magnitude > 1e2,
    }
    taken = torch.zeros(gate.shape, dtype=torch.bool)
    ordered: dict[str, torch.Tensor] = {}
    for name, mask in masks.items():
        ordered[name] = mask & ~taken
        taken |= ordered[name]
    ordered["typical_amplitude"] = ~taken
    return ordered


def evaluate_pair(gate_bits: int, up_bits: int) -> dict:
    """Re-derive one recorded case exactly as the sweep computed it."""
    gate = torch.tensor([gate_bits], dtype=torch.uint16).view(torch.bfloat16)
    up = torch.tensor([up_bits], dtype=torch.uint16).view(torch.bfloat16)
    silu = torch.nn.functional.silu(gate.float())
    product = silu * up.float()
    single = product.to(torch.bfloat16)
    alt = (silu.to(torch.bfloat16).float() * up.float()).to(torch.bfloat16)
    return {
        "gate_bits": int(gate.view(torch.uint16).item()),
        "up_bits": int(up.view(torch.uint16).item()),
        "gate_silu_bits": int(silu.to(torch.bfloat16).view(torch.uint16).item()),
        "single_round_bits": int(single.view(torch.uint16).item()),
        "alt_round_bits": int(alt.view(torch.uint16).item()),
        "discriminates": bool(
            single.view(torch.uint16).item() != alt.view(torch.uint16).item()
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--max-samples", type=int, default=MAX_SAMPLES)
    args = parser.parse_args()

    torch.set_grad_enabled(False)
    buckets: dict[str, dict[str, list[tuple[int, int]]]] = {
        name: {"separating": [], "identical": []} for name in CLASSES
    }
    generator = torch.Generator(device="cpu").manual_seed(20261129)
    examined = 0
    chunk_index = 0

    def full() -> bool:
        return all(
            len(buckets[name][key]) >= (
                PER_CLASS_SEPARATORS if key == "separating" else PER_CLASS
            )
            for name in CLASSES
            for key in buckets[name]
        )

    while examined < args.max_samples and not full():
        size = CHUNK
        # Log-uniform amplitude per chunk keeps every class reachable.
        amplitude = float(10.0 ** ((chunk_index % 11) - 5))
        gate = (
            (torch.rand(size, generator=generator) * 2 - 1) * amplitude
        ).to(torch.bfloat16)
        up = (
            (torch.rand(size, generator=generator) * 2 - 1) * max(amplitude, 1e-3)
        ).to(torch.bfloat16)
        finite = torch.isfinite(gate.float()) & torch.isfinite(up.float())
        gate, up = gate[finite], up[finite]
        if gate.numel() == 0:
            chunk_index += 1
            continue
        silu = torch.nn.functional.silu(gate.float())
        product = silu * up.float()
        single = product.to(torch.bfloat16)
        alt = (silu.to(torch.bfloat16).float() * up.float()).to(torch.bfloat16)
        separates = single.view(torch.uint16) != alt.view(torch.uint16)
        masks = classify_masks(gate, up, product)
        examined += size
        for name, mask in masks.items():
            for key, wanted in (
                ("separating", PER_CLASS_SEPARATORS),
                ("identical", PER_CLASS),
            ):
                need = wanted - len(buckets[name][key])
                if need <= 0:
                    continue
                selection = torch.nonzero(mask & separates if key == "separating"
                                           else mask & ~separates).flatten()[:need]
                for index in selection.tolist():
                    buckets[name][key].append(
                        (
                            int(gate[index].view(torch.uint16).item()),
                            int(up[index].view(torch.uint16).item()),
                        )
                    )
        chunk_index += 1

    cases: list[dict] = []
    separators: dict[str, int] = {}
    for name in CLASSES:
        bucket = buckets[name]
        chosen = [
            evaluate_pair(gate_bits, up_bits)
            for gate_bits, up_bits in bucket["separating"][:PER_CLASS_SEPARATORS]
        ]
        fill = PER_CLASS - len(chosen)
        chosen += [
            evaluate_pair(gate_bits, up_bits)
            for gate_bits, up_bits in bucket["identical"][:fill]
        ]
        fill = PER_CLASS - len(chosen)
        chosen += [
            evaluate_pair(gate_bits, up_bits)
            for gate_bits, up_bits in bucket["separating"][PER_CLASS_SEPARATORS:
                                                          PER_CLASS_SEPARATORS + fill]
        ]
        for case in chosen:
            case["class"] = name
        cases += chosen
        separators[name] = sum(1 for case in chosen if case["discriminates"])

    # Every recorded case must reproduce exactly what the sweep measured.
    for case in cases:
        again = evaluate_pair(case["gate_bits"], case["up_bits"])
        if any(again[key] != case[key] for key in again):
            print(f"non-deterministic case: {case}", file=sys.stderr)
            return 7

    missing_classes = [name for name in CLASSES if separators[name] == 0]
    fixture = {
        "generator": "tools/m11/gen_bf16_silu_rounding.py",
        "torch_version": torch.__version__,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "dtype": "bfloat16",
        "upstream_contracts": list(UPSTREAM_CONTRACTS),
        "upstream_source_sha256": UPSTREAM_SOURCE_SHA256,
        "single_round_formula": "bf16(silu_fp32(fp32(gate)) * fp32(up))",
        "alt_round_formula": "bf16(bf16(silu_fp32(fp32(gate))) * fp32(up))",
        "boundary_window": BOUNDARY_WINDOW,
        "examined": examined,
        "separators_per_class": separators,
        "cases": cases,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(fixture, sort_keys=True, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )
    print(
        f"wrote {args.out} examined={examined} cases={len(cases)} "
        f"separators={separators}",
        flush=True,
    )
    if missing_classes:
        print(
            f"classes without separators (fixture not discriminative there): "
            f"{missing_classes}",
            file=sys.stderr,
        )
        return 6
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
