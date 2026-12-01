#!/usr/bin/env python3
"""G7.1 reference for the Clover attention stage (issue #57).

Runs the **pinned upstream attention module itself** — not a transcription of it
— at the real Clover geometry, and records the stage inputs together with the
reference stage output: the `hidden_states * sigmoid(gate)` tensor handed to
`o_proj`, which is exactly what `attention_stage` returns as `gated`.

Only the attention module of the announced layers is built, loaded with the real
projection weights read straight out of the shards. The 65 GiB checkpoint is
never loaded. `CUDA_VISIBLE_DEVICES` is cleared before `torch` is imported and
the fixture records `torch.cuda.is_initialized()`, so the file itself carries the
evidence that no CUDA context was ever created.

Inputs are deterministic (fixed seed), so the fixture is reproducible byte for
byte; the tensors are stored in full (not stride-sampled) because the G7.1
criterion is `relL2` over the whole stage output, with no other threshold.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import platform
import shutil
import sys
import tempfile
from pathlib import Path

import os

# The host has a working GPU and torch reports it; a CPU reference must not be
# able to reach it by accident, so the device is excluded before torch loads.
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import torch  # noqa: E402  (must follow the device exclusion)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gen_m114_reference import (  # noqa: E402
    SAMPLING_FILE,
    SAMPLING_SHA256,
    SOURCE_FILE,
    SOURCE_REVISION,
    SOURCE_SHA256,
    sha256_file,
)

SEED = 20_261_130


def rope_theta(config) -> float:
    """The pinned config carries RoPE inside `rope_parameters`; older versions
    exposed it at the top level."""
    parameters = getattr(config, "rope_parameters", None) or {}
    return float(getattr(config, "rope_theta", None) or parameters["rope_theta"])
ENCODING = "little-endian uint16 BF16 bit patterns, hex-encoded"
CRITERION = "relL2 <= 2^-7 on the stage output; no other threshold"
# (tokens, prefix) shapes the pinned fixture actually exercises: prefill of the
# four-token prompt, then one-token decode over the four-token cache.
SHAPES = ((4, 0), (1, 4))


def bits(tensor: torch.Tensor) -> str:
    """Exact BF16 storage pattern of `tensor`, as hex."""
    flat = tensor.detach().to(torch.bfloat16).contiguous().reshape(-1)
    return flat.view(torch.uint16).numpy().astype("<u2").tobytes().hex()


def stage_case(attn, layer: int, tokens: int, prefix: int, config) -> dict:
    """One stage execution: capture inputs and the reference `gated` output."""
    held: dict[str, torch.Tensor] = {}
    handles = [
        attn.q_proj.register_forward_hook(
            lambda _m, _i, out: held.__setitem__("q_proj_out", out.detach())
        ),
        attn.k_proj.register_forward_hook(
            lambda _m, _i, out: held.__setitem__("k_proj_out", out.detach())
        ),
        attn.v_proj.register_forward_hook(
            lambda _m, _i, out: held.__setitem__("v_proj_out", out.detach())
        ),
        # The stage output: what upstream hands to `o_proj`, i.e.
        # `y.transpose(1,2).reshape(b,t,-1) * gate.sigmoid()` (line 447).
        attn.o_proj.register_forward_pre_hook(
            lambda _m, i: held.__setitem__("gated", i[0].detach())
        ),
    ]

    generator = torch.Generator().manual_seed(SEED + layer * 1000 + tokens)
    hidden = config.hidden_size
    heads, kv_heads, head_dim = (
        config.num_attention_heads,
        config.num_key_value_heads,
        config.head_dim,
    )
    x = (
        torch.randn(
            (1, tokens, hidden), generator=generator, dtype=torch.float32
        ).to(torch.bfloat16)
        * torch.tensor(0.5, dtype=torch.bfloat16)
    )
    cache = None
    if prefix:
        cache = {
            "key": (
                torch.randn(
                    (1, kv_heads, prefix, head_dim),
                    generator=generator,
                    dtype=torch.float32,
                ).to(torch.bfloat16)
                * torch.tensor(0.5, dtype=torch.bfloat16)
            ),
            "value": (
                torch.randn(
                    (1, kv_heads, prefix, head_dim),
                    generator=generator,
                    dtype=torch.float32,
                ).to(torch.bfloat16)
                * torch.tensor(0.5, dtype=torch.bfloat16)
            ),
        }
    # Upstream keeps the cache as `[batch, kv_heads, prefix, head_dim]`; the Rust
    # stage consumes it row-major as `[prefix][kv_heads][head_dim]` (it divides the
    # length by `kv_heads * head_dim` to count cached tokens). Emit the layout the
    # consumer expects, and keep the module's own view untouched.
    def cache_rows(tensor: torch.Tensor) -> torch.Tensor:
        rows = tensor[0].transpose(0, 1).contiguous()
        assert tuple(rows.shape) == (prefix, kv_heads, head_dim)
        return rows
    valid = torch.ones((1, tokens), dtype=torch.bool)
    prefix_valid = torch.ones((1, prefix), dtype=torch.bool)
    positions = torch.arange(prefix, prefix + tokens, dtype=torch.long).reshape(1, tokens)

    try:
        with torch.inference_mode():
            attn(x, cache, valid, prefix_valid, positions, preview=False)
    finally:
        for handle in handles:
            handle.remove()

    missing = {"q_proj_out", "k_proj_out", "v_proj_out", "gated"} - held.keys()
    if missing:
        raise RuntimeError(f"hooks did not capture {sorted(missing)}")

    gated = held["gated"]
    reference = gated.to(torch.float32)
    return {
        "layer": layer,
        "tokens": tokens,
        "prefix": prefix,
        "preview": False,
        "positions": positions[0].tolist(),
        "block_valid": valid[0].tolist(),
        "prefix_valid": prefix_valid[0].tolist(),
        "q_proj_out": bits(held["q_proj_out"]),
        "k_proj_out": bits(held["k_proj_out"]),
        "v_proj_out": bits(held["v_proj_out"]),
        "cached_keys": bits(cache_rows(cache["key"])) if cache else "",
        "cached_values": bits(cache_rows(cache["value"])) if cache else "",
        "q_norm_weight": bits(attn.q_norm.weight),
        "k_norm_weight": bits(attn.k_norm.weight),
        "reference_gated": bits(gated),
        "reference_shape": list(gated.shape),
        "reference_absmax": reference.abs().max().item(),
        "reference_sum_squares": (reference * reference).sum().item(),
        "element_counts": {
            "q_proj_out": tokens * 2 * heads * head_dim,
            "k_proj_out": tokens * kv_heads * head_dim,
            "v_proj_out": tokens * kv_heads * head_dim,
            "cached_keys": prefix * kv_heads * head_dim,
            "reference_gated": tokens * heads * head_dim,
        },
    }


def load_attention_weights(checkpoint: Path, layer: int, index: dict) -> dict:
    """Read one attention block's weights out of the shards, model unloaded."""
    from safetensors.torch import safe_open

    prefix = f"model.layers.{layer}.self_attn"
    tensors: dict[str, torch.Tensor] = {}
    for key in ("q_proj", "k_proj", "v_proj", "o_proj", "q_norm", "k_norm"):
        name = f"{prefix}.{key}.weight"
        shard = checkpoint / index["weight_map"][name]
        with safe_open(str(shard), framework="pt") as handle:
            tensors[f"{key}.weight"] = handle.get_tensor(name)
    return tensors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--layers", type=int, nargs="+", default=[3, 39])
    args = parser.parse_args()

    root = args.checkpoint.resolve()
    if not root.is_dir():
        print(f"checkpoint directory not found: {root}", file=sys.stderr)
        return 2
    if sha256_file(root / SOURCE_FILE) != SOURCE_SHA256:
        print("upstream modeling source digest mismatch", file=sys.stderr)
        return 3
    if sha256_file(root / SAMPLING_FILE) != SAMPLING_SHA256:
        print("upstream sampling source digest mismatch", file=sys.stderr)
        return 3

    staging = Path(tempfile.mkdtemp(prefix="claymore-g71-attention-"))
    try:
        package = staging / "upstream_clover"
        package.mkdir()
        for name in (
            "configuration_clover_moe.py",
            "modeling_clover_moe.py",
            "sampling_clover_moe.py",
        ):
            shutil.copy2(root / name, package / name)
        (package / "__init__.py").write_text("", encoding="utf-8")
        sys.path.insert(0, str(staging))

        from upstream_clover.configuration_clover_moe import CloverMoeConfig
        from upstream_clover.modeling_clover_moe import CloverAttention

        config = CloverMoeConfig.from_pretrained(str(root))
        if config.attention_backend != "sdpa":
            print(
                f"pinned config must run the sdpa branch, got {config.attention_backend!r}",
                file=sys.stderr,
            )
            return 4

        index = json.loads((root / "model.safetensors.index.json").read_text())
        cases: list[dict] = []
        for layer in args.layers:
            weights = load_attention_weights(root, layer, index)
            attn = CloverAttention(config)
            attn.load_state_dict(weights, strict=True)
            attn.to(torch.bfloat16).eval()
            for tokens, prefix in SHAPES:
                cases.append(stage_case(attn, layer, tokens, prefix, config))
                print(
                    f"  L{layer:02d} t={tokens} prefix={prefix} capturé",
                    file=sys.stderr,
                    flush=True,
                )
            del attn, weights

        fixture = {
            "schema": "clover-g71-attention-stage/1",
            "purpose": (
                "G7.1 stage-level reference for the additive SDPA-BF16 attention "
                "variant: real L03/L39 projection weights, real geometry, upstream "
                "module executed verbatim on CPU"
            ),
            "criterion": CRITERION,
            "encoding": ENCODING,
            "tensor_layouts": {
                "q_proj_out": "[tokens][query_heads][2 * head_dim] (head | gate, upstream view+chunk)",
                "k_proj_out": "[tokens][kv_heads][head_dim]",
                "v_proj_out": "[tokens][kv_heads][head_dim]",
                "cached_keys": "[prefix][kv_heads][head_dim] (upstream [b,kv,prefix,dim] transposed)",
                "cached_values": "[prefix][kv_heads][head_dim]",
                "reference_gated": "[tokens][query_heads * head_dim], the tensor handed to o_proj",
            },
            "seed": SEED,
            "shapes": [{"tokens": t, "prefix": p} for t, p in SHAPES],
            "layers": args.layers,
            "geometry": {
                "hidden_size": config.hidden_size,
                "query_heads": config.num_attention_heads,
                "kv_heads": config.num_key_value_heads,
                "head_dim": config.head_dim,
                "group": config.num_attention_heads // config.num_key_value_heads,
                "epsilon": config.rms_norm_eps,
                "rope_theta": rope_theta(config),
                "partial_rotary_factor": config.partial_rotary_factor,
                "attention_backend": config.attention_backend,
                "attention_bias": bool(config.attention_bias),
            },
            "source_revision": SOURCE_REVISION,
            "source_sha256": SOURCE_SHA256,
            "sampling_source_sha256": SAMPLING_SHA256,
            "config_sha256": sha256_file(root / "config.json"),
            "index_sha256": sha256_file(root / "model.safetensors.index.json"),
            "torch_version": torch.__version__,
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "cuda_used": torch.cuda.is_initialized(),
            "cases": cases,
        }
    finally:
        shutil.rmtree(staging, ignore_errors=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(fixture, sort_keys=True) + "\n", encoding="utf-8")
    print(
        f"cuda_used={fixture['cuda_used']} torch={fixture['torch_version']} "
        f"cases={len(cases)}",
        file=sys.stderr,
    )
    if fixture["cuda_used"]:
        print("a CUDA context was created: refusing to emit a CPU reference", file=sys.stderr)
        return 5
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
