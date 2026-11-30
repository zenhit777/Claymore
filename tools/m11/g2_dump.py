#!/usr/bin/env python3
"""Issue #57 G2: dump the recorded upstream stages at *real* model dimensions.

The first-divergence fixture keeps wide tensors strided so it stays reviewable.
G2 needs the opposite: the complete stage tensors of three representative
decoder layers, so the Rust harness can feed the *recorded upstream operand*
into one production Claymore stage at a time and report, for every stage,

    max absolute error, max relative error, relL2, number of elements outside
    the bound, first divergent element index, first divergent stage.

The three layers are chosen from the pinned `layer_types` list:

    early GDN layer   = first  `linear_attention`
    full attention    = first  `full_attention`
    deep GDN layer    = last   `linear_attention`

Only *activations* are written here. Layer weights stay in the checkpoint and
are read by the Rust harness from the same pinned shards, which keeps the
fixture directory a few MiB instead of hundreds.

Everything is written as raw little-endian samples next to a manifest that
records dtype, shape, element count, byte count and SHA-256 per file, so the
Rust side never has to guess a layout and any regeneration is detectable.

CPU only: this module never moves a tensor off the CPU, never initialises CUDA
and never queries a device. `torch.cuda.is_initialized()` is recorded as an
observation, never forced.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch

#: stage key (as captured by `StageRecorder`) -> G2 stage name. The names are a
#: stable contract with `crates/claymore-model-clover/tests/issue_57_g2_real_dims.rs`.
G2_STAGES: tuple[tuple[str, str], ...] = (
    # stage ladder shared by both layer families
    ("layer_input", "layer_input"),
    ("layer_output", "layer_output"),
    ("attention_output", "attention_output"),
    ("moe_output", "moe_output"),
    ("post_norm", "post_attention_norm"),
    # GDN (linear attention) stage operands
    ("gdn_a_logit", "in_proj_a"),
    ("gdn_b_logit", "in_proj_b"),
    ("gdn_qkv_raw", "in_proj_qkv"),
    ("gdn_z", "in_proj_z"),
    ("gdn_norm_in", "norm_in"),
    ("gdn_out", "out_proj"),
    ("gdn_y_norm_out", "y_norm_out"),
    ("conv_mixed", "causal_conv_output"),
    ("updated_state", "ssm_state_updates"),
    # full attention stage operands
    ("attn_q_raw", "q_proj"),
    ("attn_k_raw", "k_proj"),
    ("attn_v", "v_proj"),
    # The exact operand the production attention/GDN stage receives: what
    # upstream hands the module after `input_layernorm`.
    ("attn_norm_in", "attention_norm_in"),
    ("attn_o_in", "o_proj_in"),
    ("attn_out", "o_proj"),
    # MoE routing operands (the first routing flip is the #57 question)
    ("router_input", "router_input"),
    ("router_logits", "router_logits"),
    ("expert_ids", "expert_ids"),
    ("expert_weights", "expert_weights"),
)

_DTYPE_CODES: dict[torch.dtype, tuple[str, int]] = {
    torch.bfloat16: ("bf16-u16", 2),
    torch.float16: ("f16-u16", 2),
    torch.float32: ("f32", 4),
    torch.float64: ("f64", 8),
    torch.int32: ("i32", 4),
    torch.int64: ("i64", 8),
    torch.bool: ("bool-u8", 1),
    torch.uint8: ("u8", 1),
}


def choose_g2_layers(layer_types) -> dict[str, int]:
    """Pick the three representative layers from the pinned `layer_types`."""
    types = list(layer_types)
    linear = [index for index, kind in enumerate(types) if kind == "linear_attention"]
    full = [index for index, kind in enumerate(types) if kind == "full_attention"]
    if not linear or not full:
        raise ValueError(
            "layer_types must contain both linear_attention and full_attention"
        )
    return {
        "early_gdn": linear[0],
        "full_attention": full[0],
        "deep_gdn": linear[-1],
    }


class RawStageDumper:
    """Writes complete stage tensors of selected layers, one file per stage."""

    def __init__(self, root: Path, layers: dict[str, int]) -> None:
        self.root = Path(root)
        self.layers = layers
        self.by_layer = {index: role for role, index in layers.items()}
        if len(self.by_layer) != len(layers):
            raise ValueError(f"G2 layer indices are not unique: {layers}")
        self.root.mkdir(parents=True, exist_ok=True)
        self.files: dict[str, dict] = {}

    def dump_pass(self, capture_pass: str, capture_by_layer) -> None:
        """Dump every selected layer of one recorded pass."""
        for index in sorted(self.by_layer):
            try:
                capture = capture_by_layer[index]
            except (IndexError, KeyError, TypeError):
                raise KeyError(f"pass {capture_pass}: no capture for layer {index}") from None
            self.dump(capture_pass, capture, index)

    def dump(self, capture_pass: str, capture: dict, index: int) -> None:
        role = self.by_layer.get(index)
        if role is None:
            raise KeyError(f"layer {index} is not a G2 layer")
        prefix = f"{capture_pass}/L{index:02d}_{role}"
        for key, stage in G2_STAGES:
            values = capture.get(key)
            if not values:
                continue
            tensor = values[0]
            if not isinstance(tensor, torch.Tensor):
                # `einsum` / `updated_state` hold python lists; only tensors are
                # part of the G2 contract.
                continue
            self._write(prefix, stage, tensor)

    def _write(self, prefix: str, stage: str, tensor: torch.Tensor) -> None:
        if tensor.device.type != "cpu":
            raise RuntimeError(f"stage {stage}: refused to dump a non-CPU tensor")
        code = _DTYPE_CODES.get(tensor.dtype)
        if code is None:
            raise TypeError(f"stage {stage}: unsupported dtype {tensor.dtype}")
        name, itemsize = code
        flat = tensor.detach().contiguous().reshape(-1)
        if tensor.dtype is torch.bfloat16:
            payload = flat.view(torch.uint16).numpy().tobytes(order="C")
        elif tensor.dtype is torch.float16:
            payload = flat.view(torch.uint16).numpy().tobytes(order="C")
        elif tensor.dtype is torch.bool:
            payload = flat.to(torch.uint8).numpy().tobytes(order="C")
        elif tensor.dtype in (torch.int32, torch.int64):
            payload = flat.numpy().tobytes(order="C")
        elif tensor.dtype in (torch.float32, torch.float64):
            payload = flat.numpy().tobytes(order="C")
        else:  # pragma: no cover - the table above is exhaustive
            raise TypeError(f"stage {stage}: unsupported dtype {tensor.dtype}")
        if len(payload) != flat.numel() * itemsize:
            raise RuntimeError(f"stage {stage}: payload size drift")
        relative = f"{prefix}/{stage}.{name}.bin"
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
        digest = hashlib.sha256(payload).hexdigest()
        entry = {
            "file": relative,
            "dtype": name,
            "itemsize": itemsize,
            "shape": [int(size) for size in tensor.shape],
            "elements": int(flat.numel()),
            "bytes": len(payload),
            "sha256": digest,
        }
        if relative in self.files and self.files[relative]["sha256"] != digest:
            raise RuntimeError(f"stage {relative}: nondeterministic rewrite")
        self.files[relative] = entry

    def manifest(self) -> dict:
        return {
            "reference_kind": "authentic_upstream_cpu_replay",
            "g2_layers": {role: index for role, index in self.layers.items()},
            "stage_names": {key: stage for key, stage in G2_STAGES},
            "files": [self.files[key] for key in sorted(self.files)],
            "total_bytes": sum(entry["bytes"] for entry in self.files.values()),
        }


def write_manifest(path: Path, manifest: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(manifest, sort_keys=True, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )


def deterministic_prompt(base: list[int], tokens: int) -> list[int]:
    """Deterministic prompt of `tokens` ids, built by cycling the pinned prompt.

    No RNG, no tokenizer call: the same ids on every machine, so G2 runs are
    byte-comparable across hosts.
    """
    if tokens <= 0:
        raise ValueError("token count must be positive")
    if not base:
        raise ValueError("the pinned prompt must not be empty")
    return [base[index % len(base)] for index in range(tokens)]


def plan_report(layers: dict[str, int], tokens: int) -> str:
    stages = len(G2_STAGES)
    return (
        f"G2 plan: layers={layers} tokens={tokens} "
        f"stages_per_layer<={stages} passes=3 (preview, prefill, continuation)"
    )
