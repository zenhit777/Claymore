#!/usr/bin/env python3
"""Issue #57: record the pinned upstream first-divergence reference (CPU only).

The M11.4 fixture (`gen_m114_reference.py`) records stride-sampled stage
outputs: enough to detect *that* a stage diverged, not enough to localize why.
Top-k boundary analysis needs the full 256 router logits, and the causal GDN
drift needs the per-token recurrent stages. This tool records both, plus the
exact BF16 row the router projection consumed, so the Rust side can localize
the first divergent element of

    post-attention norm -> router projection -> softmax -> top-k/coreset
    -> route weights

and the first divergent stage of

    in_proj_a/b -> softplus/sigmoid -> causal conv -> l2 norms -> einsum
    readout -> delta rule -> state update -> y readout

against the authentic upstream code: `modeling_clover_moe.py` at the pinned
revision, imported from the checkpoint and run on CPU with the release
weights. Nothing is transcribed. Values that are plain locals inside
`recurrent_commit_torch` are captured by proxying `torch.einsum`/`torch.where`
*inside the upstream module only* (the proxy forwards every other attribute and
calls the real functions), so every recorded tensor comes out of upstream code.

Memory: the model is constructed on the meta device and each decoder layer's
weights are streamed from the safetensors shards, assigned immediately before
that layer runs and released immediately after, so peak host RSS is a few GiB
instead of the full 69 GiB. The fidelity of that streaming path against
`from_pretrained` is verified, not assumed: every value the M11.4 fixture
records for `attention_output` / `moe_output` / `layer_output` / `router_logits`
is re-compared here, bit for bit, and the script aborts on a single mismatch.

A second causal replay with a different intra-op thread count measures the
reference's own reduction-order noise floor (`noise_floor` section): it turns
"the drift is accumulation order" from an assumption into a measurement.

Exactness of BF16 operands: full rows are stored as unsigned 16-bit memory
patterns (`bf16_bits`), so no decimal round-trip can perturb them.

Usage:
    python3 tools/m11/gen_issue57_stage_reference.py \
        --checkpoint /path/to/Clover-35B-A3B-Preview-4b0402b \
        --reference docs/audits/fixtures/m114-upstream-reference.json \
        --out docs/audits/fixtures/m114-issue57-first-divergence.json \
        --threads 8 --noise-threads 1
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import platform
import shutil
import sys
import tempfile
from pathlib import Path

import torch

from g2_dump import (
    G2_STAGES,
    RawStageDumper,
    choose_g2_layers,
    deterministic_prompt,
    plan_report,
    write_manifest,
)

SOURCE_REVISION = "4b0402b65e523d0183a14c431955438714cb16ff"
SOURCE_FILE = "modeling_clover_moe.py"
SOURCE_SHA256 = "2584bd5502d6109c2cea9bee2f2ec98f147bbb8954c43858c0315eb4af9ffb0c"
CONFIG_FILE = "config.json"
CONFIG_SHA256 = "e07639edf658af63dbbb52b6eb488d72d1a2f194f15638539b02e3e94b76ecf5"
INDEX_FILE = "model.safetensors.index.json"
INDEX_SHA256 = "6270f95c35739b2c40db0026e8683fb84544c258fa637cd88a3b4887a79fd063"

PROMPT_TOKEN_IDS = [151_644, 872, 198, 9_707]
CONTINUATION_TOKEN_ID = 9_707

# Wide tensors stay strided so the fixture remains reviewable; the router row
# (256 logits) and the router input rows of the frontier layers are complete
# because those are the operands the first-divergence questions are about.
HIDDEN_STRIDE = 64
CHANNEL_STRIDE = 256
A_LOG_STRIDE = 4
SSM_STATE_STRIDE = 4_096
TOKEN_STATE_STRIDE = 64

# The first divergent causal stage is a question about the front of the stack;
# deeper layers inherit it and are covered by the M11.4 state curves.
PER_TOKEN_STATE_LAYERS = (0,)
# Layers whose stage operands are recorded in full (BF16 bit patterns), so a
# test can feed the recorded upstream operand to one production primitive at a
# time and read out the first divergent stage.
PER_TOKEN_FULL_LAYERS = (0,)
# Checkpoint tensors a stage-isolation test needs as operands.
STAGE_PARAMETER_SUFFIXES = (
    "linear_attn.A_log",
    "linear_attn.dt_bias",
    "linear_attn.conv1d.weight",
)
# Full router input rows for the frontier layers (prefill flip L01,
# continuation flip L03, preview flip L06) and their neighbours.
ROUTER_INPUT_LAYERS = tuple(range(8))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sample(values: torch.Tensor, stride: int) -> dict:
    """FP32/BF16 tensor -> strided float samples plus exact aggregates."""
    flat = values.detach().to(torch.float64).reshape(-1)
    return {
        "length": int(flat.numel()),
        "stride": int(stride),
        "sample_values": [float(flat[i]) for i in range(0, flat.numel(), stride)],
        "absmax": float(flat.abs().max()),
        "sum_squares": float(flat.square().sum()),
    }


def flatten_rows(values: torch.Tensor) -> torch.Tensor:
    """[.., tokens, features] -> [tokens, features] (batch/heads flattened)."""
    tensor = values.detach()
    if tensor.dim() > 2:
        tensor = tensor.reshape(-1, tensor.shape[-1])
    return tensor


def bit_rows(values: torch.Tensor) -> dict:
    """[tokens, features] BF16 -> exact u16 memory patterns, row by row."""
    tensor = flatten_rows(values)
    if tensor.dtype is not torch.bfloat16:
        raise TypeError(f"bit_rows expects bfloat16, got {tensor.dtype}")
    bits = tensor.view(torch.uint16)
    return {
        "dtype": "bfloat16",
        "features": int(bits.shape[-1]),
        "rows": [[int(v) for v in row] for row in bits],
    }


def sampled_rows(values: torch.Tensor, stride: int) -> dict:
    tensor = flatten_rows(values).to(torch.float64)
    return {
        "features": int(tensor.shape[-1]),
        "stride": int(stride),
        "rows": [[float(v) for v in row[::stride]] for row in tensor],
    }


class TorchProxy:
    """Module-local `torch` façade that intercepts only einsum/where.

    Everything else is forwarded to the real module, and the intercepted calls
    run the real implementation, so the upstream numerics are untouched; the
    recorder merely observes them while one GDN layer is executing.
    """

    def __init__(self, real, recorder: "StageRecorder") -> None:
        object.__setattr__(self, "_real", real)
        object.__setattr__(self, "_recorder", recorder)

    def __getattr__(self, name):
        return getattr(object.__getattribute__(self, "_real"), name)

    def einsum(self, *args, **kwargs):
        recorder = object.__getattribute__(self, "_recorder")
        if recorder.active_layer is None:
            return getattr(object.__getattribute__(self, "_real"), "einsum")(
                *args, **kwargs
            )
        return recorder.on_einsum(*args, **kwargs)

    def where(self, *args, **kwargs):
        recorder = object.__getattribute__(self, "_recorder")
        if recorder.active_layer is None:
            return getattr(object.__getattribute__(self, "_real"), "where")(
                *args, **kwargs
            )
        return recorder.on_where(*args, **kwargs)


class StageRecorder:
    """Hook-captured stage outputs of one forward pass, per layer."""

    def __init__(self, config, per_token_layers: tuple[int, ...]) -> None:
        self.config = config
        self.per_token_layers = per_token_layers
        self.active_layer: int | None = None
        self.capture: dict[int, dict] = {}
        self.einsum_calls: list[tuple[torch.Tensor, tuple[torch.Tensor, ...]]] = []
        self.where_calls: list[torch.Tensor] = []
        self.handles: list = []
        self.reset()

    def reset(self) -> None:
        self.capture = {
            index: {key: [] for key in (
                "gdn_a_logit", "gdn_b_logit", "gdn_qkv_raw", "gdn_z",
                "gdn_norm_in", "gdn_out", "gdn_y_norm_out", "conv_mixed",
                "attn_q_raw", "attn_k_raw", "attn_v", "attn_o_in", "attn_out",
                # The exact operand of the attention/GDN block: what upstream
                # feeds the module after `input_layernorm`, i.e. the operand
                # Clover's `forward_gdn` / `forward_full_attention` expect.
                # Recorded for G2's real-dimension stage comparison.
                "attn_norm_in",
                "router_input", "router_logits", "post_norm", "moe_output",
                "layer_input", "attention_output", "layer_output",
                "expert_ids", "expert_weights", "einsum", "updated_state",
            )}
            for index in range(len(self.config.layer_types))
        }
        self.active_layer = None

    # -- hooks ------------------------------------------------------------
    def attach(self, model) -> None:
        for index, layer in enumerate(model.model.layers):
            self.handles.append(
                layer.register_forward_pre_hook(self._layer_pre(index))
            )
            self.handles.append(layer.register_forward_hook(self._layer_post(index)))
            attention = (
                layer.linear_attn if hasattr(layer, "linear_attn") else layer.self_attn
            )
            self.handles.append(
                attention.register_forward_hook(self._attention_hook(index))
            )
            # G2: the module's first positional argument is the post
            # `input_layernorm` operand, i.e. exactly what Clover hands to
            # `forward_gdn` / `forward_full_attention`.
            self.handles.append(
                attention.register_forward_pre_hook(self._attention_pre_hook(index))
            )
            if hasattr(layer, "linear_attn"):
                gdn = layer.linear_attn
                targets = (
                    ("in_proj_qkv", "gdn_qkv_raw"),
                    ("in_proj_a", "gdn_a_logit"),
                    ("in_proj_b", "gdn_b_logit"),
                    ("in_proj_z", "gdn_z"),
                    ("out_proj", "gdn_out"),
                )
            else:
                gdn = layer.self_attn
                targets = (
                    ("q_proj", "attn_q_raw"),
                    ("k_proj", "attn_k_raw"),
                    ("v_proj", "attn_v"),
                    ("o_proj", "attn_out"),
                )
            for attribute, key in targets:
                self.handles.append(
                    getattr(gdn, attribute).register_forward_hook(
                        self._tensor_hook(index, key)
                    )
                )
            if hasattr(gdn, "norm"):
                self.handles.append(
                    gdn.norm.register_forward_hook(
                        self._tensor_hook(index, "gdn_norm_in")
                    )
                )
            self.handles.append(
                layer.mlp.register_forward_hook(self._moe_hook(index))
            )
            self.handles.append(
                layer.mlp.gate.register_forward_pre_hook(self._router_pre_hook(index))
            )
            self.handles.append(
                layer.mlp.gate.register_forward_hook(
                    self._tensor_hook(index, "router_logits")
                )
            )
            # `CloverExperts.forward(x, ids, weights)` receives the *effective*
            # routing decision of the block: hooking it records upstream's own
            # expert ids and route weights, not a re-derivation of them.
            self.handles.append(
                layer.mlp.experts.register_forward_pre_hook(
                    self._experts_pre_hook(index)
                )
            )

    def detach(self) -> None:
        for handle in self.handles:
            handle.remove()
        self.handles.clear()

    def _tensor_hook(self, index: int, key: str):
        def hook(_module, _args, output):
            self.capture[index][key].append(output.detach())

        return hook

    def _moe_hook(self, index: int):
        def hook(_module, args, output):
            self.capture[index]["post_norm"].append(args[0].detach())
            self.capture[index]["moe_output"].append(output.detach())

        return hook

    def _router_pre_hook(self, index: int):
        def hook(_module, args):
            self.capture[index]["router_input"].append(args[0].detach())

        return hook

    def _experts_pre_hook(self, index: int):
        def hook(_module, args):
            # args == (x, ids [tokens, top_k], weights [tokens, top_k])
            self.capture[index]["expert_ids"].append(args[1].detach())
            self.capture[index]["expert_weights"].append(args[2].detach())

        return hook

    def on_causal_conv(self, joined: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        """Observe the causal convolution output of the layer being recorded."""
        result = self._causal_conv_original(joined, weight)
        if self.active_layer is not None:
            # [b, channels, length] -> [tokens, channels]
            mixed = result.detach().transpose(1, 2).reshape(-1, result.shape[1])
            self.capture[self.active_layer]["conv_mixed"].append(mixed)
        return result

    def install_causal_conv_probe(self, modeling) -> None:
        self._causal_conv_original = modeling.causal_conv_silu
        modeling.causal_conv_silu = self.on_causal_conv

    def _attention_hook(self, index: int):
        def hook(_module, _args, output):
            self.capture[index]["attention_output"].append(output[0].detach())

        return hook

    def _attention_pre_hook(self, index: int):
        def hook(_module, args):
            self.capture[index]["attn_norm_in"].append(args[0].detach())

        return hook

    def _layer_pre(self, index: int):
        def hook(_module, args):
            self.capture[index]["layer_input"].append(args[0].detach())
            if index in self.per_token_layers:
                self.einsum_calls.clear()
                self.where_calls.clear()
                self.active_layer = index

        return hook

    def _layer_post(self, index: int):
        def hook(_module, _args, output):
            self.capture[index]["layer_output"].append(output[0].detach())
            if index in self.per_token_layers:
                self.capture[index]["einsum"] = list(self.einsum_calls)
                self.capture[index]["updated_state"] = list(self.where_calls)
                self.active_layer = None
                self.einsum_calls.clear()
                self.where_calls.clear()

        return hook

    # -- observed torch calls --------------------------------------------
    def on_einsum(self, *args, **kwargs):
        result = torch.einsum(*args, **kwargs)
        # Operands are recorded too: the decayed state and the normalized q/k
        # are the actual inputs of the recurrent readouts, which is what a
        # stage-isolation test needs to feed one primitive at a time.
        self.einsum_calls.append((result, tuple(args[1:])))
        return result

    def on_where(self, *args, **kwargs):
        result = torch.where(*args, **kwargs)
        if isinstance(result, torch.Tensor) and result.dim() == 4:
            self.where_calls.append(result)
        return result


class LayerSwap:
    """Stream each decoder layer's weights in, run it, release it."""

    def __init__(self, model, root: Path, weight_map: dict[str, str]) -> None:
        from safetensors import safe_open

        self.safe_open = safe_open
        self.model = model
        self.root = root
        self.weight_map = weight_map
        self.layer_names: dict[int, list[str]] = {}
        for name in weight_map:
            if name.startswith("model.layers."):
                self.layer_names.setdefault(int(name.split(".")[2]), []).append(name)
        self.shards: dict[str, object] = {}
        self.handles: list = []
        self.active: dict[int, dict[str, torch.Tensor]] = {}

    def __enter__(self) -> "LayerSwap":
        for index, layer in enumerate(self.model.model.layers):
            self.handles.append(layer.register_forward_pre_hook(self._pre(index)))
            self.handles.append(layer.register_forward_hook(self._post(index)))
        return self

    def __exit__(self, *_exc) -> None:
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        for handle in self.shards.values():
            handle.__exit__(None, None, None)
        self.shards.clear()
        gc.collect()

    def _handle(self, shard: str):
        handle = self.shards.get(shard)
        if handle is None:
            handle = self.safe_open(str(self.root / shard), framework="pt")
            self.shards[shard] = handle
        return handle

    def _load(self, module: torch.nn.Module, index: int) -> dict[str, torch.Tensor]:
        previous: dict[str, torch.Tensor] = {}
        by_shard: dict[str, list[str]] = {}
        for name in sorted(self.layer_names.get(index, [])):
            by_shard.setdefault(self.weight_map[name], []).append(name)
        for shard, names in by_shard.items():
            handle = self._handle(shard)
            for name in names:
                local = name[len(f"model.layers.{index}.") :]
                owner = module
                for part in local.split(".")[:-1]:
                    owner = getattr(owner, part)
                leaf = local.split(".")[-1]
                previous[local] = getattr(owner, leaf)
                setattr(
                    owner,
                    leaf,
                    torch.nn.Parameter(handle.get_tensor(name), requires_grad=False),
                )
        return previous

    @staticmethod
    def _release(module: torch.nn.Module, previous: dict[str, torch.Tensor]) -> None:
        for local, meta in previous.items():
            owner = module
            for part in local.split(".")[:-1]:
                owner = getattr(owner, part)
            setattr(owner, local.split(".")[-1], meta)
        previous.clear()

    def _pre(self, index: int):
        def hook(module, _args):
            self.active[index] = self._load(module, index)

        return hook

    def _post(self, index: int):
        def hook(module, _args, _output):
            self._release(module, self.active.pop(index))
            gc.collect()

        return hook


def record_layers(
    recorder: StageRecorder,
    config,
    router_input_layers,
    full_layers: tuple[int, ...] = (),
) -> list[dict]:
    entries = []
    for index in range(len(config.layer_types)):
        capture = recorder.capture[index]
        entry: dict = {"layer": index, "layer_type": config.layer_types[index]}
        for key, stage in (
            ("attention_output", "attention_output"),
            ("moe_output", "moe_output"),
            ("layer_output", "layer_output"),
        ):
            if capture[key]:
                entry[stage] = sampled_rows(capture[key][0], HIDDEN_STRIDE)
        if capture["router_logits"]:
            entry["router_logits"] = bit_rows(capture["router_logits"][0])
        if capture["router_input"] and index in router_input_layers:
            entry["router_input"] = bit_rows(capture["router_input"][0])
        for key, stage, stride in (
            ("gdn_a_logit", "in_proj_a", A_LOG_STRIDE),
            ("gdn_b_logit", "in_proj_b", A_LOG_STRIDE),
            ("gdn_qkv_raw", "in_proj_qkv", CHANNEL_STRIDE),
            ("gdn_z", "in_proj_z", CHANNEL_STRIDE),
            ("gdn_norm_in", "norm_in", CHANNEL_STRIDE),
            ("gdn_out", "out_proj", CHANNEL_STRIDE),
        ):
            if capture[key]:
                if index in full_layers:
                    # Complete BF16 operands, so a test can feed the recorded
                    # upstream value into one production primitive at a time.
                    entry[stage] = bit_rows(capture[key][0])
                else:
                    entry[stage] = sampled_rows(capture[key][0], stride)
        if index in full_layers and capture["conv_mixed"]:
            entry["conv_mixed"] = bit_rows(capture["conv_mixed"][0])
        for key, stage in (
            ("layer_input", "layer_input"),
            ("attn_norm_in", "attention_norm_in"),
        ):
            if index in full_layers and capture[key]:
                # Input-side operands of the block, so the input norm and the
                # projections can be confronted to what upstream actually
                # consumed: the residual handed to the decoder layer, and the
                # post-`input_layernorm` activation the projections read.
                entry[stage] = bit_rows(capture[key][0])
        if capture["expert_ids"]:
            entry["routing"] = {
                "expert_ids": [
                    [int(value) for value in row]
                    for row in capture["expert_ids"][0].reshape(
                        -1, capture["expert_ids"][0].shape[-1]
                    )
                ],
                "weights": [
                    [float(value) for value in row]
                    for row in capture["expert_weights"][0].reshape(
                        -1, capture["expert_weights"][0].shape[-1]
                    )
                ],
            }
        for key, stage in (("attn_q_raw", "q_proj"), ("attn_k_raw", "k_proj"),
                           ("attn_v", "v_proj"), ("attn_out", "o_proj")):
            if capture[key]:
                entry[stage] = sampled_rows(capture[key][0], HIDDEN_STRIDE)
        einsums = capture["einsum"]
        states = capture["updated_state"]
        if einsums:
            # Inside recurrent_commit_torch each token issues exactly two
            # 3-D einsums ("bhvk,bhk->bhv"): the readout of the decayed state
            # and the y readout. Preview's einsums are 4-D entirely.
            causal = [
                (tensor, operands)
                for tensor, operands in einsums
                if tensor.dim() == 3
            ]
            tokens = len(causal) // 2
            if len(causal) != 2 * tokens:
                raise RuntimeError(
                    f"layer {index}: unexpected einsum count {len(causal)}"
                )
            if len(states) != tokens:
                raise RuntimeError(
                    f"layer {index}: {len(states)} updated states for {tokens} tokens"
                )
            if tokens:
                entry["per_token_stages"] = [
                    {
                        # decayed state fed to the readout, and the updated
                        # state written back by the delta rule.
                        "decayed": sample(
                            causal[2 * token][1][0], SSM_STATE_STRIDE
                        ),
                        "remembered": sample(causal[2 * token][0], TOKEN_STATE_STRIDE),
                        "y": sample(causal[2 * token + 1][0], TOKEN_STATE_STRIDE),
                        "state_after": sample(states[token], SSM_STATE_STRIDE),
                    }
                    for token in range(tokens)
                ]
        entries.append(entry)
    return entries


def validate_against_m114(fixture: dict, recorded: dict) -> list[str]:
    """Bit-compare everything this tool records that M11.4 also records."""
    problems: list[str] = []
    for pass_name in ("preview", "prefill"):
        reference = fixture[pass_name]["layers"]
        actual = recorded[pass_name]
        if len(reference) != len(actual):
            problems.append(f"{pass_name}: layer count {len(reference)} vs {len(actual)}")
            continue
        for layer, (ref, act) in enumerate(zip(reference, actual)):
            for stage in ("attention_output", "moe_output", "layer_output"):
                if stage not in act:
                    continue
                ref_rows = ref[stage]["rows"]
                act_rows = act[stage]["rows"]
                if len(ref_rows) != len(act_rows):
                    problems.append(f"{pass_name} L{layer:02d} {stage}: row count")
                    continue
                for row, (ref_row, act_row) in enumerate(zip(ref_rows, act_rows)):
                    # Both sides are strided at HIDDEN_STRIDE (M11.4 records
                    # `sample_values`, this tool records `rows` sampled with
                    # the same stride), so the comparison is direct.
                    expected = ref_row["sample_values"]
                    got = act_row
                    if len(expected) != len(got) or any(
                        e != g for e, g in zip(expected, got)
                    ):
                        problems.append(
                            f"{pass_name} L{layer:02d} {stage} row {row}: "
                            "bitwise mismatch vs M11.4 fixture"
                        )
            if "router_logits" not in act:
                problems.append(f"{pass_name} L{layer:02d}: missing router_logits")
                continue
            stride = fixture["strides"]["router"]

            def to_bits(values: list[float]) -> list[int]:
                return [
                    torch.tensor([value], dtype=torch.float64)
                    .to(torch.bfloat16)
                    .view(torch.uint16)
                    .item()
                    for value in values
                ]

            reference_bits = [
                to_bits(row["sample_values"])
                for row in ref["router_logits"]["rows"]
            ]
            actual_bits = [row[::stride] for row in act["router_logits"]["rows"]]
            if reference_bits != actual_bits:
                problems.append(f"{pass_name} L{layer:02d}: router logits differ")
    return problems


def main() -> int:
    global PER_TOKEN_STATE_LAYERS, PER_TOKEN_FULL_LAYERS

    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path,
                        help="pinned Clover release directory (not needed by --g2-plan-only)")
    parser.add_argument("--reference", type=Path,
                        help="M11.4 reference JSON (not needed by --g2-plan-only)")
    parser.add_argument("--out", type=Path,
                        help="output JSON (not needed by --g2-plan-only)")
    parser.add_argument("--threads", type=int, default=0,
                        help="intra-op threads for the main replay (0 = torch default)")
    parser.add_argument("--noise-threads", type=int, default=1)
    parser.add_argument("--noise-layers", type=int, default=8)
    parser.add_argument("--smoke-layers", type=int, default=0,
                        help="truncate the stack (plumbing check; skips validation)")
    parser.add_argument("--skip-validation", action="store_true")
    parser.add_argument("--g2-out", type=Path, default=None,
                        help="G2: also dump the complete stage tensors of the three "
                             "representative layers as raw little-endian binaries "
                             "plus a manifest (see tools/m11/g2_dump.py)")
    parser.add_argument("--g2-tokens", type=int, default=len(PROMPT_TOKEN_IDS),
                        help="G2: prompt length of the replay (real model dimensions; "
                             "ids are deterministic, cycle of the pinned prompt)")
    parser.add_argument("--g2-plan-only", action="store_true",
                        help="print the G2 layer/stage plan from a committed config "
                             "and exit without loading weights")
    parser.add_argument("--g2-plan-config", type=Path,
                        default=Path("docs/audits/fixtures/clover-config.json"))
    parser.add_argument("--per-token-layers", type=str, default="",
                        help="layers recorded with full BF16 stage operands and per-token "
                             "state samples (comma-separated indices; default: the "
                             f"module default {PER_TOKEN_FULL_LAYERS})")
    args = parser.parse_args()

    if args.per_token_layers:
        selected = tuple(sorted({int(part) for part in args.per_token_layers.split(",") if part.strip()}))
        PER_TOKEN_STATE_LAYERS = selected
        PER_TOKEN_FULL_LAYERS = selected

    if args.g2_plan_only:
        raw_config = json.loads(args.g2_plan_config.read_text(encoding="utf-8"))
        planned = choose_g2_layers(raw_config["layer_types"])
        print(plan_report(planned, args.g2_tokens))
        for role, index in sorted(planned.items()):
            print(f"  {role:15s} L{index:02d} ({raw_config['layer_types'][index]})")
        print("  stages: " + ", ".join(sorted(stage for _, stage in G2_STAGES)))
        return 0

    if args.g2_out is None and args.g2_tokens != len(PROMPT_TOKEN_IDS):
        print("--g2-tokens requires --g2-out", file=sys.stderr)
        return 2
    if args.checkpoint is None or args.reference is None or args.out is None:
        print("--checkpoint, --reference and --out are required "
              "(except with --g2-plan-only)", file=sys.stderr)
        return 2

    root = args.checkpoint.resolve()
    if not root.is_dir():
        print(f"checkpoint directory not found: {root}", file=sys.stderr)
        return 2
    for name, expected in (
        (SOURCE_FILE, SOURCE_SHA256),
        (CONFIG_FILE, CONFIG_SHA256),
        (INDEX_FILE, INDEX_SHA256),
    ):
        digest = sha256_file(root / name)
        if digest != expected:
            print(f"{name}: digest mismatch {digest}", file=sys.stderr)
            return 3

    staging = Path(tempfile.mkdtemp(prefix="claymore-issue57-stage-"))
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

        import upstream_clover.modeling_clover_moe as modeling
        from upstream_clover.configuration_clover_moe import CloverMoeConfig
        from safetensors import safe_open

        config = CloverMoeConfig.from_pretrained(str(root))
        weight_map = json.loads((root / INDEX_FILE).read_text())["weight_map"]

        torch.set_grad_enabled(False)
        if args.threads:
            torch.set_num_threads(args.threads)
        main_threads = torch.get_num_threads()

        torch.set_default_device("meta")
        model = modeling.CloverMoeModelLM(config)
        torch.set_default_device("cpu")
        model.eval()
        if args.smoke_layers:
            model.model.layers = torch.nn.ModuleList(
                list(model.model.layers)[: args.smoke_layers]
            )
            print(f"smoke run: {args.smoke_layers} layers", flush=True)

        with safe_open(str(root / weight_map["model.embed_tokens.weight"]),
                       framework="pt") as handle:
            model.model.embed_tokens.weight = torch.nn.Parameter(
                handle.get_tensor("model.embed_tokens.weight"), requires_grad=False
            )
        with safe_open(str(root / weight_map["model.norm.weight"]),
                       framework="pt") as handle:
            model.model.norm.weight = torch.nn.Parameter(
                handle.get_tensor("model.norm.weight"), requires_grad=False
            )
        if not args.smoke_layers:
            with safe_open(str(root / weight_map["lm_head.weight"]),
                           framework="pt") as handle:
                model.lm_head.weight = torch.nn.Parameter(
                    handle.get_tensor("lm_head.weight"), requires_grad=False
                )

        recorder = StageRecorder(config, PER_TOKEN_STATE_LAYERS)
        recorder.attach(model)
        recorder.install_causal_conv_probe(modeling)
        original_torch = modeling.torch
        modeling.torch = TorchProxy(original_torch, recorder)

        # Stage operands that are checkpoint tensors, not activations: recorded
        # straight from the pinned shards so a stage test needs no checkpoint.
        stage_parameters: dict[str, dict] = {}
        for layer_index in PER_TOKEN_FULL_LAYERS:
            for suffix in STAGE_PARAMETER_SUFFIXES:
                name = f"model.layers.{layer_index}.{suffix}"
                if name not in weight_map:
                    continue
                with safe_open(str(root / weight_map[name]), framework="pt") as handle:
                    tensor = handle.get_tensor(name)
                stage_parameters[name] = {
                    "shape": list(tensor.shape),
                    "bits": [
                        int(value)
                        for value in tensor.detach().view(torch.uint16).reshape(-1)
                    ]
                    if tensor.dtype is torch.bfloat16
                    else None,
                    "values": None
                    if tensor.dtype is torch.bfloat16
                    else [
                        float(value)
                        for value in tensor.detach().to(torch.float64).reshape(-1)
                    ],
                }

        prompt_ids = deterministic_prompt(PROMPT_TOKEN_IDS, args.g2_tokens)
        g2_layers = choose_g2_layers(config.layer_types)
        g2_dumper = (
            RawStageDumper(args.g2_out, g2_layers) if args.g2_out is not None else None
        )
        if g2_dumper is not None:
            print(plan_report(g2_layers, args.g2_tokens), flush=True)
            if args.g2_tokens != len(PROMPT_TOKEN_IDS):
                # The M11.4 fixture comparison is defined on the pinned 4-token
                # prompt; a longer G2 replay cannot be validated against it.
                print(
                    f"G2 replay prompt has {args.g2_tokens} tokens: "
                    "M11.4 fixture validation is skipped",
                    flush=True,
                )

        token_ids = torch.tensor([prompt_ids], dtype=torch.long)
        valid = torch.ones_like(token_ids, dtype=torch.bool)
        recorded: dict = {}

        with LayerSwap(model, root, weight_map):
            recorder.reset()
            model(
                input_ids=token_ids, attention_mask=valid, past_key_values=None,
                use_cache=True, preview=True,
            )
            recorded["preview"] = record_layers(recorder, config, ROUTER_INPUT_LAYERS)
            if g2_dumper is not None:
                g2_dumper.dump_pass("preview", recorder.capture)
            print("preview recorded", flush=True)

            recorder.reset()
            prefill = model(
                input_ids=token_ids, attention_mask=valid, past_key_values=None,
                use_cache=True, preview=False,
            )
            recorded["prefill"] = record_layers(
                recorder, config, ROUTER_INPUT_LAYERS, PER_TOKEN_FULL_LAYERS
            )
            if g2_dumper is not None:
                g2_dumper.dump_pass("prefill", recorder.capture)
            print("prefill recorded", flush=True)

            recorder.reset()
            model(
                input_ids=torch.tensor([[CONTINUATION_TOKEN_ID]], dtype=torch.long),
                attention_mask=torch.ones((1, len(prompt_ids) + 1),
                                          dtype=torch.bool),
                past_key_values=prefill.past_key_values,
                use_cache=True, preview=False,
            )
            recorded["continuation"] = record_layers(
                recorder, config, ROUTER_INPUT_LAYERS, PER_TOKEN_FULL_LAYERS
            )
            if g2_dumper is not None:
                g2_dumper.dump_pass("continuation", recorder.capture)
            print("continuation recorded", flush=True)

            torch.set_num_threads(args.noise_threads)
            recorder.reset()
            model(
                input_ids=token_ids, attention_mask=valid, past_key_values=None,
                use_cache=True, preview=False,
            )
            noise = record_layers(recorder, config, ())
            torch.set_num_threads(main_threads)
            noise = [
                {
                    key: value
                    for key, value in entry.items()
                    if key
                    in {
                        "layer", "layer_type", "router_logits", "attention_output",
                        "moe_output", "layer_output",
                        "per_token_stages" if entry["layer"] == 0 else "",
                    }
                }
                for entry in noise[: args.noise_layers]
            ]
            recorded["noise_floor"] = noise
            print("noise floor recorded", flush=True)

        modeling.torch = original_torch
        modeling.causal_conv_silu = recorder._causal_conv_original
        recorder.detach()

        validation_skipped = args.skip_validation or args.smoke_layers
        if args.g2_tokens != len(PROMPT_TOKEN_IDS) and not args.g2_out:
            validation_skipped = True
        if not validation_skipped and args.g2_tokens != len(PROMPT_TOKEN_IDS):
            print("G2 replay prompt differs from the pinned prompt: "
                  "M11.4 fixture validation skipped", flush=True)
            validation_skipped = True
        if not validation_skipped:
            fixture = json.loads(args.reference.read_text())
            problems = validate_against_m114(fixture, recorded)
            if problems:
                for problem in problems[:20]:
                    print(f"STREAMING REPLAY MISMATCH: {problem}", file=sys.stderr)
                print(f"streaming replay not faithful: {len(problems)} mismatches",
                      file=sys.stderr)
                return 4

        out = {
            "source_revision": SOURCE_REVISION,
            "source_sha256": SOURCE_SHA256,
            "config_sha256": sha256_file(root / CONFIG_FILE),
            "index_sha256": sha256_file(root / INDEX_FILE),
            "torch_version": torch.__version__,
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "cuda_used": torch.cuda.is_initialized(),
            "main_threads": main_threads,
            "noise_threads": args.noise_threads,
            "prompt_token_ids": prompt_ids,
            "pinned_prompt_token_ids": PROMPT_TOKEN_IDS,
            "continuation_token_id": CONTINUATION_TOKEN_ID,
            "per_token_state_layers": list(PER_TOKEN_STATE_LAYERS),
            "per_token_full_layers": list(PER_TOKEN_FULL_LAYERS),
            "stage_parameters": stage_parameters,
            "router_input_layers": list(ROUTER_INPUT_LAYERS),
            "strides": {
                "hidden": HIDDEN_STRIDE,
                "channel": CHANNEL_STRIDE,
                "in_proj_gate": A_LOG_STRIDE,
                "ssm_state": SSM_STATE_STRIDE,
                "token_state": TOKEN_STATE_STRIDE,
            },
            "smoke_layers": args.smoke_layers,
            "g2_layers": {role: index for role, index in g2_layers.items()},
            "g2_tokens": args.g2_tokens,
            **recorded,
        }
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(
            json.dumps(out, sort_keys=True, separators=(",", ":")) + "\n",
            encoding="utf-8",
        )
        if g2_dumper is not None:
            manifest = g2_dumper.manifest()
            manifest.update(
                {
                    "source_revision": SOURCE_REVISION,
                    "source_sha256": SOURCE_SHA256,
                    "config_sha256": sha256_file(root / CONFIG_FILE),
                    "index_sha256": sha256_file(root / INDEX_FILE),
                    "torch_version": torch.__version__,
                    "python_version": platform.python_version(),
                    "platform": platform.platform(),
                    "cuda_used": torch.cuda.is_initialized(),
                    "main_threads": main_threads,
                    "prompt_token_ids": prompt_ids,
                    "pinned_prompt_token_ids": PROMPT_TOKEN_IDS,
                    "continuation_token_id": CONTINUATION_TOKEN_ID,
                    "hidden_size": int(config.hidden_size),
                    "num_hidden_layers": int(config.num_hidden_layers),
                    "num_experts": int(config.num_experts),
                    "g2_tokens": args.g2_tokens,
                }
            )
            write_manifest(args.g2_out / "manifest.json", manifest)
            print(
                f"wrote G2 dump {args.g2_out} ({len(manifest['files'])} files, "
                f"{manifest['total_bytes']} bytes)",
                flush=True,
            )

        print(
            f"wrote {args.out} ({args.out.stat().st_size} bytes) "
            f"cuda_used={out['cuda_used']} main_threads={main_threads} "
            f"noise_threads={args.noise_threads}",
            flush=True,
        )
        return 0
    finally:
        shutil.rmtree(staging, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
