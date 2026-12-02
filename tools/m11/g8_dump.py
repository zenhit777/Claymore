#!/usr/bin/env python3
"""Issue #57 G8.1: full upstream tensor dump for the G8 fidelity experiment.

Dumps *complete* tensors (not strided probes) for every one of the 40 decoder
layers, for every sub-pass, for one identified upstream pass run:

* layer input and layer output;
* the exact operand handed to the attention/GDN block (post ``input_layernorm``);
* attention/GDN branch output and MoE output;
* router gate logits (raw, pre-coreset) and the effective routed expert ids
  and weights captured from ``CloverExperts.forward`` (never re-derived here:
  upstream's own decision is the record);
* GDN ``conv_state`` and ``ssm_state`` prior and post, full-attention KV prior
  and post, in the raw upstream layouts.

Two independent invocations (``--pass-id run-a`` / ``run-b``) must produce
byte-identical payloads: ``compare_manifests`` is the two-pass reproducibility
gate and aborts with a non-zero status on any digest drift.

Tensors are written as raw little-endian samples next to a manifest recording
dtype, shape, element count, byte count and SHA-256 per file, so the Rust side
never guesses a layout and any regeneration is detectable. Full dumps stay
outside git; only manifests and compact reports are committed.

CPU only: every tensor is asserted ``device.type == "cpu"``, CUDA is never
initialised, queried or required, and the observation is recorded.

Upstream layout note for the Rust harness: KV tensors are dumped in the raw
upstream ``[1, heads, tokens, head_dim]`` layout; the Claymore backend stores
``[tokens, heads*head_dim]``, and that transposition is owned by the Rust
harness, never hidden here.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import re
import shutil
import sys
import tempfile
from pathlib import Path

try:
    import torch
except ImportError:  # CI: the tools unit tests run without torch installed.
    torch = None

SOURCE_REVISION = "4b0402b65e523d0183a14c431955438714cb16ff"
SOURCE_FILE = "modeling_clover_moe.py"
SAMPLING_FILE = "sampling_clover_moe.py"

PROMPT_TOKEN_IDS = [151_644, 872, 198, 9_707]
CONTINUATION_TOKEN_ID = 9_707

_DTYPE_CODES: "dict[torch.dtype, tuple[str, int]]" = {} if torch is None else {
    torch.bfloat16: ("bf16-u16", 2),
    torch.float32: ("f32", 4),
    torch.int64: ("i64", 8),
    torch.bool: ("bool-u8", 1),
}

_SAFE_PASS_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,31}$")


def dtype_code(dtype: torch.dtype) -> tuple[str, int]:
    code = _DTYPE_CODES.get(dtype)
    if code is None:
        raise TypeError(f"unsupported dtype {dtype}")
    return code


def flatten_cpu(values: torch.Tensor):
    return values.detach().cpu().contiguous().reshape(-1)


def stage_path(subpass: str, layer: int, role: str, stage: str, code: str) -> str:
    return f"{subpass}/L{layer:02d}_{role}/{stage}.{code}.bin"


def layer_roles(layer_types) -> dict[int, str]:
    return {
        index: "gdn" if kind == "linear_attention" else "full_attention"
        for index, kind in enumerate(layer_types)
    }


class G8Dumper:
    """Writes complete stage tensors of one pass, one file per stage."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.files: dict[str, dict] = {}

    def write(self, subpass: str, layer: int, roles: dict[int, str], stage: str,
              tensor: torch.Tensor) -> dict:
        role = roles[layer]
        code, _ = dtype_code(tensor.dtype)
        relative = stage_path(subpass, layer, role, stage, code)
        if relative in self.files and self.files[relative]["sha256"] != tensor_sha256(tensor):
            raise RuntimeError(f"stage {relative}: nondeterministic rewrite")
        entry = write_tensor(self.root, relative.rsplit(".", 2)[0], tensor)
        self.files[relative] = entry
        return entry

    def write_subpass(self, subpass: str, stage: str, tensor: torch.Tensor) -> dict:
        """Write a sub-pass-level tensor (no layer axis), e.g. LM-head logits."""
        code, _ = dtype_code(tensor.dtype)
        relative = f"{subpass}/{stage}.{code}.bin"
        if relative in self.files and self.files[relative]["sha256"] != tensor_sha256(tensor):
            raise RuntimeError(f"stage {relative}: nondeterministic rewrite")
        entry = write_tensor(self.root, relative.rsplit(".", 2)[0], tensor)
        self.files[relative] = entry
        return entry

    def manifest(self) -> dict:
        return {
            "reference_kind": "authentic_upstream_cpu_full_dump",
            "files": [self.files[key] for key in sorted(self.files)],
            "total_bytes": sum(entry["bytes"] for entry in self.files.values()),
        }


def _payload(tensor: torch.Tensor) -> tuple[bytes, str, int]:
    if tensor.device.type != "cpu":
        raise RuntimeError("refused to dump a non-CPU tensor")
    code, itemsize = dtype_code(tensor.dtype)
    flat = flatten_cpu(tensor)
    if tensor.dtype is torch.bfloat16:
        payload = flat.view(torch.uint16).numpy().tobytes(order="C")
    elif tensor.dtype is torch.bool:
        payload = flat.to(torch.uint8).numpy().tobytes(order="C")
    else:
        payload = flat.numpy().tobytes(order="C")
    if len(payload) != flat.numel() * itemsize:
        raise RuntimeError("payload size drift")
    return payload, code, itemsize


def tensor_sha256(tensor: torch.Tensor) -> str:
    payload, _, _ = _payload(tensor)
    return hashlib.sha256(payload).hexdigest()


def write_tensor(root: Path, name: str, tensor: torch.Tensor) -> dict:
    """Write one tensor as raw little-endian bytes under `name`.<code>.bin.

    Returns the manifest entry. Refuses any tensor that is not on the CPU.
    """
    payload, code, itemsize = _payload(tensor)
    relative = f"{name}.{code}.bin"
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    return {
        "file": relative,
        "dtype": code,
        "itemsize": itemsize,
        "shape": [int(size) for size in tensor.shape],
        "elements": int(tensor.numel()),
        "bytes": len(payload),
        "sha256": hashlib.sha256(payload).hexdigest(),
    }


def compare_manifests(first: dict, second: dict) -> None:
    """Two-pass reproducibility gate: identical file set, identical digests."""
    left = {entry["file"]: entry["sha256"] for entry in first["files"]}
    right = {entry["file"]: entry["sha256"] for entry in second["files"]}
    if left.keys() != right.keys():
        only_left = sorted(set(left) - set(right))[:3]
        only_right = sorted(set(right) - set(left))[:3]
        raise ValueError(
            "file set differs between passes: "
            f"only in first={only_left} only in second={only_right}"
        )
    drift = [name for name in sorted(left) if left[name] != right[name]]
    if drift:
        raise ValueError(f"digest drift between passes on {len(drift)} files, first={drift[:3]}")


def select_g3_prompts(path: Path, count: int) -> list[dict]:
    """Pinned-prompt-first selection of at least `count` G3 prompts.

    Fail closed: too few prompts, or a prompt that does not start with the
    pinned head, aborts — the G3 prompt set is a fixed contract, not a sample.
    """
    fixture = json.loads(Path(path).read_text(encoding="utf-8"))
    head = fixture["pinned_prompt_token_ids"]
    prompts = fixture["prompts"]
    if len(prompts) < count:
        raise ValueError(f"prompt set carries {len(prompts)} prompts, at least {count} required")
    chosen = prompts[:count]
    for index, prompt in enumerate(chosen):
        ids = prompt["token_ids"]
        if ids[: len(head)] != head:
            raise ValueError(f"prompt {index} does not start with the pinned prompt")
    return chosen


def provenance_skeleton(pass_id: str, prompt_token_ids: list[int],
                        continuation_token_id: int) -> dict:
    if not _SAFE_PASS_ID.match(pass_id):
        raise ValueError(f"unsafe pass id {pass_id!r}")
    return {
        "pass_id": pass_id,
        "prompt_token_ids": list(prompt_token_ids),
        "continuation_token_id": continuation_token_id,
        "g3_prompts": [],
        "source_revision": SOURCE_REVISION,
        "source_sha256": "",
        "sampling_source_sha256": "",
        "config_sha256": "",
        "index_sha256": "",
        "attention_backend": "",
        "torch_version": torch.__version__ if torch else None,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "torch_num_threads": torch.get_num_threads() if torch else None,
        "cuda_used": torch.cuda.is_initialized() if torch else None,
    }


class LayerCapture:
    """Per-layer stage and state capture for one forward pass.

    Routing ids/weights are recorded from the arguments of
    ``CloverExperts.forward`` itself: the dump records the upstream decision,
    it never re-derives it.
    """

    def __init__(self, model, config) -> None:
        self.config = config
        self.reset()
        self.handles = []
        for index, layer in enumerate(model.model.layers):
            self.handles.append(layer.register_forward_pre_hook(self._pre_hook(index)))
            self.handles.append(layer.register_forward_hook(self._layer_hook(index)))
            attention = layer.linear_attn if hasattr(layer, "linear_attn") else layer.self_attn
            self.handles.append(attention.register_forward_pre_hook(self._block_pre_hook(index)))
            self.handles.append(attention.register_forward_hook(self._block_hook(index)))
            self.handles.append(layer.mlp.register_forward_hook(self._moe_hook(index)))
            self.handles.append(
                layer.mlp.gate.register_forward_hook(self._router_hook(index))
            )
        from upstream_clover.modeling_clover_moe import CloverExperts

        self._original_experts_forward = CloverExperts.forward

        def record_forward(module, x, ids, weights):
            self.expert_ids[index_of(module)] = ids.detach()
            self.expert_weights[index_of(module)] = weights.detach()
            return self._original_experts_forward(module, x, ids, weights)

        self._experts_by_module = {
            id(layer.mlp.experts): index for index, layer in enumerate(model.model.layers)
        }

        def index_of(module):
            return self._experts_by_module[id(module)]

        CloverExperts.forward = record_forward

    def reset(self) -> None:
        self.inputs: dict[int, torch.Tensor] = {}
        self.layer_outputs: dict[int, torch.Tensor] = {}
        self.norm_in: dict[int, torch.Tensor] = {}
        self.attention_outputs: dict[int, torch.Tensor] = {}
        self.state_prior: dict[int, dict] = {}
        self.state_post: dict[int, dict] = {}
        self.moe_outputs: dict[int, torch.Tensor] = {}
        self.router_logits: dict[int, torch.Tensor] = {}
        self.expert_ids: dict[int, torch.Tensor] = {}
        self.expert_weights: dict[int, torch.Tensor] = {}

    def remove(self) -> None:
        for handle in self.handles:
            handle.remove()
        self.handles = []
        from upstream_clover.modeling_clover_moe import CloverExperts

        CloverExperts.forward = self._original_experts_forward

    def _pre_hook(self, index):
        def hook(_module, args):
            self.inputs[index] = args[0].detach().clone()

        return hook

    def _layer_hook(self, index):
        def hook(_module, _args, output):
            self.layer_outputs[index] = output[0].detach().clone()

        return hook

    def _block_pre_hook(self, index):
        def hook(_module, args):
            self.norm_in[index] = args[0].detach().clone()
            cache = args[1]
            self.state_prior[index] = (
                None if cache is None
                else {key: values.detach().clone() for key, values in cache.items()}
            )

        return hook

    def _block_hook(self, index):
        def hook(_module, _args, output):
            values, next_state = output
            self.attention_outputs[index] = values.detach().clone()
            self.state_post[index] = (
                None if next_state is None
                else {key: tensor.detach().clone() for key, tensor in next_state.items()}
            )

        return hook

    def _moe_hook(self, index):
        def hook(_module, _args, output):
            self.moe_outputs[index] = output.detach().clone()

        return hook

    def _router_hook(self, index):
        def hook(_module, _args, output):
            self.router_logits[index] = output.detach().clone()

        return hook


def _dump_states(dumper: G8Dumper, subpass: str, capture: LayerCapture,
                 roles: dict[int, str], layer_types) -> None:
    for index in sorted(capture.state_post):
        is_gdn = layer_types[index] == "linear_attention"
        for tag, states in (("prior", capture.state_prior[index]),
                            ("post", capture.state_post[index])):
            if states is None:
                continue
            if is_gdn:
                dumper.write(subpass, index, roles, f"conv_state_{tag}", states["conv"])
                dumper.write(subpass, index, roles, f"ssm_state_{tag}", states["ssm"])
            else:
                dumper.write(subpass, index, roles, f"kv_key_{tag}", states["key"])
                dumper.write(subpass, index, roles, f"kv_value_{tag}", states["value"])


def _dump_layers(dumper: G8Dumper, subpass: str, capture: LayerCapture,
                 roles: dict[int, str]) -> None:
    for index in sorted(capture.layer_outputs):
        dumper.write(subpass, index, roles, "layer_input", capture.inputs[index])
        dumper.write(subpass, index, roles, "attention_norm_in", capture.norm_in[index])
        dumper.write(subpass, index, roles, "attention_output",
                     capture.attention_outputs[index])
        dumper.write(subpass, index, roles, "moe_output", capture.moe_outputs[index])
        dumper.write(subpass, index, roles, "layer_output", capture.layer_outputs[index])
        dumper.write(subpass, index, roles, "router_logits", capture.router_logits[index])
        # `CloverExperts.forward` receives ids/weights already flattened to
        # [tokens, top_k] (no batch axis), unlike the activation captures.
        dumper.write(subpass, index, roles, "routing_expert_ids",
                     capture.expert_ids[index])
        dumper.write(subpass, index, roles, "routing_expert_weights",
                     capture.expert_weights[index])
    _dump_states(dumper, subpass, capture, roles, capture.config.layer_types)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path, help="pass output directory")
    parser.add_argument("--pass-id", required=True)
    parser.add_argument("--g3-prompts", type=Path,
                        help="G3 prompt fixture; when given, also dumps causal "
                             "prefill for the selected extra prompts (G8.5)")
    parser.add_argument("--g3-count", type=int, default=4)
    parser.add_argument("--tiny-smoke", action="store_true",
                        help="mechanism check only: synthesize the 2-layer tiny "
                             "checkpoint, run the full capture/patch pipeline, and "
                             "write the dump into --out. Never produces authentic "
                             "measurements; provenance records it as a smoke run.")
    args = parser.parse_args()

    root = args.checkpoint.resolve()
    if not args.tiny_smoke and not root.is_dir():
        print(f"checkpoint directory not found: {root}", file=sys.stderr)
        return 2

    source = root / SOURCE_FILE
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    sampling_digest = hashlib.sha256((root / SAMPLING_FILE).read_bytes()).hexdigest()
    manifest_digests = json.loads((Path(__file__).resolve().parent / "g8_pinned_digests.json")
                                  .read_text(encoding="utf-8"))
    if digest != manifest_digests["modeling_clover_moe.py"]:
        print(f"upstream modeling source digest mismatch: {digest}", file=sys.stderr)
        return 3
    if sampling_digest != manifest_digests["sampling_clover_moe.py"]:
        print(f"upstream sampling source digest mismatch: {sampling_digest}", file=sys.stderr)
        return 3

    staging = Path(tempfile.mkdtemp(prefix="claymore-g8-upstream-"))
    capture = None
    try:
        package = staging / "upstream_clover"
        package.mkdir()
        for name in ("configuration_clover_moe.py", SOURCE_FILE, SAMPLING_FILE):
            shutil.copy2(root / name, package / name)
        (package / "__init__.py").write_text("", encoding="utf-8")
        sys.path.insert(0, str(staging))

        from upstream_clover.configuration_clover_moe import CloverMoeConfig
        from upstream_clover.modeling_clover_moe import CloverMoeModelLM

        config = CloverMoeConfig.from_pretrained(str(root))
        if config.attention_backend != "sdpa":
            print(f"upstream attention backend is {config.attention_backend}, not sdpa",
                  file=sys.stderr)
            return 4

        if args.tiny_smoke:
            # Mechanism smoke: architecture-shaped tiny random-weight model,
            # same code paths, no checkpoint payload.
            config.num_hidden_layers = 2
            config.layer_types = ["linear_attention", "full_attention"]
            config.hidden_size = 16
            config.num_experts = 4
            config.num_experts_per_tok = 2
            config.moe_intermediate_size = 8
            config.shared_expert_intermediate_size = 8
            config.linear_num_key_heads = 2
            config.linear_key_head_dim = 8
            config.linear_num_value_heads = 4
            config.linear_value_head_dim = 8
            config.num_attention_heads = 2
            config.num_key_value_heads = 1
            config.head_dim = 16
            config.block_size = 4
            print("tiny smoke run: random weights, mechanism check only", flush=True)
            model = CloverMoeModelLM(config)
        else:
            print(f"loading upstream model on CPU (bfloat16) from {root} "
                  f"[cuda_initialized_before_load={torch.cuda.is_initialized()}]", flush=True)
            model = CloverMoeModelLM.from_pretrained(
                str(root), config=config, dtype=torch.bfloat16,
                low_cpu_mem_usage=True, local_files_only=True,
            )
        model.eval()
        model.to("cpu")
        print("model loaded", flush=True)

        capture = LayerCapture(model, config)
        roles = layer_roles(config.layer_types)
        dumper = G8Dumper(args.out)
        token_ids = torch.tensor([PROMPT_TOKEN_IDS], dtype=torch.long)
        valid = torch.ones_like(token_ids, dtype=torch.bool)

        with torch.inference_mode():
            preview = model(input_ids=token_ids, attention_mask=valid, past_key_values=None,
                            use_cache=True, preview=True)
        _dump_layers(dumper, "preview", capture, roles)
        dumper.write_subpass("preview", "lm_head_logits", preview.logits[0])
        capture.reset()

        with torch.inference_mode():
            prefill = model(input_ids=token_ids, attention_mask=valid,
                            past_key_values=None, use_cache=True, preview=False)
        _dump_layers(dumper, "prefill", capture, roles)
        dumper.write_subpass("prefill", "lm_head_logits", prefill.logits[0])
        capture.reset()

        with torch.inference_mode():
            continuation = model(
                input_ids=torch.tensor([[CONTINUATION_TOKEN_ID]], dtype=torch.long),
                attention_mask=torch.ones((1, len(PROMPT_TOKEN_IDS) + 1), dtype=torch.bool),
                past_key_values=prefill.past_key_values, use_cache=True, preview=False)
        _dump_layers(dumper, "continuation", capture, roles)
        dumper.write_subpass("continuation", "lm_head_logits", continuation.logits[0])
        capture.reset()

        g3_prompts: list[dict] = []
        if args.g3_prompts is not None:
            for prompt in select_g3_prompts(args.g3_prompts, args.g3_count)[1:]:
                ids = torch.tensor([prompt["token_ids"]], dtype=torch.long)
                mask = torch.ones_like(ids, dtype=torch.bool)
                with torch.inference_mode():
                    g3_out = model(input_ids=ids, attention_mask=mask, past_key_values=None,
                                   use_cache=True, preview=False)
                subpass = f"g3_p{prompt['token_ids'].__len__()}"
                _dump_layers(dumper, subpass, capture, roles)
                dumper.write_subpass(subpass, "lm_head_logits", g3_out.logits[0])
                capture.reset()
                g3_prompts.append({"token_ids": prompt["token_ids"], "subpass": subpass})

        manifest = dumper.manifest()
        provenance = provenance_skeleton(args.pass_id, PROMPT_TOKEN_IDS, CONTINUATION_TOKEN_ID)
        provenance.update({
            "source_sha256": digest,
            "sampling_source_sha256": sampling_digest,
            "config_sha256": hashlib.sha256((root / "config.json").read_bytes()).hexdigest(),
            "index_sha256": hashlib.sha256(
                (root / "model.safetensors.index.json").read_bytes()).hexdigest(),
            "attention_backend": config.attention_backend,
            "cuda_used": torch.cuda.is_initialized(),
            "g3_prompts": g3_prompts,
            "tiny_smoke": bool(args.tiny_smoke),
        })
        manifest["provenance"] = provenance
        out_manifest = args.out.with_suffix("").with_name(args.pass_id + ".manifest.json")
        out_manifest.parent.mkdir(parents=True, exist_ok=True)
        out_manifest.write_text(json.dumps(manifest, sort_keys=True, separators=(",", ":")) + "\n",
                                encoding="utf-8")
        print(f"wrote {args.out} ({manifest['total_bytes']} bytes, "
              f"{len(manifest['files'])} files); manifest {out_manifest}", flush=True)
        return 0
    finally:
        if capture is not None:
            capture.remove()
        shutil.rmtree(staging, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
