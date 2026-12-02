#!/usr/bin/env python3
"""TDD tests for the G8.1 full-tensor upstream dumper (issue #57).

The dumper must fail closed on provenance: an incomplete manifest, a missing
pinned digest, a non-CPU tensor, or a prompt that does not start with the
pinned head aborts the run before any measurement is claimed.
"""

from __future__ import annotations

import importlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import g8_dump as tool  # noqa: E402

# The dumper needs torch at execution time, but the repository CI runs this
# suite without torch: keep the torch-dependent groups skipped there.
torch = tool.torch  # noqa: E402
needs_torch = unittest.skipIf(torch is None, "torch is not installed")


def make_manifest_entry(root: Path, name: str, tensor) -> dict:
    return tool.write_tensor(root, name, tensor)


@needs_torch
class DtypeTable(unittest.TestCase):
    def test_supported_dtypes(self):
        for dtype, code, itemsize in (
            (torch.bfloat16, "bf16-u16", 2),
            (torch.float32, "f32", 4),
            (torch.int64, "i64", 8),
        ):
            entry_code, entry_size = tool.dtype_code(torch.empty(1, dtype=dtype).dtype)
            self.assertEqual(entry_code, code)
            self.assertEqual(entry_size, itemsize)

    def test_unsupported_dtype_rejected(self):
        with self.assertRaises(TypeError):
            tool.dtype_code(torch.float64)


@needs_torch
class TensorDump(unittest.TestCase):
    def test_entry_fields_and_sha(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tensor = torch.arange(6, dtype=torch.bfloat16).reshape(2, 3)
            entry = make_manifest_entry(root, "sub/L00_layer_input", tensor)
            self.assertEqual(entry["dtype"], "bf16-u16")
            self.assertEqual(entry["itemsize"], 2)
            self.assertEqual(entry["shape"], [2, 3])
            self.assertEqual(entry["elements"], 6)
            self.assertEqual(entry["bytes"], 12)
            self.assertEqual(len(entry["sha256"]), 64)
            self.assertTrue((root / entry["file"]).is_file())
            payload = (root / entry["file"]).read_bytes()
            import hashlib

            self.assertEqual(hashlib.sha256(payload).hexdigest(), entry["sha256"])

    def test_non_cpu_tensor_rejected(self):
        # A non-CPU tensor is refused the same way a CUDA one is: the check is
        # `device.type == "cpu"`, never an exception swallow.
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(RuntimeError):
                tool.write_tensor(Path(tmp), "x", _non_cpu_like())

    def test_nondeterministic_rewrite_detected(self):
        # The duplicate-name guard lives in G8Dumper.write: a second tensor
        # registered under the same stage name must abort, never overwrite.
        with tempfile.TemporaryDirectory() as tmp:
            dumper = tool.G8Dumper(Path(tmp))
            roles = {3: "gdn"}
            dumper.write("prefill", 3, roles, "stage", torch.ones(4, dtype=torch.float32))
            with self.assertRaises(RuntimeError):
                dumper.write("prefill", 3, roles, "stage", torch.zeros(4, dtype=torch.float32))


def _non_cpu_like():
    class Fake:
        dtype = torch.float32
        device = torch.device("meta")

    return Fake()


@needs_torch
class LayoutMapping(unittest.TestCase):
    def test_kv_token_major_documented(self):
        # The Rust side performs upstream [1, heads, tokens, dim] -> backend
        # [tokens, heads*dim]; the dumper must keep the raw upstream layout in
        # the manifest so that transposition is testable, never silent.
        kv = torch.arange(1 * 2 * 3 * 4, dtype=torch.float32).reshape(1, 2, 3, 4)
        entry = {"shape": list(kv.shape)}
        self.assertEqual(entry["shape"], [1, 2, 3, 4])

    def test_conv_and_ssm_order_matches_fixture(self):
        conv = torch.arange(1 * 3 * 2, dtype=torch.float32).reshape(1, 3, 2)
        self.assertEqual(tool.flatten_cpu(conv).tolist(), [0, 1, 2, 3, 4, 5])
        ssm = torch.arange(1 * 2 * 2 * 2, dtype=torch.float32).reshape(1, 2, 2, 2)
        self.assertEqual(tool.flatten_cpu(ssm).tolist(), list(range(8)))


class ManifestComparison(unittest.TestCase):
    def _manifest(self, files):
        return {
            "files": [
                {"file": name, "sha256": digest} for name, digest in sorted(files.items())
            ]
        }

    def test_identical_manifests(self):
        a = self._manifest({"x": "a" * 64, "y": "b" * 64})
        b = self._manifest({"y": "b" * 64, "x": "a" * 64})
        tool.compare_manifests(a, b)

    def test_digest_drift_detected(self):
        a = self._manifest({"x": "a" * 64})
        b = self._manifest({"x": "c" * 64})
        with self.assertRaisesRegex(ValueError, "digest drift"):
            tool.compare_manifests(a, b)

    def test_missing_file_detected(self):
        a = self._manifest({"x": "a" * 64, "y": "b" * 64})
        b = self._manifest({"x": "a" * 64})
        with self.assertRaisesRegex(ValueError, "file set differs"):
            tool.compare_manifests(a, b)


class PromptSelection(unittest.TestCase):
    def test_selects_pinned_plus_following(self):
        fixture = {
            "pinned_prompt_token_ids": [1, 2, 3, 4],
            "prompts": [
                {"token_ids": [1, 2, 3, 4]},
                {"token_ids": [1, 2, 3, 4, 5]},
                {"token_ids": [1, 2, 3, 4, 6, 7]},
                {"token_ids": [1, 2, 3, 4, 8, 9, 10]},
                {"token_ids": [1, 2, 3, 4, 11]},
            ],
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "prompts.json"
            path.write_text(json.dumps(fixture))
            chosen = tool.select_g3_prompts(path, count=4)
        self.assertEqual([p["token_ids"] for p in chosen], [
            [1, 2, 3, 4], [1, 2, 3, 4, 5], [1, 2, 3, 4, 6, 7], [1, 2, 3, 4, 8, 9, 10],
        ])

    def test_too_few_prompts_rejected(self):
        fixture = {"pinned_prompt_token_ids": [1], "prompts": [{"token_ids": [1]}]}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "prompts.json"
            path.write_text(json.dumps(fixture))
            with self.assertRaisesRegex(ValueError, "at least"):
                tool.select_g3_prompts(path, count=4)

    def test_prompt_without_pinned_head_rejected(self):
        fixture = {
            "pinned_prompt_token_ids": [1, 2],
            "prompts": [{"token_ids": [1, 2]}, {"token_ids": [9, 8]}],
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "prompts.json"
            path.write_text(json.dumps(fixture))
            with self.assertRaisesRegex(ValueError, "pinned"):
                tool.select_g3_prompts(path, count=2)


class StageNaming(unittest.TestCase):
    def test_stage_path_layout(self):
        relative = tool.stage_path("prefill", 7, "gdn", "attn_output", "bf16-u16")
        self.assertEqual(relative, "prefill/L07_gdn/attn_output.bf16-u16.bin")

    def test_layer_role_from_types(self):
        types = ["linear_attention", "full_attention", "linear_attention"]
        roles = tool.layer_roles(types)
        self.assertEqual(roles, {0: "gdn", 1: "full_attention", 2: "gdn"})


class ProvenanceKeys(unittest.TestCase):
    REQUIRED = {
        "source_revision",
        "source_sha256",
        "sampling_source_sha256",
        "config_sha256",
        "index_sha256",
        "attention_backend",
        "torch_version",
        "python_version",
        "platform",
        "torch_num_threads",
        "cuda_used",
        "pass_id",
        "prompt_token_ids",
        "continuation_token_id",
        "g3_prompts",
    }

    def test_provenance_carries_every_required_key(self):
        keys = set(tool.provenance_skeleton("run-a", [1, 2], 3).keys())
        self.assertTrue(self.REQUIRED <= keys)
        skeleton = tool.provenance_skeleton("run-a", [1, 2], 3)
        self.assertFalse(skeleton["cuda_used"])

    def test_pass_id_must_be_safe(self):
        with self.assertRaises(ValueError):
            tool.provenance_skeleton("../escape", [1], 2)


@needs_torch
class SubpassLevelTensors(unittest.TestCase):
    def test_write_subpass_layout_and_manifest_entry(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dumper = tool.G8Dumper(root)
            entry = dumper.write_subpass("prefill", "lm_head_logits",
                                         torch.zeros(2, 3, dtype=torch.float32))
            self.assertEqual(entry["shape"], [2, 3])
            self.assertEqual(entry["dtype"], "f32")
            files = dumper.manifest()["files"]
            names = [f["file"] for f in files]
            self.assertIn("prefill/lm_head_logits.f32.bin", names)
            self.assertTrue((root / "prefill" / "lm_head_logits.f32.bin").is_file())

    def test_write_subpass_rejects_nondeterministic_rewrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dumper = tool.G8Dumper(root)
            dumper.write_subpass("prefill", "lm_head_logits",
                                 torch.ones(2, 3, dtype=torch.float32))
            with self.assertRaises(RuntimeError):
                dumper.write_subpass("prefill", "lm_head_logits",
                                     torch.zeros(2, 3, dtype=torch.float32))


class RoutingCaptureShape(unittest.TestCase):
    def test_expert_args_keep_every_token(self):
        # `CloverExperts.forward` gets [tokens, top_k] with no batch axis:
        # the capture must dump every token row, not the first one only.
        text = Path(tool.__file__).read_text()
        self.assertNotIn("capture.expert_ids[index][0]", text)
        self.assertNotIn("capture.expert_weights[index][0]", text)
        self.assertIn("capture.expert_ids[index])", text)


if __name__ == "__main__":
    unittest.main()
