#!/usr/bin/env python3
"""Issue #57 G3: emit the fixed prompt set used by the noise-floor campaign.

G3 must answer "how much of the observed routing divergence is unavoidable
noise?". The answer is only meaningful if the *input variation is controlled*:
the same prompts on every machine, on every re-run, with no tokenizer call and
no RNG in the loop.

The set is derived from committed, pinned material only:

  * the pinned M11.4 prompt ids and continuation id of
    `tools/m11/gen_issue57_stage_reference.py` (prompt 0 is exactly that prompt,
    so the envelope contains the already-audited case),
  * the pinned tokenizer fixture (`docs/audits/fixtures/clover-tokenizer-fixtures.json`)
    for the in-vocabulary range, so every id used is a real vocabulary id,
  * a documented, seeded LCG (constants below) for the remaining ids: the ids
    are not semantically meaningful — for a noise-floor study what matters is
    that they are fixed, in-vocabulary, distinct across variants, and that no
    host can accidentally re-seed them.

Emitted fixture: `docs/audits/fixtures/issue57-g3-prompts.json`. The Rust
harness (`crates/claymore-model-clover/tests/issue_57_g3_noise_floor.rs`) reads
it verbatim; nothing here touches a device, CUDA or VRAM.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

PROMPT_TOKEN_IDS = [151_644, 872, 198, 9_707]
CONTINUATION_TOKEN_ID = 9_707

# Documented generator constants. Changing any of them changes every prompt and
# therefore invalidates the committed envelope: the fixture records the digest.
LCG_MULTIPLIER = 63_641_362_238_467_930_051
LCG_INCREMENT = 1_442_695_040_888_963_407
LCG_MODULUS = 1 << 64
LCG_SEED = 0x5C10_5E11_5E11_5E11

# G3 lengths: the pinned 4-token prompt first, then growing contexts, then two
# block-aligned contexts around the model's block_size (32) so block reduction
# boundaries are exercised on both sides.
PROMPT_LENGTHS = (4, 8, 16, 31, 32, 33, 64, 128)


def lcg_ids(count: int, low: int, high: int) -> list[int]:
    """`count` deterministic ids in [low, high) from the documented LCG."""
    if high <= low:
        raise ValueError("empty id range")
    state = LCG_SEED
    out: list[int] = []
    span = high - low
    for _ in range(count):
        state = (LCG_MULTIPLIER * state + LCG_INCREMENT) % LCG_MODULUS
        out.append(low + state % span)
    return out


def build_prompts(vocab_low: int, vocab_high: int) -> list[dict]:
    filler = lcg_ids(sum(PROMPT_LENGTHS) + 8, vocab_low, vocab_high)
    prompts = []
    cursor = 0
    for index, length in enumerate(PROMPT_LENGTHS):
        if index == 0:
            ids = list(PROMPT_TOKEN_IDS)
            kind = "pinned_m114_prompt"
            cursor += length
        else:
            # Every non-pinned prompt keeps the pinned BOS-ish head so the
            # embedding path is shared with the audited case, then diverges.
            take = filler[cursor : cursor + max(0, length - len(PROMPT_TOKEN_IDS))]
            cursor += length
            ids = PROMPT_TOKEN_IDS + take
            ids = ids[:length]
            kind = "fixed_in_vocabulary"
        if len(ids) != length:
            raise RuntimeError(f"prompt {index}: length drift")
        blob = json.dumps(ids, separators=(",", ":")).encode()
        prompts.append(
            {
                "id": f"P{index}",
                "kind": kind,
                "tokens": length,
                "token_ids": ids,
                "sha256": hashlib.sha256(blob).hexdigest(),
            }
        )
    return prompts


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("docs/audits/fixtures/clover-config.json"),
    )
    parser.add_argument(
        "--tokenizer-fixture",
        type=Path,
        default=Path("docs/audits/fixtures/clover-tokenizer-fixtures.json"),
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("docs/audits/fixtures/issue57-g3-prompts.json"),
    )
    args = parser.parse_args()

    config = json.loads(args.config.read_text(encoding="utf-8"))
    tokenizer = json.loads(args.tokenizer_fixture.read_text(encoding="utf-8"))
    vocab_size = int(config["vocab_size"])
    reserved: set[int] = set()
    for entry in tokenizer.get("token_id_map") or []:
        if isinstance(entry, dict) and "id" in entry:
            reserved.add(int(entry["id"]))
    added = tokenizer.get("vocabulary", {}).get("added_tokens")
    if isinstance(added, list):
        for entry in added:
            if isinstance(entry, dict) and "id" in entry:
                reserved.add(int(entry["id"]))
            elif isinstance(entry, int):
                reserved.add(entry)
    reserved = {value for value in reserved if 0 <= value < vocab_size}
    # Stay strictly inside the plain BPE range: the first registered special id
    # is the lower bound of the reserved block, so a fixed prompt never depends
    # on a special-token id that the tokenizer fixture might not register.
    special_low = min(reserved) if reserved else vocab_size
    vocab_low, vocab_high = 256, min(vocab_size, special_low)

    prompts = build_prompts(vocab_low, vocab_high)
    out = {
        "reference_kind": "fixed_prompt_set_for_noise_floor",
        "issue": 57,
        "gate": "G3",
        "config_sha256": hashlib.sha256(args.config.read_bytes()).hexdigest(),
        "tokenizer_fixture_sha256": hashlib.sha256(args.tokenizer_fixture.read_bytes()).hexdigest(),
        "vocab_size": vocab_size,
        "id_range": {"low": vocab_low, "high_exclusive": vocab_high},
        "block_size": int(config.get("block_size", 0)),
        "hidden_size": int(config.get("hidden_size", 0)),
        "num_hidden_layers": int(config.get("num_hidden_layers", len(config["layer_types"]))),
        "pinned_prompt_token_ids": PROMPT_TOKEN_IDS,
        "continuation_token_id": CONTINUATION_TOKEN_ID,
        "generator": {
            "algorithm": "64-bit LCG (knuth MMIX constants) with fixed seed",
            "multiplier": LCG_MULTIPLIER,
            "increment": LCG_INCREMENT,
            "modulus": LCG_MODULUS,
            "seed": LCG_SEED,
            "lengths": list(PROMPT_LENGTHS),
        },
        "prompts": prompts,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(out, sort_keys=True, separators=(",", ":")) + "\n", encoding="utf-8"
    )
    total = sum(prompt["tokens"] for prompt in prompts)
    print(
        f"wrote {args.out}: {len(prompts)} prompts, {total} tokens, "
        f"id range [{vocab_low}, {vocab_high}), sha256={out['config_sha256'][:12]}"
    )
    for prompt in prompts:
        print(f"  {prompt['id']} tokens={prompt['tokens']:3d} {prompt['kind']} "
              f"sha256={prompt['sha256'][:16]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
