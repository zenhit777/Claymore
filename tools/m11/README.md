# M11 CPU differential reference

`gen_cpu_reference.py` generates small deterministic PyTorch CPU outputs from
the Clover formulas pinned in `docs/audits/clover-upstream-manifest.md`.

It covers:

- recurrent GDN commit and read-only bidirectional block preview;
- causal and bidirectional/right-context convolution;
- decay and beta gates;
- zero-centered q/k RMSNorm and GDN RMSNorm + SiLU gate;
- partial RoPE, including the production configuration (head_dim 256, partial
  factor 0.25, rope_theta 10^7);
- the full-attention path: RMSNorm, partial RoPE, 16Q/2KV GQA, prefix/block
  mask, and output sigmoid gate;
- the preview and commit `full_attention_mask` paths against the pinned mask
  construction, including fully masked invalid query rows, intra-block causality
  in commit mode, and block-boundary positions.

The fixtures are a *transcription* of the pinned upstream equations into
PyTorch, not an execution of the upstream module: the upstream SHA-256 proves
file identity, not transcription fidelity. The generated `manifest.json`
records `reference_kind: "transcription"`, separates the generation
environment from the upstream-file verification environment, and reports
`cuda_used` as the observation `torch.cuda.is_initialized()` (never a CUDA
context is created).

The script only creates CPU tensors. It does not load model weights, import
CUDA, query a GPU, allocate VRAM, or require the checkpoint. Do not add CUDA
calls to this generator.

Run from the repository root in an environment with CPU PyTorch:

```bash
python tools/m11/gen_cpu_reference.py --out /tmp/clover-cpu-reference
```

If the pinned source file is available locally, verify it as part of generation:

```bash
python tools/m11/gen_cpu_reference.py \
  --upstream-file /path/to/modeling_clover_moe.py \
  --out /tmp/clover-cpu-reference
```

The output directory must be fresh or empty. The generator writes
`clover_gdn_upstream_fixtures.rs` and `manifest.json`; the former is the
Rust test fixture module, the latter records source revision/hash, CPU/PyTorch
environment, seed, tensor shapes and output checksums. Copy the generated Rust
fixture module to `crates/claymore-tensor/src/` and update
`docs/audits/m11.2-cpu-reference-manifest.json` only after verifying the
generated hashes.

Golden values are stored as exact F32 bit patterns after widening upstream
BF16/F32 outputs. The predeclared comparison policy is a relative bound of
2⁻⁷ — at most 2 representable BF16 ULPs of the expected value (spacing
`max(abs(expected), 2^-126) / 128`) — for every BF16 output,
`1e-6` absolute tolerance for FP32 gate values, and `2e-6` for the FP32
recurrent state. This bounds CPU reduction-order differences without an
arbitrary broad absolute tolerance.

## Issue #57 — G2 / G3 / G5 instrumentation

Three tools support the numerical-fidelity gates. None of them allocates VRAM,
initialises CUDA or queries a device; each records the CPU environment it ran on.

### `g2_dump.py` + `gen_issue57_stage_reference.py --g2-out` — G2, stage dump at real dimensions

The first-divergence fixture keeps wide tensors strided so it stays reviewable;
G2 needs the opposite. `--g2-out DIR` additionally writes the **complete** stage
tensors of the three representative layers (first `linear_attention`, first
`full_attention`, last `linear_attention` — computed from the pinned
`layer_types`, so on this checkpoint L00, L03 and L38) as raw little-endian
binaries, one file per stage and pass, with a `manifest.json` recording dtype,
shape, element count, byte count and SHA-256 per file plus the environment
(torch/python/platform, `cuda_used`, thread counts) and the pinned source,
config and index digests.

```console
python3 tools/m11/gen_issue57_stage_reference.py \
  --checkpoint /path/to/Clover-35B-A3B-Preview-4b0402b \
  --reference docs/audits/fixtures/m114-upstream-reference.json \
  --out /tmp/issue57-g2-reference.json \
  --g2-out /tmp/g2-dump --g2-tokens 32
```

`--g2-plan-only` prints the chosen layers and the stage contract from the
committed `docs/audits/fixtures/clover-config.json` without loading any weight
(used to review the plan; `torch` must still be importable). The dump is a
few MiB and stays **outside git**; the consumer is
`crates/claymore-model-clover/tests/issue_57_g2_real_dims.rs`
(`CLAYMORE_M11_G2_DIR`), which refuses to run when a file digest or a pinned
digest disagrees with the manifest.

`--g2-tokens` builds a deterministic prompt by cycling the pinned prompt ids:
no RNG, no tokenizer call, same ids on every host. A non-default length skips
the M11.4 fixture cross-validation, which is defined on the pinned prompt.

### `gen_issue57_g3_prompts.py` — G3, the fixed prompt set

`docs/audits/fixtures/issue57-g3-prompts.json` is generated, committed and
regenerable: eight prompts (4, 8, 16, 31, 32, 33, 64, 128 tokens), all starting
with the pinned M11.4 prompt ids, remaining ids drawn from a documented
seeded LCG inside the plain BPE range of the pinned tokenizer fixture. The
fixture records the generator constants and the digests of its sources, and
every prompt carries its own SHA-256; the Rust harness recomputes them, so a
silently edited fixture fails the CI test `g3_prompt_fixture_is_fixed_and_in_vocabulary`.

### `g4_compare.py` — G4, natural divergence confronted with the measured floor

Reads the G3 report (the noise floor) and the natural differential log produced
by `m11_4_upstream_differential`, then compares them on the architect's
directional metrics: depth of the first expert-set flip (natural ≥ control
minimum), terminal top-1 agreement and top-10 overlap (natural ≥ control
minimum), and the per-layer relative-L2 curves of the KV cache, the GDN
convolution state and the GDN recurrent state (natural ≤ control maximum at the
same layer). A metric outside the envelope is a **finding**, not a bound: the
tool lists it in `outside_envelope` and exits non-zero. No tolerance is derived
here; G5 consumes the G3 report only. A per-layer state case is `not_comparable`
— counted and printed, never silently dropped — when the natural value and the
control maximum are both below the smallest positive F32 normal
(`1.1754943508222875e-38`): such a ratio cannot come from two state vectors that
differ in any representable element, so it is neither a structural breach (which
would report noise as a defect) nor a conformance (which would assert what was
never measured). A real gap against a zero control stays a breach.

```console
python3 tools/m11/g4_compare.py \
  --report docs/audits/fixtures/issue57-g3-noise-floor-combined-2026-11-30.json \
  --natural-log docs/audits/logs/issue-57-checkpoint-differential-2026-11-30.txt \
  --out docs/audits/fixtures/issue57-g4-natural-comparison-2026-11-30.json
```

### `g3_combine_reports.py` — merging G3 campaigns measured on different injection points

The arbitration admits the ±1 ULP perturbation at either of two predeclared
injection points (router logits of L00, or the input of L00), so the floor is
measured twice. Merging them by hand would let an envelope be quoted that no
single measurement produced, so the merge **recomputes** `worst_deviation` from
every variant record with the harness rule (`1 - mean_expert_jaccard`,
`1 - terminal_top1_agreement`, `1 - terminal_top10_mean_overlap/10`,
`max_state_rel_l2`, maximum per key) and refuses, with exit 2, any identity
difference between the inputs: `issue`, `gate`, `reference_kind`, `config_sha256`,
`index_sha256`, `prompt_fixture_sha256`, `block_size`, `layers`, `hidden_size`,
`num_experts`, per-prompt id/token count/`prompt_sha256`, or a variant label
repeated on the same prompt. A merged envelope can therefore only be as wide as a
measurement that exists, and never narrower than any input.

```console
python3 tools/m11/g3_combine_reports.py \
  --report docs/audits/fixtures/issue57-g3-noise-floor-2026-11-30.json \
  --report docs/audits/fixtures/issue57-g3-noise-floor-layer0-input-2026-11-30.json \
  --out  docs/audits/fixtures/issue57-g3-noise-floor-combined-2026-11-30.json
```

### `gen_m114_attention_dtype_reference.py` — upstream replay with the other attention branch

`docs/audits/issue57-clover-numerical-fidelity-2026-11-29.md` §P.6 left one
question explicitly ordered rather than improvised: is the first-divergent stage's
profile a dtype difference (upstream SDPA in BF16, production in F32)? The pinned
upstream module already contains both branches, selected by
`attention_backend` in the pinned `config.json`. This tool replays **the pinned
release itself** with that one field overridden `sdpa` → `f32`: it re-copies the
pinned source, verifies its SHA-256 and the pinned config/index digests before
loading any weight, refuses to run if the pinned value is not `sdpa` (so the
diagnostic cannot silently become the reference), and records both
`attention_backend_pinned` and `attention_backend_effective`. CPU only
(`cuda_used=False`), no VRAM, no CUDA context.

The output is a **diagnostic observation of upstream**, never a comparison
reference: it is deliberately **not** committed under `docs/audits/fixtures/`, so
it cannot be mistaken for one, and its digest is recorded in the attribution
report instead.

```console
python3 tools/m11/gen_m114_attention_dtype_reference.py \
  --checkpoint /path/to/Clover-35B-A3B-Preview-4b0402b \
  --out /tmp/m114-upstream-f32-attention.json
```

### `g4_dtype_attribution.py` — is the deep-state divergence the attention dtype?

Compares, per layer and per state, the natural curve (`Claymore ↔ upstream`, from
the committed differential log) with a **dtype-only** curve (`upstream FP32 ↔
upstream SDPA`: same weights, same prompt, same routing, same convolution, same
recurrence — only the attention kernel changes). `dtype_ratio =
natural / dtype_only` uses the same denominator convention as the Rust
differential (`‖claymore − upstream‖ / ‖upstream‖`), so `< 1` means the dtype axis
alone reproduces at least the natural gap at that layer. The tool reports, per
stage and pass, the median and maximum ratio, the layers the dtype axis covers,
and `ssm_state_verdict.attributed_to_attention_dtype`; ratios that cannot be
formed (a zero dtype-only gap) are `null`, never `Infinity`, and such layers are
reported unexplained rather than infinitely divergent.

It is an **observation, consumed by no test**: it cannot widen a tolerance by
construction. The recorded caveat is that the upstream FP32 branch keeps
`probs @ v` in BF16, so `dtype_only` isolates fused-BF16-SDPA from the
FP32-score-two-step path and is a **lower bound** on the width of the dtype axis.

```console
python3 tools/m11/g4_dtype_attribution.py \
  --natural-log docs/audits/logs/issue-57-checkpoint-differential-2026-11-30.txt \
  --upstream-sdpa docs/audits/fixtures/m114-upstream-reference.json \
  --upstream-f32 /tmp/m114-upstream-f32-attention.json \
  --g3-report docs/audits/fixtures/issue57-g3-noise-floor-combined-2026-11-30.json \
  --out docs/audits/fixtures/issue57-g4-dtype-attribution-2026-11-30.json
```

### `g5_bounds.py` — G5, candidate bounds *derived*, never decided

Reads a G3 report (`CLAYMORE_M11_G3_OUT` of `issue_57_g3_noise_floor`) and turns
the measured worst-case **relative** deviations into candidate bounds in the same
notation as the pinned bounds (`2^-7`, `1e-6`, `2e-6`, `1.0`). It rounds **up** to
the next power of two **only while that stays strictly below 1.0**; above that, the
measured envelope is the bound, without margin (architect decision on #57,
2026-11-30, which abrogated the earlier unconditional rule: on proportions capped
by 1, rounding up collapses every envelope above 0.5 onto a vacuous `1.0`). A bound
can therefore never fall below what was measured. It records the pinned bounds
unchanged in `pinned_unchanged`, seals provenance (report digest, variant set,
prompt digests), and stamps each metric with the architect's written status
(`approved_architect_2026-11-30` / `proposed_unapproved`) — transcribing the
decision only when this very derivation reproduces the approved value, so a new
fixture cannot inherit an approval written for another one. **No test may consume a
bound that is not approved** (gate G6). Any metric whose envelope reaches 1.0 is
`escalate`d instead of bounded and the tool exits non-zero, because a bound there
would mask a divergence that is no longer numerical noise. A metric whose envelope
is exactly `0.0` is escalated for the opposite reason: nothing observed is not a
tolerance, and rounding zero up would hand out `2^-126` — bit-exactness dressed as
a bound — from a sample that never measured a deviation (a two-prompt smoke run is
the case that surfaced this). `--check` re-verifies an existing bounds file against
a report, so the pair cannot drift apart, and also exits non-zero when the file only
escalates.

### `gen_g71_attention_stage_reference.py` — G7.1, the upstream attention stage executed

Produces `docs/audits/fixtures/issue57-g71-attention-stage-reference-2026-11-30.json`,
the reference for the additive `AttentionDType::SdpaBf16` arm. It is **not** a
transcription of the upstream equations (that is `gen_cpu_reference.py`): it imports
`CloverAttention` from the pinned release, loads it with the **real** `L03`/`L39`
projection weights read straight out of the shards, runs it on deterministic inputs at
the real geometry (16 query heads, 2 KV heads, `head_dim` 256, GQA 8, prefill `t=4` and
decode `t=1` over a 4-token prefix), and captures with hooks what upstream hands to
`o_proj` — which is exactly what `attention_stage` returns as `gated`.

Only the attention module is built, so the 65 GiB checkpoint is never loaded; digests of
the pinned modeling and sampling sources are verified before any execution, and
`CUDA_VISIBLE_DEVICES` is cleared *before* `torch` is imported (the host has a GPU and
torch reports it — a CPU reference must not be able to reach it by accident). The
fixture records `cuda_used: torch.cuda.is_initialized()` and the generator exits non-zero
if a CUDA context was ever created. Tensors are stored in full as little-endian BF16 bit
patterns in hex — no stride sampling — because the ruled criterion is `relL2` over the
whole stage output. Layouts are recorded in `tensor_layouts`: the upstream cache is
`[b, kv_heads, prefix, head_dim]` while the Rust stage consumes
`[prefix][kv_heads][head_dim]`, and getting that wrong is silent and only shows on the
prefill-with-prefix shape.

```console
python3 tools/m11/gen_g71_attention_stage_reference.py \
  --checkpoint /home/sjteb/models/Clover-35B-A3B-Preview-4b0402b \
  --out docs/audits/fixtures/issue57-g71-attention-stage-reference-2026-11-30.json
```

Byte-reproducible: the same seed and digests yield identical bytes (sha256 of the
committed file is recorded in the issue #57 thread).

### `g7_union_envelope.py` — G7.2/G7.4, the state envelope as a *union*

Condition G7.2 requires the state envelope to be the **union, per layer and per
metric**, of two measurements: the G3 noise-floor campaign (its `per_layer_state`
records, worst over every prompt and variant) and the pinned upstream release
executed on its **FP32 attention branch** (whose per-layer deviations are carried
by the G4 dtype attribution as `dtype_only`). Condition G7.4 then derives the
candidate state bounds from that union with the §1 rounding rule, which
`g5_bounds.relative_bound` owns — imported, never re-implemented, so the rule has
exactly one source.

A layer/metric present in only one source keeps that source's value: the union
never drops a measurement (a max over the intersection of layers would silently
understate the campaign). The raw upstream FP32 fixture is not committed, but its
digest, its `cuda_used: false` and its backend pinning (`sdpa` pinned → `f32`
effective) are read from the committed G4 record, and the tool refuses to run when
the G3 digest inside that record no longer matches the report actually used — two
campaigns cannot be merged by accident.

**A metric whose union envelope reaches 1.0 is escalated, not bounded**, and the
tool exits non-zero (code 6) — the same contract as `g5_bounds.py`. The §1 decision
replaced the rounding that manufactured vacuous `1.0` bounds; it did not authorise
bounding past 1.0, where a deviation is as large as the reference norm.

Measured on the committed artefacts: `gdn_conv_state` 0.5839 at L28 and `kv_key`
0.7240 at L35 get envelope-as-bound candidates; `gdn_ssm_state` 2.6707 at L33 and
`kv_value` 1.3710 at L35 are **escalated** — both driven by the upstream FP32
branch, i.e. by the reference itself moving when only the attention branch
changes. The bounds themselves stay unapproved in this file: the architect
decides through the separate G7.5 decision file (see `g7_state_compare.py`).

**G7.5 coverage decision (2026-12-01, option A).** The 40x4 union carried `0.0`
rows for `(metric, layer)` pairs whose state the layer type does not own — the
G3 fixture records `0.0` when there is no tensor to compare. Those phantom pairs
are absence of measurement, not measurement; the architect therefore restricted
the contract to physically existing pairs: `gdn_conv_state`/`gdn_ssm_state` on
the 30 `linear_attention` layers, `kv_key`/`kv_value` on the 10
`full_attention` layers, taken from `clover-config.json` (`layer_types`, never
hard-coded). `physical_union` removes only phantom pairs, alters no retained
`envelope_union`/`g3`/`upstream_fp32`/`source` value, refuses a retained pair
whose `upstream_fp32` is `null` (a coverage hole cannot enter the contract),
re-derives bounds/escalations/coverage from the retained rows (invariants I1–I5
in `test_g7_union_envelope.py`), and records provenance: the superseded 40x4
union's sha256 `95b507e7a705664362999c44b277b1de9bcb035af968118e31d9ef0ac8b90e98`
— which still re-derives byte-for-byte from the same committed inputs — under
`provenance.superseded_union`. The committed physical union carries coverage
30/30/10/10 at sha256
`b84e13626ff7d13db2e3ab32e41c06919443a292f21c8658faf6d7c4062848cd`, the
fingerprint the G7.5 decision file pins.

```console
python3 tools/m11/g7_union_envelope.py \
  --g3-report docs/audits/fixtures/issue57-g3-noise-floor-combined-2026-11-30.json \
  --g4-attribution docs/audits/fixtures/issue57-g4-dtype-attribution-2026-11-30.json \
  --config docs/audits/fixtures/clover-config.json \
  --out docs/audits/fixtures/issue57-g7-state-envelope-union-2026-11-30.json
python3 tools/m11/test_g7_union_envelope.py   # 25 cases
```


### `g7_state_compare.py` — G7.5, natural-state comparison after written approval

**Portée après la décision C2 du 2026-12-02 :** le comparateur conserve son rôle de rapport de divergence naturelle, mais les quatre métriques G7.5 sont désormais `diagnostic_only` et ne constituent plus des gates d'acceptation. Le fichier d'approbation courant `issue57-g7-5-architect-decision-2026-12-01.json` a été amendé pour porter la décision du 2026-12-02. L'original du 2026-12-01 est préservé dans `issue57-g7-5-architect-decision-original-2026-12-01.json`. Les comparaisons publiées sont régénérées depuis les mêmes journaux et le même union ; aucune mesure source, tolérance ou arithmétique n'est changée.

The G7.2/G7.4 union is a measurement artifact, **not an approved tolerance**.
Do not re-run the natural comparison against candidate bounds. G7.5 requires a
separate architect decision tied to the exact SHA-256 of the committed union.
Every state metric must be explicitly classified as either `approved_bound`
or `diagnostic_only`; missing decisions, stale union digests, missing layers,
and incomplete prefill/continuation passes fail closed.

**Coverage conflict resolved (architect G7.5 decision of 2026-12-01, option A).**
The 40x4 union and the natural log did not cover the same `(metric, layer)`
pairs: a state metric only exists on the layer type that owns it, and the
upstream reference and the natural log measure exactly those pairs (30, 30,
10, 10 per pass). The union therefore carries only the physically existing
pairs (see `g7_union_envelope.py`), the comparator matches the natural log
pair-for-pair, and the decision file below is tied to the regenerated union's
fingerprint `b84e13626ff7d13db2e3ab32e41c06919443a292f21c8658faf6d7c4062848cd`.
A natural measurement at a layer the union does not own is refused
(`unmeasured union layer`): no fictitious state on a layer that owns no tensor.

The original 2026-12-01 G7.5 decision is preserved at
`docs/audits/fixtures/issue57-g7-5-architect-decision-original-2026-12-01.json`
(`gdn_conv_state` and `kv_key` were then `approved_bound`; `gdn_ssm_state` and
`kv_value` were `diagnostic_only`). The current amended decision is at
`docs/audits/fixtures/issue57-g7-5-architect-decision-2026-12-01.json`; all four
metrics are now `diagnostic_only` under C2. Its historical comparison used the **SdpaBf16 natural journal**
(`docs/audits/logs/issue-57-checkpoint-differential-sdpa-bf16-2026-12-01.txt`,
sha256 `6ee5a1c33ed6995e583f62fe79dd93987a6ddc44e1d5f92e363489613c1545ea`),
replayed by `m11_4_upstream_differential` with the attention dtype selected in
the test only; the production default remains `F32`. The original F32 journal is replayed
**informative only** and its exit code is wired to no CI; its 12 historical
approved-bound exceedances remain in the unchanged 2026-12-01 report.

The decision file is separate from the generated union. Its schema is:

```json
{
  "issue": 57,
  "gate": "G7.5",
  "decision_date": "YYYY-MM-DD",
  "decision_reference": "https://github.com/zenhit777/Claymore/issues/57#issuecomment-...",
  "source_union_sha256": "<sha256 of the exact G7.2/G7.4 union file>",
  "decisions": {
    "gdn_conv_state": {"disposition": "approved_bound", "approved_bound": 0.0},
    "gdn_ssm_state": {"disposition": "diagnostic_only", "reason": "<architect decision>"},
    "kv_key": {"disposition": "approved_bound", "approved_bound": 0.0},
    "kv_value": {"disposition": "diagnostic_only", "reason": "<architect decision>"}
  }
}
```

The numbers above are schema placeholders, **not approvals or proposed values**.
The file must reproduce the architect's actual written decision. An approved
bound must be greater than or equal to the maximum union envelope for that
metric; an escalated metric can only be bounded if the architect explicitly
approves that bound. Diagnostic-only metrics are reported but never gate
acceptance.

The decision format published on #57 on 2026-11-30 (`date`, `architect_decision`,
`natural_log`, `decisions.<metric>.status` ∈ {`bound`, `diagnostic`}, with
`approved_bound: null` for diagnostics) is **not** the schema `validate_approval`
reads, and a file written to it is refused. The comparator requires `issue`,
`gate`, `decision_date`, `decision_reference`, `source_union_sha256` and
`decisions.<metric>.disposition` ∈ {`approved_bound`, `diagnostic_only`}; a
`diagnostic_only` entry must carry a non-empty `reason` and must not carry
`approved_bound` in any form, `null` included; `notes` and `natural_log` are not
read. Ask the architect in the terms above, not in the terms of that comment.

The architect's 2026-12-02 C2 amendment classifies all four metrics as `diagnostic_only`. The commands below generate new C2 comparison snapshots from the unchanged union and natural logs; the result is informational, with zero approved-bound cases and 160 diagnostic cases per journal. The original 2026-12-01 decision and its original overrun reports remain unchanged at their original paths; the C2 outputs use new `-c2-2026-12-02.json` paths. CI pins reproducibility and coverage in `test_g7_state_compare.py`, not a numerical acceptance verdict:

```console
python3 tools/m11/g7_state_compare.py \
  --union docs/audits/fixtures/issue57-g7-state-envelope-union-2026-11-30.json \
  --approval docs/audits/fixtures/issue57-g7-5-architect-decision-2026-12-01.json \
  --natural-log docs/audits/logs/issue-57-checkpoint-differential-sdpa-bf16-2026-12-01.txt \
  --out docs/audits/fixtures/issue57-g7-5-natural-comparison-sdpa-bf16-c2-2026-12-02.json
```

Informative replay (the committed F32 journal; **its exit code is not wired to
any CI**, per the G7.5 decision):

```console
python3 tools/m11/g7_state_compare.py \
  --union docs/audits/fixtures/issue57-g7-state-envelope-union-2026-11-30.json \
  --approval docs/audits/fixtures/issue57-g7-5-architect-decision-2026-12-01.json \
  --natural-log docs/audits/logs/issue-57-checkpoint-differential-2026-11-30.txt \
  --out docs/audits/fixtures/issue57-g7-5-natural-comparison-f32-informative-c2-2026-12-02.json
```

The SdpaBf16 journal itself is replayed on the authentic checkpoint (CPU only)
by:

```console
CLAYMORE_M11_CHECKPOINT=/path/to/Clover-35B-A3B-Preview-4b0402b \
  cargo test --release --locked -p claymore-model-clover --test m11_4_upstream_differential \
    -- --ignored --nocapture natural_routing_matches_upstream_with_attention_sdpa_bf16
```

Use `--check` to re-derive the output. Exit 1 means at least one natural
measurement exceeds an architect-approved bound. A successful comparison is
still `measured_pending_architect_review`: the tool never auto-approves a
contract, closes #57, or lifts gate #52. It performs no checkpoint loading,
CUDA initialization, VRAM allocation, or tolerance change.
