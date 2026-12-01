# Issue #57 — G8 preregistered CPU fidelity experiment

Protocol status: preregistered before any G8 dump or execution.
Repository base: `main` at `d134681e37ab7246c051196580d87bd3e52fedfa` (2026-12-01).
Architectural authority: issue #57 comment `7309472711` (2026-12-01), which preserves G8.1–G8.6 and requires this protocol to be the first commit on a new branch.

## 1. Scope and prohibitions

This experiment isolates per-layer numerical fidelity of the CPU Clover implementation against the pinned upstream implementation. CPU only. Do not initialize CUDA, enumerate devices with a CUDA runtime, launch kernels, benchmark GPUs, allocate VRAM, or execute any hardware campaign. Issue #52 remains blocked.

No production default, primitive tolerance, G5/G7.5 bound, or previously accepted contract may be changed. In particular:
- Production attention default remains `F32`.
- `SdpaBf16` is selected explicitly only for the G8 attention-layer experiment.
- The primitive bound remains exactly (2^{-7}).
- The G8.4 criterion is exactly `relL2 <= 2^-7` for every required (pass, layer, metric) pair, in both passes.
- Every failure is reported as measured; no tolerance widening, filtering, or post-hoc reclassification.

This PR must not close #57 or #52 and must contain no closure keywords.

## 2. Pinned inputs and provenance

Use the authentic Clover-35B-A3B-Preview checkpoint already pinned by the repository's M11.1/M11.4 checkpoint audit. Do not substitute `synth_checkpoint`, synthetic weights, micro-fixtures, or generated toy tensors for any checkpoint-backed G8 measurement.

Before running either pass:
1. Read the pinned checkpoint manifest, checkpoint audit, pinned-checkpoint log, and existing A3 logs from this exact base.
2. Record the upstream repository/revision and source-file SHA-256 from the pinned manifest. The model implementation revision previously recorded is `4b0402b65e523d0183a14c431955438714cb16ff`; verify the complete revision and file digest from the manifest rather than relying on this abbreviated reference.
3. Record checkpoint repository/revision, every shard/sidecar SHA-256, tokenizer/config/generation-config fingerprints, and the checkpoint verifier output. Verify the files are the authentic pinned assets.
4. Record Claymore base SHA, protocol SHA (this commit), Rust/toolchain versions, Python/PyTorch versions, CPU/platform/BLAS thread settings, environment variables, exact commands, and whether any CUDA runtime/device was touched. Expected: no CUDA use.
5. Keep all full tensor dumps outside Git. Commit only manifests, SHA-256 inventories, compact reports, and reproducible logs that do not contain checkpoint weights or secrets.

If the authentic checkpoint is unavailable or any pinned digest fails, stop before generation/execution and report the exact missing asset or mismatch. Do not synthesize a replacement.

## 3. G8.1 — upstream full dump

Generate two independent upstream CPU passes for the same architect-pinned prompt and exact generation inputs. Pin the upstream attention backend to `sdpa`.

For all 40 layers, dump complete tensors (not sampled probes) for:
- layer input and layer output;
- GDN input/output state: `conv_state` and `ssm_state` on all 30 GDN layers;
- KV key and KV value produced by each of the 10 full-attention layers;
- upstream natural routing: router logits, top-k expert IDs and route weights.

The prompt, token IDs, masks, positions, cache initialization, dtype, and generation boundary must be identical across passes and recorded. Record tensor shape, dtype, byte order, and SHA-256 per dump file in a manifest. Compare the two upstream passes first; if they are not reproducible under the pinned setup, stop and diagnose before running Claymore.

## 4. G8.2 — forced-input single-layer differential

For every layer ℓ in every relevant pass, run Claymore's CPU implementation for that layer only, supplying exactly:
- the upstream input tensor for layer ℓ;
- the upstream prior recurrent state for that layer (GDN conv/SSM state, or KV cache state as applicable);
- the upstream natural routing IDs and weights for that layer.

Do not feed Claymore's prior-layer outputs or states into the next layer in this experiment. Do not allow Claymore to make routing decisions in this forced-routing arm. Each layer is an independent one-layer experiment, so no numerical error can accumulate across layers and no routing flip can contaminate the layer-local comparison.

For attention layers explicitly construct `AttentionDType::SdpaBf16`; for GDN layers use the existing pinned production arithmetic/dtype path. Do not change the production default.

Compare Claymore outputs and resulting states to the corresponding full upstream dump. Preserve the natural routing arm as a separate A3 diagnostic; forced routing is not evidence of natural-routing parity.

## 5. G8.3 — required metrics

For every pass, layer, and metric, emit:
- relative L2 error: `||actual - reference||_2 / max(||reference||_2, denominator_floor)`, using the exact denominator convention already established by the repository's differential harness and documenting it explicitly;
- norm ratio: `||actual||_2 / ||reference||_2`, with explicit handling/reporting when the reference norm is zero or below the denominator floor;
- maximum absolute elementwise error.

Required metrics:
- layer output on all 40 layers;
- `gdn_conv_state` and `gdn_ssm_state` on all 30 GDN layers;
- `kv_key` and `kv_value` on all 10 full-attention layers.

Also retain diagnostic intermediate comparisons needed to localize any failing layer: attention/GDN sub-stages, router logits, top-k expert IDs, route weights, SwiGLU gate/up/SiLU/product intermediates, and recurrent-state update intermediates. Report the first divergent sub-stage and element index. Natural routing logits/top-k/weights must be measured in the separate natural A3 arm; do not conflate them with G8 forced routing.

## 6. G8.4 — precommitted acceptance criterion

The criterion is fixed before the first dump or execution:

**Every required metric for every layer in both independent passes must satisfy `relL2 <= 2^-7`.**

There is no aggregate-only pass, no averaging across layers, no omission of difficult layers, and no tolerance adjustment. Publish all failing pairs with their norm ratios and max-absolute errors. The F32 attention replay is informative only and cannot replace or override the SdpaBf16 gating result.

## 7. G8.5 — amplification characterization

Run the existing G3 harness under upstream-injected routing on the architect-pinned prompt and at least three additional G3 prompts. Use the same eligible variants as G8 and report the natural/injected arms separately. Compare the natural accumulated divergence with the forced one-layer divergence. This section is characterization, not an alternative to G8.4. If G8.2 fails, use the existing G7.3 sub-stage method to localize the failure before drawing amplification conclusions.

## 8. Required A3 distinctions and additional checks

The report must retain separate result sections for:
- prefill;
- preview;
- continuation;
- natural MoE routing (upstream vs Claymore logits, top-k IDs, route weights and SwiGLU intermediates);
- injected routing (plumbing/control only, never natural-routing proof);
- causal GDN, including recurrent state evolution.

Explicitly verify and report:
- BF16 rounding of `SiLU(gate.float()) * up.float()`: one BF16 rounding after the FP32 product, versus the discriminating incorrect early-rounding variant;
- recurrent_commit update ordering, valid-token handling, and accumulation/rounding order;
- invalid preview query-row masking, including zeroed invalid rows and read-only state behavior;
- primitive registration through contracts/dispatch, with test evidence distinguishing registry/dispatch proof from direct-call parity.

Preserve all existing tests and tolerances.

## 9. Commands and report requirements

The execution report must contain literal copy/paste commands, exit codes, wall times, run timestamps, toolchain/environment fingerprints, all input/output SHA-256 values, and paths/links to raw logs and machine-readable metrics. Re-running the same commands from the same commit and pinned assets must reproduce the manifests and metrics.

Use the existing pinned-checkpoint and upstream-differential harnesses as the starting point. Extend them only where required for G8.1–G8.5. Add tests first for any harness behavior that is missing. Do not claim G8 has run merely because existing A3, synthetic-fixture, routing-injected, or plumbing tests pass.

The final report must include:
1. upstream and checkpoint provenance;
2. base SHA and protocol SHA;
3. two-pass reproducibility comparison;
4. a full per-layer comparison table with all required metrics;
5. separate natural and injected routing findings;
6. first-divergence/sub-stage analysis for every failing layer;
7. BF16 SiLU/up rounding, recurrent_commit, preview masking, and contracts/dispatch evidence;
8. corrected and unresolved divergences;
9. exact commands, logs, manifests, and checksums;
10. explicit conclusion: G8.4 satisfied or not satisfied.

## 10. Post-experiment decision boundary

Do not change production code or tolerance contracts merely to make G8 pass. If a concrete implementation defect is demonstrated by the forced-input, one-layer comparison, add a focused regression test first, implement only the proven correction, and rerun both passes plus the relevant regressions. If the measured mismatch is not attributable to a demonstrated defect, leave production unchanged and report the residual.

The only intended PR from this branch is the single G8 evidence/harness PR associated with #57. Do not create parallel PRs for sub-results. #57 and #52 remain open pending the architect's written decision. No CUDA, kernels, GPU benchmarks, or VRAM operations are authorized.
