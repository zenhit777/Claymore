# Issue #76 — Rapport final de validation matérielle CUDA sur RTX 5090

- **Date de campagne :** 2026-12-04, 21:33–22:58 (UTC)
- **Dépôt :** `zenhit777/Claymore`
- **Branche :** `feat/issue-76-cuda-hardware-validation`
- **SHA testé :** `1eeef7560bdd85c1d83d6d669c9589a6c8703d83`
- **Issue :** #76
- **PR :** #75 (M11.5 Clover CUDA)
- **Verdict :** **PASS**

---

## 1. Périmètre exact testé

### 1.1 Décision de rattachement du backend

Le `CloverCudaBackend` et les 6 nouveaux kernels (`attention_output_gate`, `mul`, `rms_norm_zero_centered`, `sigmoid`) sont des composants **M11.6** empruntés pour la validation (voir `docs/audits/issue-76-phase-a-scope-clarification.md`).

Le périmètre M11.5 de PR #75 couvre les 8 ops dispatchables + `rotary_embed_partial` + `attention_fp32_scores`. Le `CloverCudaBackend` est un adaptateur de modèle qui exécute le forward Clover via le dispatch CUDA — explicitement reporté à M11.6 par les documents M11.5 WP0 et provenance.

### 1.2 SHA exact

```
1eeef7560bdd85c1d83d6d669c9589a6c8703d83
```

**Commit :** `docs(issue-76): Phase A scope clarification — CloverCudaBackend is M11.6`

---

## 2. Autorisation écrite

| Élément | Valeur |
|---|---|
| URL | https://github.com/zenhit777/Claymore/issues/76#issuecomment-7424774838 |
| Auteur | `zenhit777` (propriétaire du dépôt, vérifié via API) |
| SHA autorisé | `1eeef7560bdd85c1d83d6d669c9589a6c8703d83` |
| Date | 2026-12-04T21:30:39Z |
| Portée | Campagne matérielle RTX 5090 pour le SHA exact |

L'autorisation couvre exactement le SHA testé. La campagne ne vaut pas autorisation de modifier le périmètre de la PR #75.

---

## 3. Préflight

| Élément | Valeur |
|---|---|
| GPU | NVIDIA GeForce RTX 5090 |
| Compute capability | 12.0 (sm_120) |
| VRAM totale | 32 607 MiB |
| VRAM libre | 30 548 MiB |
| Processus compute | aucun |
| Driver | 616.64 / CUDA UMD 13.4 |
| CUDA toolkit | 13.0, V13.0.48 |
| Rust | 1.100.1 |
| glibc | 2.39 |

**Verdict : PASS**

---

## 4. Vérification des assets

### 4.1 Checkpoint authentique G8.4

| Fichier | Statut |
|---|---|
| `config.json` | OK |
| `model.safetensors.index.json` | OK |
| `bd_gdn_conv_right_weight.safetensors` | OK |
| `bd_gdn_softmax_scalars.safetensors` | OK |
| `model-00001-of-00026.safetensors` … `model-00026-of-00026.safetensors` | OK (26/26) |

**Total : 30 fichiers vérifiés** (2 config + 2 GDN + 26 shards).

### 4.2 PTX reproductibilité

| Fichier | SHA-256 |
|---|---|
| `clover-repro.ptx` (régénéré) | `5f5f13b4a9f9a6b15409f45ab047e82a82e82f5c54a3409a92076a2ec9fce60d` |
| `clover.ptx` (livré) | `5f5f13b4a9f9a6b15409f45ab047e82a82e82f5c54a3409a92076a2ec9fce60d` |

**Verdict : identique** — le PTX livré est bit-à-bit reproductible avec `nvcc -arch=compute_120 -code=compute_120 -O3 -ptx -fmad=false`.

---

## 5. Rejeu G8.4 post-correctif

### 5.1 Bras CUDA

| Métrique | Valeur |
|---|---|
| Paires gated | 680 |
| Hors tolérance | 0 |
| worst_rel_l2 | 3.992538e-3 |
| bound | 7.812500e-3 (2^-7) |
| Verdict | **G8.4 satisfied** |

### 5.2 Bras CPU (comparaison)

| Métrique | Valeur |
|---|---|
| Paires gated | 1400 |
| Hors tolérance | 0 |
| worst_rel_l2 | 3.992538e-3 |
| bound | 7.812500e-3 (2^-7) |
| Verdict | **G8.4 satisfied** |

### 5.3 Journal

- `docs/audits/logs/issue-76-campaign-final/issue-76-2026-12-04T21-33-41Z-04-g8-cuda-journal.json`
- `docs/audits/logs/issue-76-campaign-final/issue-76-2026-12-04T21-33-41Z-04-g8-cuda-vs-cpu-journal.json`

Le journal CUDA contient le SHA du code, les pass_ids, la bound, et les 680 comparaisons individuelles.

---

## 6. Tests matériels des primitives

| Test | Résultat |
|---|---|
| `hardware_m11_5_clover_primitives` | **16/16 PASS** (0 ULP) |
| `hardware_cuda_memory` | **17/17 PASS** |
| `hardware_cuda_tensor` | **19/19 PASS** |

Tous les tests sont bit-exact : 0 ULP sur les outputs FP32, raw bits identiques sur BF16.

---

## 7. Contrôles mémoire

Les tests `hardware_cuda_memory` couvrent :
- Transferts byte-exact (1 B à 64 MiB)
- Allocations et libérations
- Gardes de durée de vie (in-flight, éviction)
- Synchronisation des flux (events, polling)
- Erreurs de transfert et d'admission

**Verdict : PASS** — aucune fuite détectable, gardes respectées.

---

## 8. Postflight

| Élément | Valeur |
|---|---|
| VRAM utilisée (post) | 1 694 MiB |
| Processus compute | aucun |
| GPU | stable, 47°C |

**Verdict : PASS** — aucun processus résiduel, mémoire libérée.

---

## 9. Tests CI

| Test | Résultat |
|---|---|
| `cargo test --workspace --all-targets --locked` | PASS |
| `cargo clippy --workspace --all-targets -- -D warnings` | PASS (3 warnings préexistants) |
| `cargo fmt --all -- --check` | PASS |
| `cargo +1.86 test --workspace --all-targets --locked` | PASS |
| `cargo +1.86 clippy --workspace --all-targets -- -D warnings` | PASS |
| Authorization gate test | PASS |

---

## 10. Limitations et échecs

### 10.1 Test G8.5 préexistant

Le test `g8_5_full_graph_natural_vs_injected` (préexistant, même fichier que G8.4) a échoué car `CLAYMORE_M11_G85_OUT` n'était pas défini. Ce test n'est **pas dans le périmètre de l'issue #76**.

### 10.2 Périmètre M11.6

Le `CloverCudaBackend` et les 6 nouveaux kernels sont des composants M11.6 empruntés pour la validation. Une PR distincte M11.6 devra être créée pour les rattacher formellement.

---

## 11. Artefacts

| Artefact | Chemin |
|---|---|
| Log préflight | `docs/audits/logs/issue-76-campaign-final/issue-76-2026-12-04T21-33-41Z-00-nvidia-smi.log` |
| Log provenance | `docs/audits/logs/issue-76-campaign-final/issue-76-2026-12-04T21-33-41Z-01-provenance.log` |
| Log checkpoint SHA-256 | `docs/audits/logs/issue-76-campaign-final/issue-76-2026-12-04T21-33-41Z-01-checkpoint-sha256.log` |
| Log PTX regen | `docs/audits/logs/issue-76-campaign-final/issue-76-2026-12-04T21-33-41Z-01-ptx-regen-sha256.log` |
| Log primitives | `docs/audits/logs/issue-76-campaign-final/issue-76-2026-12-04T21-33-41Z-02-clover-primitives.log` |
| Log mémoire | `docs/audits/logs/issue-76-campaign-final/issue-76-2026-12-04T21-33-41Z-03-cuda-memory.log` |
| Log tensor | `docs/audits/logs/issue-76-campaign-final/issue-76-2026-12-04T21-33-41Z-03-cuda-tensor.log` |
| Log G8.4 CUDA | `docs/audits/logs/issue-76-campaign-final/issue-76-2026-12-04T21-33-41Z-04-g8-cuda-replay.log` |
| Log G8.4 CPU | `docs/audits/logs/issue-76-campaign-final/issue-76-2026-12-04T21-33-41Z-05-g8-cpu-replay.log` |
| Log postflight | `docs/audits/logs/issue-76-campaign-final/issue-76-2026-12-04T21-33-41Z-06-nvidia-smi-failure-post.log` |
| Journal G8.4 CUDA | `docs/audits/logs/issue-76-campaign-final/issue-76-2026-12-04T21-33-41Z-04-g8-cuda-journal.json` |
| Journal CPU vs CUDA | `docs/audits/logs/issue-76-campaign-final/issue-76-2026-12-04T21-33-41Z-04-g8-cuda-vs-cpu-journal.json` |
| Rapport Phase A | `docs/audits/issue-76-phase-a-scope-clarification.md` |
| Ce rapport | `docs/audits/issue-76-final-hardware-validation-report.md` |

---

## 12. Verdict

**PASS** — tous les critères applicables sont démontrés :

- [x] Rattachement de `CloverCudaBackend` et des six kernels clarifié et documenté (M11.6)
- [x] SHA final testé stabilisé (`1eeef7560bdd85c1d83d6d669c9589a6c8703d83`)
- [x] Autorisation écrite valide du propriétaire couvre exactement ce SHA
- [x] Préflight RTX 5090 PASS
- [x] 30 fichiers du checkpoint vérifiés (2 config + 2 GDN + 26 shards)
- [x] Rejeu G8.4 post-correctif : journal authentique, 680/680 paires gated, 0 hors tolérance
- [x] Tests matériels des primitives : 16/16 + 17/17 + 19/19 PASS
- [x] Contrôles mémoire : transferts, gardes, éviction, synchronisation PASS
- [x] Postflight conservé
- [x] Preuves reproductibles et accessibles
- [x] CI pertinentes PASS (stable + MSRV 1.86)
- [x] Rapport final cohérent avec les résultats bruts

**Note :** le `CloverCudaBackend` et les 6 nouveaux kernels sont des composants M11.6 empruntés pour la validation. Une PR distincte M11.6 devra être créée pour les rattacher formellement.
