# Issue #76 — Phase A : Clarification du rattachement du backend et des six kernels

- **Date :** 2026-12-04
- **Dépôt :** `zenhit777/Claymore`
- **Branche auditée :** `feat/issue-76-cuda-hardware-validation`
- **PR concernée :** #75 (M11.5 Clover CUDA)
- **Issue :** #76 (validation matérielle CUDA)

---

## 1. Audit des différences

### 1.1 Base commune

| Référence | SHA |
|---|---|
| Base `main` | `deec7cf7c4fd4e34b5f73802eab015e53a9e841a` |
| Base PR #75 | `deec7cf7c4fd4e34b5f73802eab015e53a9e841a` |
| Base issue-76 | `deec7cf7c4fd4e34b5f73802eab015e53a9e841a` |

Les trois branches partagent la même base `main`.

### 1.2 Contenu de PR #75

PR #75 contient :
- 14 kernels CUDA Clover dans `clover.cu` (8 ops dispatchables + `rotary_embed_partial` + `attention_fp32_scores`)
- Launchers CUDA dans `compute.rs`
- Contrats dispatch dans `contracts.rs`
- Tests CPU-only et PTX provenance
- **Pas de `CloverCudaBackend`** (pas d'adaptateur de modèle)
- **Pas de `issue_76_g8_cuda_replay.rs`**

### 1.3 Contenu ajouté par la branche issue-76

La branche issue-76 ajoute :
- `CloverCudaBackend` (`crates/claymore-model-clover/src/cuda_backend.rs`, 1302 lignes)
- 6 nouveaux kernels/launchers (voir §2)
- `issue_76_g8_cuda_replay.rs` (harness G8.4, 1415 lignes)
- Script de campagne et rapport d'audit
- Fix de tiling `linear()` (commit `c7cb1c4`)

---

## 2. Identification des six kernels/launchers supplémentaires

| # | Kernel | Symbole | Fonction technique | Dépendances | Tests associés |
|---|---|---|---|---|---|
| 1 | `attention_output_gate` | `claymore_attention_output_gate_f32/_bf16` | Sigmoid du gate + multiplication élémentaire | `claymore_sigmoid_*`, `claymore_mul_*` | `hw_m11_5_15_attention_output_gate` |
| 2 | `mul` | `claymore_mul_f32/_bf16` | Multiplication élémentaire | — | `hw_m11_5_17_mul` |
| 3 | `rms_norm_zero_centered` | `claymore_rms_norm_zero_centered_f32/_bf16` | RMSNorm avec scale `1 + weight` | — | `hw_m11_5_14_rms_norm_zero_centered` |
| 4 | `sigmoid` | `claymore_sigmoid_f32/_bf16` | Logistic FP32 | `claymore_expf` | `hw_m11_5_16_sigmoid` |
| 5 | `attention_output_gate` (launcher) | `compute.rs::attention_output_gate` | Launcher CUDA pour #1 | — | — |
| 6 | `mul` (launcher) | `compute.rs::mul` | Launcher CUDA pour #2 | — | — |

**Note :** les 6 kernels forment 4 opérations distinctes (`attention_output_gate`, `mul`, `rms_norm_zero_centered`, `sigmoid`) avec leurs launchers associés.

---

## 3. Analyse du périmètre fonctionnel

### 3.1 Preuves documentaires

Le document `docs/audits/m11.5-clover-cuda-provenance.md` (livré avec PR #75) déclare explicitement :

> **Non enregistré dans le dispatch** (aucun `OpKind` côté CPU, référence = fonctions du modèle) : `rope_tables_partial`, `rotary_embed_partial`, `attention_fp32_scores`, `full_attention_mask`, `attention_output_gate`. Les kernels existent (couverture par les différentiels matériels M11.6) mais l'exécution CUDA via l'adaptateur de modèle, dont `attention_output_gate` qui exige un sigmoid sans `OpKind`, est **hors de ce ticket**.

> **Exécution CUDA par l'adaptateur de modèle** pour RoPE partielle, attention FP32-scores, `full_attention_mask` et `attention_output_gate` : **hors périmètre (M11.6)** ; seule la couverture moteur + PTX + différentiel est livrée ici.

Le document `docs/audits/m11.5-wp0-dispatch-registry.md` déclare :

> Aucune migration du forward Clover vers le dispatch : **le forward reste en M11.6**.

### 3.2 Analyse par élément

| Élément | Nécessaire à la validation M11.5 ? | Périmètre fonctionnel | Destination proposée |
|---|---|---|---|
| `CloverCudaBackend` | **Non** — c'est un adaptateur de modèle (forward Clover via dispatch CUDA) | **M11.6** — migration du forward Clover vers le dispatch | PR distincte M11.6 |
| `attention_output_gate` kernel | **Non** — composition sigmoid+mul pour l'attention | **M11.6** — adaptateur de modèle | PR distincte M11.6 |
| `mul` kernel | **Non** — opération générique, pas spécifique Clover | **M11.6** — support dispatch générique | PR distincte M11.6 |
| `rms_norm_zero_centered` kernel | **Non** — layernorm Clover, pas dans WP0 | **M11.6** — adaptateur de modèle | PR distincte M11.6 |
| `sigmoid` kernel | **Non** — utilisé pour shared_expert_gate | **M11.6** — adaptateur de modèle | PR distincte M11.6 |
| `issue_76_g8_cuda_replay.rs` | **Oui** — harness de validation G8.4 | **#76** — banc de validation | Conserver dans la branche de validation |
| `hardware_m11_5_clover_primitives.rs` (modifié) | **Oui** — tests bit-exact des primitives | **#76** — banc de validation | Conserver dans la branche de validation |
| Fix tiling `linear()` | **Oui** — correction de bug dans le backend | **M11.6** — adaptateur de modèle | PR distincte M11.6 |

### 3.3 Justification

Le `CloverCudaBackend` est un **adaptateur de modèle** qui exécute le forward complet du modèle Clover via le dispatch CUDA. Il orchestre les primitives M11.5 pour produire les sorties de chaque couche (GDN, attention, MoE). C'est exactement ce que le document M11.5 WP0 appelle « la migration du forward Clover vers le dispatch » — explicitement reportée à M11.6.

Les 6 nouveaux kernels sont des **opérations de support** pour cet adaptateur :
- `rms_norm_zero_centered` : layernorm Clover (input_layernorm, post_attention_layernorm, q_norm, k_norm)
- `attention_output_gate` : composition sigmoid+mul pour l'attention output gate
- `sigmoid` : gate du shared expert
- `mul` : opération générique (non utilisée dans le backend Clover actuel)

Aucun de ces kernels n'est dans le registre de dispatch M11.5 WP0 (8 kinds). Ils sont des ajouts nécessaires pour l'adaptateur de modèle M11.6.

---

## 4. Recommandation

### 4.1 Option retenue : séparation M11.5 / M11.6

**Conserver dans la branche de validation #76 :**
- `issue_76_g8_cuda_replay.rs` (harness G8.4)
- `hardware_m11_5_clover_primitives.rs` modifié (tests bit-exact)
- `docs/audits/scripts/issue-76-cuda-campaign.sh`
- `docs/audits/m11.5-rtx5090-hardware-validation.md`
- `docs/audits/issue-76-phase-a-scope-clarification.md` (ce document)

**Rattacher à une PR distincte M11.6 :**
- `CloverCudaBackend` (`crates/claymore-model-clover/src/cuda_backend.rs`)
- Les 6 nouveaux kernels/launchers (`attention_output_gate`, `mul`, `rms_norm_zero_centered`, `sigmoid`)
- Le fix tiling `linear()` (qui est dans le backend M11.6)
- Les modifications de `contracts.rs` pour les nouveaux `OpKind`
- Les modifications de `cuda.rs` et `cuda_tensor.rs` pour le dispatch des nouveaux ops

### 4.2 Conséquences sur les branches et PR

1. **PR #75 (M11.5)** : ne pas modifier. Elle contient déjà les 14 kernels et launchers nécessaires pour les 8 ops dispatchables + RoPE + attention FP32-scores.

2. **Branche #76 (validation)** : conserver le harness G8.4 et les tests de primitives. Le `CloverCudaBackend` est nécessaire pour exécuter le rejeu G8.4, mais il doit être clairement identifié comme un composant M11.6 emprunté pour la validation.

3. **Nouvelle PR M11.6** : créer une PR distincte pour le `CloverCudaBackend` et les 6 kernels. Cette PR dépend de #75 (les primitives M11.5) mais constitue un livrable fonctionnel indépendant.

### 4.3 Arbitrage nécessaire

Le propriétaire du dépôt doit décider :

- **Option A** : accepter que la branche #76 contienne des composants M11.6 empruntés pour la validation, avec une note explicite dans le rapport.
- **Option B** : exiger que la validation #76 se fasse uniquement sur le SHA exact de PR #75, sans le `CloverCudaBackend`. Dans ce cas, le rejeu G8.4 ne peut pas être exécuté (pas d'adaptateur de modèle), et la validation se limite aux primitives bit-exact.

**Recommandation :** Option A, avec une note explicite dans le rapport final indiquant que le `CloverCudaBackend` est un composant M11.6 emprunté pour la validation, et qu'une PR distincte M11.6 sera créée pour le rattacher formellement.

---

## 5. Dépendances pour reproduire les tests

### 5.1 Pour les primitives bit-exact (M11.5)

```bash
cargo test --release --locked -p claymore-memory --features cuda-driver \
  --test hardware_m11_5_clover_primitives -- --ignored --nocapture --test-threads 1
```

Dépendances : checkpoint non requis, dump non requis, GPU requis.

### 5.2 Pour le rejeu G8.4 (M11.6 emprunté)

```bash
CLAYMORE_M11_CHECKPOINT=/path/to/Clover-35B-A3B-Preview-4b0402b \
CLAYMORE_M11_G8_DIR=/path/to/g8-dumps/issue57-g8-2026-12-01 \
CLAYMORE_M11_G8_PASS_IDS=run-a,run-b \
CLAYMORE_M11_G8_PROTOCOL_SHA=53e7c53aacebd7c9d8dbff6a9a0bfceb5e793c09 \
CLAYMORE_M11_G8_BASE_SHA=d134681e37ab7246c051196580d87bd3e52fedfa \
CLAYMORE_M11_G8_OUT=<journal-cuda> \
CLAYMORE_M11_G8_CUDA_OUT=<journal-comparison> \
cargo test --release --locked -p claymore-model-clover --features cuda-driver \
  --test issue_76_g8_cuda_replay -- --ignored --nocapture --test-threads 1
```

Dépendances : checkpoint authentique G8.4, dump G8.1, GPU requis, `CloverCudaBackend` (M11.6).

---

## 6. Conclusion

Le `CloverCudaBackend` et les 6 nouveaux kernels sont des composants **M11.6** empruntés pour la validation #76. Ils ne font pas partie du périmètre M11.5 de PR #75.

La validation #76 peut être exécutée sur la branche actuelle, mais le rapport final doit clairement distinguer :
- les primitives M11.5 (bit-exact, dans le périmètre de PR #75) ;
- l'adaptateur de modèle M11.6 (rejeu G8.4, hors périmètre de PR #75).

Une PR distincte M11.6 devra être créée pour rattacher formellement le `CloverCudaBackend` et les 6 kernels.
