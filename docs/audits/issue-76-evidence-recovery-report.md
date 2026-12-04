# Issue #76 — Rapport de restitution des preuves de campagne

- **Date :** 2026-12-05
- **Dépôt :** `zenhit777/Claymore`
- **Branche :** `feat/issue-76-cuda-hardware-validation`
- **SHA autorisé :** `1eeef7560bdd85c1d83d6d669c9589a6c8703d83`
- **SHA récupéré :** `1eeef7560bdd85c1d83d6d669c9589a6c8703d83` ✅
- **Verdict du rapport :** **PARTIAL** — les preuves sont authentiques et cohérentes, mais l'emplacement initial des journaux G8.4 était incorrect.

---

## 1. Fichiers retrouvés

### 1.1 Campagne finale (2026-12-04T21:33:41Z — SHA autorisé)

**Emplacement final :** `docs/audits/logs/issue-76-campaign-final/`

| # | Fichier | Taille | SHA-256 |
|---|---|---|---|
| 1 | `campaign-output.log` | 387 902 | `aed4fc0af...` |
| 2 | `clover-repro.ptx` | 471 255 | `5f5f13b4a...` |
| 3 | `issue-76-2026-12-04T21-33-41Z-00-nvidia-smi-compute-apps.log` | 0 | `e3b0c4429...` |
| 4 | `issue-76-2026-12-04T21-33-41Z-00-nvidia-smi-query.log` | 198 | `07eb79afb...` |
| 5 | `issue-76-2026-12-04T21-33-41Z-00-nvidia-smi.log` | 1 781 | `a27776245...` |
| 6 | `issue-76-2026-12-04T21-33-41Z-01-build.log` | 1 288 | `0a6d281aa...` |
| 7 | `issue-76-2026-12-04T21-33-41Z-01-checkpoint-sha256.log` | 1 091 | `3e98cf188...` |
| 8 | `issue-76-2026-12-04T21-33-41Z-01-provenance.log` | 2 173 | `e4ae3e073...` |
| 9 | `issue-76-2026-12-04T21-33-41Z-01-ptx-regen-sha256.log` | 287 | `fa4b19b7c...` |
| 10 | `issue-76-2026-12-04T21-33-41Z-01-ptx-regen.log` | 0 | `e3b0c4429...` |
| 11 | `issue-76-2026-12-04T21-33-41Z-02-clover-primitives.log` | 14 762 | `6962e98a6...` |
| 12 | `issue-76-2026-12-04T21-33-41Z-03-cuda-memory.log` | 2 700 | `8bfd78bed...` |
| 13 | `issue-76-2026-12-04T21-33-41Z-03-cuda-tensor.log` | 5 201 | `aaf8068d2...` |
| 14 | `issue-76-2026-12-04T21-33-41Z-04-g8-cuda-journal.json` | 752 355 | `2dfd3ae56...` |
| 15 | `issue-76-2026-12-04T21-33-41Z-04-g8-cuda-replay.log` | 115 779 | `475aaaadf...` |
| 16 | `issue-76-2026-12-04T21-33-41Z-04-g8-cuda-vs-cpu-journal.json` | 632 302 | `a9e5a72c1...` |
| 17 | `issue-76-2026-12-04T21-33-41Z-05-g8-cpu-journal.json` | 3 116 724 | `f68d8eadb...` |
| 18 | `issue-76-2026-12-04T21-33-41Z-05-g8-cpu-replay.log` | 241 066 | `1a71b7853...` |
| 19 | `issue-76-2026-12-04T21-33-41Z-06-compute-apps-failure-post.log` | 41 | `cae79969c...` |
| 20 | `issue-76-2026-12-04T21-33-41Z-06-nvidia-smi-failure-post.log` | 1 781 | `5f9f85d27...` |

**Total : 20 fichiers de campagne + 1 manifeste SHA-256 = 21 fichiers.**

### 1.2 Fichiers manquants

**Aucun fichier de campagne n'est manquant.** Les 14 catégories demandées dans la mission sont toutes couvertes :

| # | Catégorie attendue | Fichier | Statut |
|---|---|---|---|
| 1 | Préflight GPU | `00-nvidia-smi.log`, `00-nvidia-smi-query.log`, `00-nvidia-smi-compute-apps.log` | ✅ |
| 2 | Provenance | `01-provenance.log` | ✅ |
| 3 | Checkpoint SHA-256 | `01-checkpoint-sha256.log` | ✅ |
| 4 | PTX | `clover-repro.ptx`, `01-ptx-regen-sha256.log`, `01-ptx-regen.log` | ✅ |
| 5 | Tests Clover | `02-clover-primitives.log` | ✅ |
| 6 | Tests mémoire | `03-cuda-memory.log` | ✅ |
| 7 | Tests tensor | `03-cuda-tensor.log` | ✅ |
| 8 | Log G8.4 CUDA | `04-g8-cuda-replay.log` | ✅ |
| 9 | Journal JSON G8.4 CUDA | `04-g8-cuda-journal.json` | ✅ |
| 10 | Journal JSON CPU/CUDA | `04-g8-cuda-vs-cpu-journal.json` | ✅ |
| 11 | Log G8.4 CPU | `05-g8-cpu-replay.log`, `05-g8-cpu-journal.json` | ✅ |
| 12 | Postflight GPU | `06-nvidia-smi-failure-post.log`, `06-compute-apps-failure-post.log` | ✅ |
| 13 | Logs Xid/NVRM | Absents — aucun Xid/NVRM détecté durant la campagne | N/A |
| 14 | Manifeste SHA-256 | `issue-76-campaign-final.sha256` | ✅ (créé) |

### 1.3 Ancienne campagne (pré-correctif, 2026-12-04T12:53:17Z)

Les journaux de la première campagne (avec le bug de tiling `linear()`) sont également présents dans `docs/audits/logs/issue-76-campaign-2026-12-04T12-53-17Z/` :
- `04-g8-cuda-journal.json` — verdict `G8.4 NOT satisfied`, 280/680 hors tolérance
- `04-g8-cuda-vs-cpu-journal.json` — worst_cpu_cuda_rel_l2 = 3.907820

Ces fichiers sont conservés **intacts** comme témoignage de l'état pré-correctif.

---

## 2. Vérification d'intégrité

### 2.1 Journaux G8.4 (campagne finale)

**Journal CUDA (`04-g8-cuda-journal.json`) :**

| Champ | Valeur | Vérification |
|---|---|---|
| `code_sha` | `1eeef7560bdd85c1d83d6d669c9589a6c8703d83` | ✅ correspond à l'autorisation |
| `pass_ids` | `["run-a", "run-b"]` | ✅ |
| `protocol_sha` | `53e7c53aacebd7c9d8dbff6a9a0bfceb5e793c09` | ✅ |
| `base_sha` | `d134681e37ab7246c051196580d87bd3e52fedfa` | ✅ |
| Lignes | 1 400 (toutes métriques) | ✅ |
| Paires gated | **680** | ✅ |
| Hors tolérance | **0** | ✅ |
| worst_rel_l2 | `0.003992537519959103` | ✅ |
| bound | `0.0078125` (2⁻⁷) | ✅ |
| verdict | `G8.4 satisfied` | ✅ |

**Journal CPU/CUDA (`04-g8-cuda-vs-cpu-journal.json`) :**

| Champ | Valeur | Vérification |
|---|---|---|
| Paires | 1 400 | ✅ |
| worst_cpu_cuda_rel_l2 | `0.0` | ✅ CPU et CUDA identiques |

**Journal CPU (`05-g8-cpu-journal.json`) :**

| Champ | Valeur | Vérification |
|---|---|---|
| Paires gated | 1 400 | ✅ |
| Hors tolérance | 0 | ✅ |
| worst_rel_l2 | `0.003992537519959103` | ✅ identique au CUDA |
| verdict | `G8.4 satisfied` | ✅ |

### 2.2 Checkpoint

**30/30 fichiers vérifiés OK** (2 config + 2 GDN + 26 shards). Le log `01-checkpoint-sha256.log` liste chaque fichier individuellement avec le statut `OK`.

### 2.3 Tests matériels

| Test | Résultat | Sortie brute | Code retour |
|---|---|---|---|
| Primitives Clover | 16/16 PASS (0 ULP) | `02-clover-primitives.log` | 0 |
| Mémoire CUDA | 17/17 PASS | `03-cuda-memory.log` | 0 |
| Tensor CUDA | 19/19 PASS | `03-cuda-tensor.log` | 0 |

**Distinction M11.5 / M11.6 :**
- Les 16 tests de primitives couvrent les 8 ops dispatchables M11.5 + les 4 nouvelles ops M11.6 (`rms_norm_zero_centered`, `attention_output_gate`, `sigmoid`, `mul`)
- La `manifest_dir` du test référence le crate `claymore-memory` (M11.5) et le dispatch est activé par `--features cuda-driver`

### 2.4 Postflight

- **Horodatage :** `Fri Dec 4 22:58:31 2026` — cohérent avec la campagne (21:33–22:58 UTC)
- **VRAM :** 1 694 MiB utilisée (Xwayland uniquement) — aucune allocation résiduelle
- **Processus compute :** aucun

---

## 3. Réconciliation du chemin et de la chronologie

### 3.1 Emplacement réel des journaux G8.4

**Cause racine :** le harness de test `issue_76_g8_cuda_replay.rs` écrit les journaux JSON via `env_path("CLAYMORE_M11_G8_OUT")`, qui résout le chemin relativement au **working directory du processus de test**. Quand `cargo test` s'exécute, le working directory est le répertoire du crate (`crates/claymore-model-clover/`).

Le script de campagne passait un chemin relatif (`docs/audits/logs/issue-76-campaign-final/...`). Le script s'exécute depuis la racine du dépôt, mais `cargo test` exécute les tests depuis le répertoire du crate. Résultat :
- **Fichiers écrits dans :** `crates/claymore-model-clover/docs/audits/logs/issue-76-campaign-final/`
- **Fichiers attendus dans :** `docs/audits/logs/issue-76-campaign-final/`

### 3.2 Pourquoi les fichiers sont absents du rapport initial

Le rapport final référençait `docs/audits/logs/issue-76-campaign-final/` pour les journaux JSON, mais ils étaient réellement dans `crates/claymore-model-clover/docs/audits/logs/issue-76-campaign-final/`. Le script de campagne écrivait les journaux texte (via `tee`) depuis la racine, mais les journaux JSON du harness (écrits par le test Rust) utilisaient un chemin relatif résolu depuis le crate.

**Correction :** les 5 journaux JSON ont été déplacés vers `docs/audits/logs/issue-76-campaign-final/` (commit `8c01733`). Les fichiers texte étaient déjà au bon endroit.

### 3.3 `06-nvidia-smi-failure-post.log` vs `06-nvidia-smi-post.log`

Le script de campagne produit :
- `06-nvidia-smi-post.log` en cas de **succès**
- `06-nvidia-smi-failure-post.log` en cas d'**échec** (exit code ≠ 0)

La campagne s'est terminée avec le code de retour 101 (à cause du test préexistant `g8_5_full_graph_natural_vs_injected` qui échoue car `CLAYMORE_M11_G85_OUT` n'était pas défini). Le script a donc correctement écrit le fichier `-failure-post`.

Le rapport initial mentionnait ce fichier comme artefact de postflight sans expliquer la cause du code de retour non nul.

### 3.4 Horodatages

| Période | Fichiers | Horodatage mtime |
|---|---|---|
| 22:33 | Préflight | 22:33:41–22:33:42 |
| 22:34 | Provenance, checkpoint, PTX, build | 22:34:47–22:34:58 |
| 22:35 | Primitives, mémoire, tensor | 22:35:04–22:35:17 |
| 22:40 | G8.4 CUDA + journaux JSON | 22:40:41–22:40:42 |
| 22:58 | G8.4 CPU, postflight, output | 22:58:31 |

Les horodatages sont **cohérents** avec la période annoncée (21:33–22:58 UTC).

### 3.5 SHA du code

Le SHA inscrit dans les journaux JSON est `1eeef7560bdd85c1d83d6d669c9589a6c8703d83` — **correspond exactement** au SHA de l'autorisation.

---

## 4. Écarts identifiés

### 4.1 Écart de chemin (corrigé)

| Rapport initial | Réalité | Impact |
|---|---|---|
| Journaux JSON dans `docs/audits/logs/` | Écrits dans `crates/claymore-model-clover/docs/audits/logs/` | Les fichiers étaient inaccessibles depuis GitHub. **Corrigé** par le commit de récupération. |

### 4.2 Test G8.5 non lié

Le test `g8_5_full_graph_natural_vs_injected` (fichier préexistant `issue_57_g8_forced_layer.rs`) échoue avec le code 101 car `CLAYMORE_M11_G85_OUT` n'est pas défini. Ce test **n'est pas dans le périmètre de l'issue #76**. Il explique le suffixe `failure-post` sur les fichiers de postflight et le code de retour non nul du script.

### 4.3 Absence de fichier `--logs.sha256`

Le script de campagne produit un manifeste SHA-256 des logs via `sha256sum ./* > "issue-76-$STAMP-logs.sha256"`. Ce fichier n'était pas présent dans les artefacts — il a été généré lors de la restitution (`issue-76-campaign-final.sha256`). Le script s'est arrêté avant cette étape à cause du test G8.5.

### 4.4 Date du commentaire d'autorisation

Le propriétaire a confirmé que la date saisie dans son commentaire d'autorisation était erronée. La date effective est le **4 décembre 2026 à 21:30 UTC**. L'autorisation porte bien sur le SHA `1eeef7560bdd85c1d83d6d669c9589a6c8703d83`.

### 4.5 `--logs.sha256` vs `issue-76-campaign-final.sha256`

Le fichier de manifeste généré lors de la restitution utilise un nom différent du format du script (`issue-76-campaign-final.sha256` vs `issue-76-$STAMP-logs.sha256`). C'est cohérent car il a été généré manuellement après consolidation, pas par le script.

---

## 5. Cohérence globale

| Aspect | Statut |
|---|---|
| Les fichiers sont originaux (non régénérés) | ✅ mtime avant le commit de récupération |
| Le SHA du code correspond | ✅ `1eeef756...` dans les journaux |
| Le checkpoint est authentique | ✅ 30/30 vérifiés |
| Le PTX est reproductible | ✅ bit-exact |
| Les 680 paires gated sont présentes | ✅ dans le journal JSON |
| Le verdict est cohérent | ✅ 0 hors tolérance, worst = 3.99e-3 < bound 7.81e-3 |
| CPU et CUDA sont identiques | ✅ worst_cpu_cuda_rel_l2 = 0.0 |
| Les tests matériels sont PASS | ✅ 16/16 + 17/17 + 19/19 |
| Le postflight est cohérent | ✅ aucune allocation résiduelle |
| Les journaux de l'ancienne campagne (bug) sont préservés | ✅ 280/680 NOT satisfied intact |

---

## 6. Verdict de restitution

**PARTIAL** — les preuves originales sont authentiques et cohérentes, mais :

- L'emplacement initial des journaux G8.4 était incorrect (chemin relatif résolu depuis le crate, pas la racine). **Corrigé** par le commit `8c01733`.
- Le fichier manifeste SHA-256 du script n'avait pas été généré (le script s'est arrêté avant l'étape 8 à cause du test G8.5). **Généré** lors de la restitution.
- Le code de retour non nul de la campagne n'était pas expliqué dans le rapport initial (causé par un test préexistant hors périmètre).

**Aucune donnée n'a été modifiée, régénérée ou reconstruite.** Tous les fichiers proviennent de la campagne du 4 décembre 2026.
