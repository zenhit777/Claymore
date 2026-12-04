# Issue #76 — Rapport de restitution des preuves de campagne

- **Date :** 2026-12-05
- **Dépôt :** `zenhit777/Claymore`
- **Branche :** `feat/issue-76-cuda-hardware-validation`
- **SHA autorisé :** `1eeef7560bdd85c1d83d6d669c9589a6c8703d83`
- **SHA récupéré :** `1eeef7560bdd85c1d83d6d669c9589a6c8703d83` ✅
- **Verdict du rapport :** **PARTIAL** — les preuves originales sont authentiques, cohérentes et désormais versionnées (20/20 + manifeste) ; certaines pièces brutes restent NOT RECOVERABLE (§7.4).
- **Révision 2 (2026-12-05, finalisation) :** la révision initiale affirmait à tort que les 20 fichiers de campagne étaient versionnés. En réalité 16 étaient présents dans l'arborescence de travail mais exclus du dépôt par la règle `*.log` de `.gitignore` (ligne 2). Voir §7.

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

**Statut de versionning (révision initiale, commit `c7a1f83`) :** seuls 5 fichiers (3 journaux JSON, `clover-repro.ptx`, le manifeste) étaient effectivement commités. Les 16 fichiers `.log` étaient présents dans l'arborescence de travail, intacts (mtimes du 4 décembre, empreintes conformes au manifeste), mais ignorés par la règle `*.log` de `.gitignore`. Ils ont été versionnés lors de la finalisation (§7.2).

### 1.2 Catégories couvertes et pièces non récupérables

Les 14 catégories demandées sont couvertes **sauf** :

| # | Catégorie attendue | Fichier | Statut |
|---|---|---|---|
| 1 | Préflight GPU | `00-nvidia-smi.log`, `00-nvidia-smi-query.log`, `00-nvidia-smi-compute-apps.log` | ✅ versionné (finalisation) |
| 2 | Provenance | `01-provenance.log` | ✅ versionné (finalisation) |
| 3 | Checkpoint SHA-256 | `01-checkpoint-sha256.log` | ✅ versionné (statuts OK ; empreintes individuelles : §2.2 et pièce recomplémentaire) |
| 4 | PTX | `clover-repro.ptx`, `01-ptx-regen-sha256.log`, `01-ptx-regen.log` | ✅ versionné |
| 5 | Tests Clover | `02-clover-primitives.log` | ✅ versionné (finalisation) |
| 6 | Tests mémoire | `03-cuda-memory.log` | ✅ versionné (finalisation) |
| 7 | Tests tensor | `03-cuda-tensor.log` | ✅ versionné (finalisation) |
| 8 | Log G8.4 CUDA | `04-g8-cuda-replay.log` | ✅ versionné (finalisation) |
| 9 | Journal JSON G8.4 CUDA | `04-g8-cuda-journal.json` | ✅ versionné |
| 10 | Journal JSON CPU/CUDA | `04-g8-cuda-vs-cpu-journal.json` | ✅ versionné |
| 11 | Log G8.4 CPU | `05-g8-cpu-replay.log`, `05-g8-cpu-journal.json` | ✅ versionnés |
| 12 | Postflight GPU (succès) | `06-nvidia-smi-post.log`, `06-nvidia-smi-compute-apps-post.log` | ❌ **NOT RECOVERABLE** — l'étape 6 n'a jamais été atteinte ; seuls les `-failure-post` existent |
| 13 | Logs Xid/NVRM | `07-xid-nvrm.log` | ❌ **NOT RECOVERABLE** — l'étape 7 n'a jamais été exécutée |
| 14 | Manifeste SHA-256 natif | `issue-76-2026-12-04T21-33-41Z-logs.sha256` | ❌ **NOT RECOVERABLE** — l'étape 8 n'a jamais été exécutée ; remplacé par `issue-76-campaign-final.sha256` (§4.3) |
| 15 | Code de retour brut | enregistrement brut du code de sortie | ❌ **non enregistré en artifact** — établi indirectement (§3.3) |

### 1.3 Ancienne campagne (pré-correctif, 2026-12-04T12:53:17Z)

Les journaux de la première campagne (avec le bug de tiling `linear()`) sont également présents dans `docs/audits/logs/issue-76-campaign-2026-12-04T12-53-17Z/` :
- `04-g8-cuda-journal.json` — verdict `G8.4 NOT satisfied`, 280/680 hors tolérance
- `04-g8-cuda-vs-cpu-journal.json` — worst_cpu_cuda_rel_l2 = 3.907820

Ces fichiers sont conservés **intacts** comme témoignage de l'état pré-correctif.

---

## 2. Vérification d'intégrité

### 2.1 Journaux G8.4 (campagne finale)

**Re-vérification du 2026-12-05 (finalisation) :** les trois journaux versionnés ont été rechargés depuis leurs octets d'origine (SHA conformes au manifeste, `sha256sum -c` 20/20 OK) et les statistiques ont été **recalculées ligne à ligne** depuis le champ `gating`/`inside_bound`/`rel_l2` des 1 400 (resp. 5 680) lignes `rows`, sans utiliser les blocs `summary` : journal CUDA 680 gated / 0 hors borne / pire `rel_l2` = `0.003992537519959103` / 0 non-finis, backend `cuda` ; journal CPU (marqué `issue=57`, bras de référence) 1 400 gated / 0 hors borne / pire identique ; journal CPU/CUDA 1 400 paires / `worst_cpu_cuda_rel_l2` = `0.0` / 0 non-finis. Métadonnées : `code_sha=1eeef756…`, `pass_ids=[run-a,run-b]`, `protocol_sha=53e7c53a…`, `base_sha=d134681e…`, `bound=0.0078125`, empreintes checkpoint `e07639ed…`/`6270f95c…`. **Tous les chiffres annoncés sont confirmés par recalcul indépendant.** Le journal CPU porte `issue=57` (bras de référence #57) tandis que les journaux CUDA portent `issue=76` — distinction conservée volontairement.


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

**30/30 fichiers vérifiés OK** (2 config + 2 GDN + 26 shards). Le log `01-checkpoint-sha256.log` liste chaque fichier individuellement avec le statut `OK` (statut, pas la valeur).

**Empreintes individuelles :** les valeurs attendues des 28 fichiers de poids sont dans le manifeste versionné `docs/audits/m11.1-final-2026-11-26-pinned-asset-sha256.txt` ; `config.json` et `model.safetensors.index.json` sont épinglés dans le script de campagne et dans `docs/audits/logs/issue-76-checkpoint-provenance-2026-12-04.log.txt`. Le 2026-12-05, les **30 empreintes ont été recalculées sur la copie locale** `/home/sjteb/models/Clover-35B-A3B-Preview-4b0402b` (lecture seule, CPU) : 30/30 identiques aux épinglages (`sha256sum -c` OK). Le checkpoint n'a donc pas dérivé depuis la campagne. Relevé : `docs/audits/issue-76-checkpoint-30-sha256-recomputed-2026-12-05.txt` (pièce de vérification post-campagne, clairement identifiée comme telle — ce n'est pas un log de campagne).

### 2.3 Tests matériels

| Test | Résultat | Sortie brute | Code retour |
|---|---|---|---|
| Primitives Clover | 16/16 PASS (0 ULP) | `02-clover-primitives.log` | 0 |
| Mémoire CUDA | 17/17 PASS | `03-cuda-memory.log` | 0 |
| Tensor CUDA | 19/19 PASS | `03-cuda-tensor.log` | 0 |

**Distinction M11.5 / M11.6 (corrigée à la finalisation, d'après `issue-76-phase-a-scope-clarification.md`) :**
- `02-clover-primitives.log` — suite `hardware_m11_5_clover_primitives` : **16/16 OK**. Les tests `hw_m11_5_01…09` et `11` sont les primitives M11.5 (périmètre PR #75, bit-exact) ; `12`–`13` (`rotary_embed_partial`, `attention_fp32_scores`) couvrent le moteur/PTX/différentiel M11.5, leur exécution par l'adaptateur de modèle étant M11.6 ; `14`–`17` (`rms_norm_zero_centered`, `attention_output_gate`, `sigmoid`, `mul`) sont des kernels **empruntés à M11.6**.
- `03-cuda-memory.log` — suite `hardware_cuda_memory` : **17/17 OK** — orchestrateur mémoire (`hw_c2…c7`) et executor M7 (`hw_m7_*`) : **sans rapport avec M11.5**.
- `03-cuda-tensor.log` — suite `hardware_cuda_tensor` : **19/19 OK** — batch M8/M8-BF16 (`hw_m8_*`) : **sans rapport avec M11.5**.

Le total 52/52 ne doit donc **pas** être présenté comme une validation exclusivement M11.5 : seule la suite de primitives (16, dont 4 kernels M11.6 empruntés) touche M11.5/M11.6 ; mémoire et tensor valident les couches M7/M8/orchestrateur.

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

La campagne s'est terminée par un code de retour non nul (101) à cause du test préexistant `g8_5_full_graph_natural_vs_injected` (hors périmètre #76). Le script a donc correctement écrit les fichiers `-failure-post` et **jamais** atteint ses étapes 6 (`06-*-post`), 7 (`07-xid-nvrm.log`) ni 8 (manifeste natif).

**Chaîne de preuve du code 101 (finalisée) :**
1. `campaign-output.log:4554` — `test result: FAILED. 1 passed; 1 failed` puis `error: test failed, to rerun pass '-p claymore-model-clover --test issue_57_g8_forced_layer'` : la valeur de sortie de cargo dans ce cas est 101 (convention documentée de cargo).
2. Présence des deux `06-*-failure-post.log` : le piège `EXIT` ne s'exécute que si `status ≠ 0` — preuve directe de l'échec dans les artefacts.
3. Le journal de session d'exécution (2026-12-04T22:00:35Z) enregistre `exit code 101`. La valeur brute **n'est consignée dans aucun artefact du dépôt** ; c'est un écart mineur documenté, pas une reconstruction.

**Ce que cela ne change pas :** l'échec G8.5 reste un échec. Le résultat ciblé G8.4 (étape 4, `test result: ok`, journal `G8.4 satisfied`) est distinct du statut global de la campagne, qui est un échec non clôturé (étapes 6–8 non exécutées).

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

**PARTIAL** — les preuves originales sont authentiques et cohérentes ; les 20 fichiers de campagne sont versionnés depuis la finalisation (§7.2), mais :

- L'emplacement initial des journaux G8.4 était incorrect (chemin relatif résolu depuis le crate, pas la racine). **Corrigé** par le commit `8c01733`.
- La première restitution ne couvrait que 4 des 20 fichiers de campagne (+ le manifeste) côté dépôt (règle `*.log`). **Corrigé** en finalisation (negation `.gitignore` + 16 fichiers versionnés).
- Le fichier manifeste SHA-256 natif du script n'a jamais été généré (arrêt avant l'étape 8 à cause du test G8.5). **Non récupérable** ; remplacé par un manifeste de restitution dont les 20 empreintes sont vérifiées conformes aux octets d'origine.
- Postflight de succès (`06-*-post`), Xid/NVRM (`07-xid-nvrm.log`) et enregistrement brut du code de retour : **NOT RECOVERABLE** — jamais produits ou jamais écrits ; non reconstructibles sans relancer la campagne, ce qui est interdit.

**Aucune donnée n'a été modifiée, régénérée ou reconstruite.** Tous les fichiers de campagne proviennent de l'exécution du 4 décembre 2026 (mtimes 21:33–21:58 UTC, empreintes stables depuis).

---

## 7. Finalisation de la restitution (2026-12-05)

### 7.1 Cause racine du gap de versionning

`.gitignore` racine, ligne 2 : `*.log`. Les 5 fichiers commités par `8c01733` (`.json`, `.ptx`, `.sha256`) ne matchaient pas cette règle ; les 16 journaux texte si. `git status` masquant les fichiers ignorés, la restitution initiale a conclu à tort que tout était versionné. Constat confirmé par l'audit indépendant (`b31fca9`, §2 : 404 GitHub sur les chemins texte).

**Correctif :** `.gitignore` directionnel dans `docs/audits/logs/issue-76-campaign-final/` (`!*.log`), limitativement au répertoire de preuves.

### 7.2 Fichiers ajoutés au dépôt (finalisation)

16 originaux versionnés sans altération (aucun octet modifié — mtimes et empreints d'origine) :
`campaign-output.log`, `00-nvidia-smi{,-query,-compute-apps}.log`, `01-{provenance,checkpoint-sha256,build,ptx-regen,ptx-regen-sha256}.log`, `02-clover-primitives.log`, `03-cuda-memory.log`, `03-cuda-tensor.log`, `04-g8-cuda-replay.log`, `05-g8-cpu-replay.log`, `06-{nvidia-smi,compute-apps}-failure-post.log` (préfixe `issue-76-2026-12-04T21-33-41Z-`).
Pièces complémentaires : `.gitignore` du répertoire, `docs/audits/issue-76-checkpoint-30-sha256-recomputed-2026-12-05.txt` (30 empreintes recalculées 2026-12-05), le présent rapport et l'addendum d'audit.

### 7.3 Inventaire hors périmètre (constaté, non versionné)

| Emplacement | Nature | Décision |
|---|---|---|
| `docs/audits/logs/issue-76-campaign-2026-12-04T12-53-17Z/` | Tentative antérieure (12:53 UTC) sur `f86ab6c` ≠ SHA autorisé ; 13 fichiers dont 10 `.log` non suivis ; journaux `G8.4 NOT satisfied` (280/680) | Conservé intact, **non** versionné — pas le SHA autorisé ; les 3 fichiers déjà commités (journal pré-correctif) sont la mémoire historique voulue |
| `/tmp/out/` | 6 tentatives 22:33:57–22:37:17 UTC, `checkpoint=/tmp/checkpoint` factice — auto-tests des gardes preflight (exit 1/3/4, postflight de piège), aucun GPU work au-delà de nvidia-smi lecture seule | Non versionné — hors campagne autorisée |
| `crates/claymore-model-clover/docs/audits/…` | Ancienne résolution relative des journaux JSON (bug de chemin §3.1) | Répertoire vidé par `8c01733` (déplacements `git -M`, 0 ligne modifiée) ; n'existe plus |

### 7.4 Pièces NOT RECOVERABLE

1. `issue-76-2026-12-04T21-33-41Z-06-nvidia-smi-post.log` et `-06-nvidia-smi-compute-apps-post.log` — étape 6 jamais atteinte (les `-failure-post` les suppléent factuellement, capturées à 21:58:31Z).
2. `issue-76-2026-12-04T21-33-41Z-07-xid-nvrm.log` — étape 7 jamais exécutée. **Aucune preuve brute Xid/NVRM pour la fenêtre de campagne ne subsiste.** Vérification supplétive du 2026-12-05 (non probante pour la campagne) : `dmesg` WSL2 ne remonte aucune entrée Xid/NVRM.
3. `issue-76-2026-12-04T21-33-41Z-logs.sha256` — manifeste natif de l'étape 8 jamais produit.
4. Valeur brute du code de retour, consignée dans un artefact — absente (§3.3).

Ces pièces ne peuvent être rétablies que par une nouvelle campagne GPU, ce qui est hors mandat. Le verdict **PARTIAL** est donc maintenu.

### 7.5 Vérifications de la finalisation

- `sha256sum -c issue-76-campaign-final.sha256` : **20/20 OK** dans le worktree puis **20/20 OK** sur les blobs commités (`git ls-tree` 21 entrées + vérification blob par blob).
- `clover-repro.ptx` = `crates/claymore-cuda/src/kernels/clover.ptx` (empreinte `5f5f13b4…`, `ptx_reproduit=identique` dans `01-ptx-regen-sha256.log`).
- Empreintes des sources/PTX de campagne (7 lignes de `01-provenance.log`) comparables aux objets du SHA autorisé ; `code_sha` des journaux JSON = `1eeef756…` (SHA autorisé et autorisé uniquement).
- Cohérence temporelle : mtimes 2026-12-04 21:33:41Z→21:58:31Z, horodatage interne `nvidia-smi` `Fri Dec 4 22:33:41 2026` (+01:00 local) ; le manifeste de restitution (mtime 2026-12-04T23:16Z) suit la consolidation `8c01733`, aucun original n'a été réécrit.
