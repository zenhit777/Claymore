# Issue #76 — Clarification du rattachement M11.5 / M11.6

- **Révision :** 2 — audit développeur principal, 2026-12-05
- **Dépôt :** `zenhit777/Claymore`
- **Branche de validation :** `feat/issue-76-cuda-hardware-validation`
- **PR M11.5 :** #75 — `feat/issue-52-m11-5-clover-cuda`
- **Issue de validation :** #76
- **SHA exact de la campagne matérielle :** `1eeef7560bdd85c1d83d6d669c9589a6c8703d83`
- **HEAD PR #75 audité :** `7e8cb1bd4748d46b83d28e323c519103ee250192`

> Cette révision corrige et remplace les formulations imprécises de la révision initiale du 2026-12-04, notamment le décompte « six kernels/launchers », la description des OpKind et le classement des tests matériels. Elle ne modifie aucun code ni aucun résultat de campagne.

---

## 1. Comparaison exacte des références

La comparaison GitHub entre le HEAD de PR #75 (`7e8cb1b…`) et le SHA autorisé de campagne (`1eeef756…`) retourne :

| Propriété | Résultat |
|---|---:|
| Statut | `diverged` |
| Ancêtre commun | `f86ab6ce95d9c164f68b3defe0e4f45608055b72` |
| Commits propres au SHA de campagne | 13 |
| Commits propres au HEAD PR #75 | 2 |
| Fichiers concernés par la comparaison | 23 |

La campagne n'a donc pas été exécutée sur le HEAD de PR #75. Les différences touchent du code exécutable, les contrats de dispatch, le PTX, les tests et le backend de modèle ; elles ne peuvent pas être réduites à de la documentation ou à des journaux.

### 1.1 Contenu M11.5 déjà présent dans PR #75

Le HEAD de PR #75 contient :
- les 8 opérations du registre M11.5 WP0 ;
- les kernels complémentaires `rotary_embed_partial` et `attention_fp32_scores`, prévus pour la couverture moteur/PTX, sans migration du forward modèle ;
- les launchers et contrats correspondants ;
- les tests CPU/CI et de provenance PTX ;
- aucun `CloverCudaBackend` et aucun harness de rejeu G8.4 CUDA intégré.

Le nombre « 14 kernels » employé dans la description de PR #75 compte les variantes/symboles CUDA du périmètre initial ; il ne signifie pas 14 OpKind ni un forward complet du modèle.

Références de périmètre :
- `docs/audits/m11.5-clover-cuda-provenance.md`
- `docs/audits/m11.5-wp0-dispatch-registry.md`

Le registre WP0 documente explicitement **8 kinds** et précise que la migration du forward Clover vers le dispatch reste en M11.6.

### 1.2 Changements fonctionnels supplémentaires présents sur la branche de campagne

La comparaison identifie notamment les fichiers suivants comme modifiés ou ajoutés par rapport au HEAD PR #75 :

| Fichier | Changement observé | Attribution |
|---|---|---|
| `crates/claymore-model-clover/src/cuda_backend.rs` | Adaptateur CUDA du graphe Clover, ajouté | M11.6 |
| `crates/claymore-model-clover/src/lib.rs` | Export du backend CUDA | M11.6 |
| `crates/claymore-model-clover/Cargo.toml` | Feature `cuda-driver` et cible du harness G8.4 | M11.6 / #76 |
| `crates/claymore-model-clover/tests/issue_76_g8_cuda_replay.rs` | Harness de rejeu G8.4 CUDA/CPU, ajouté | #76 ; utilise le backend M11.6 |
| `crates/claymore-cuda/kernels/clover.cu` | Quatre familles d'opérations supplémentaires, en F32/BF16 | M11.6 |
| `crates/claymore-cuda/src/compute.rs` | Chargement et launchers des quatre familles supplémentaires | M11.6 |
| `crates/claymore-cuda/src/kernels/clover.ptx` et manifeste | PTX régénéré et provenance actualisée | Artefact de code de la branche de campagne |
| `crates/claymore-tensor/src/contracts.rs` | Nouveaux `OpKind`, `TensorOp`, signatures et capacités | M11.6 |
| `crates/claymore-memory/src/cuda.rs` | Dispatch CUDA des nouvelles opérations | M11.6 |
| `crates/claymore-memory/src/cuda_tensor.rs` | Capacités et tâches tensor correspondantes | M11.6 |
| `crates/claymore-memory/tests/hardware_m11_5_clover_primitives.rs` | Tests matériels M11.5 et tests supplémentaires M11.6 | Mixte ; voir §4 |
| `crates/claymore-tensor/src/contracts.rs` | Contrats supplémentaires pour les opérations hors WP0 | M11.6 |

Les autres différences comprennent la configuration CI, la provenance de kernels, le fix de tiling `linear()`, le script et les documents de campagne, ainsi que les artefacts historiques. Le détail exhaustif des statistiques est disponible dans la comparaison GitHub entre les deux SHA.

---

## 2. Décompte exact des opérations supplémentaires

La révision initiale parlait de « six kernels/launchers » et n'énumérait que deux launchers. C'était incomplet.

La branche de campagne ajoute **quatre familles d'opérations**, chacune avec une variante F32 et une variante BF16, ainsi que leur launcher CUDA :

| Famille | Symboles CUDA | Launcher dans `compute.rs` | Usage constaté dans le backend |
|---|---|---|---|
| `rms_norm_zero_centered` | `claymore_rms_norm_zero_centered_f32/_bf16` | `rms_norm_zero_centered` | Oui — normalisations Clover |
| `attention_output_gate` | `claymore_attention_output_gate_f32/_bf16` | `attention_output_gate` | Oui — gate de sortie attention |
| `sigmoid` | `claymore_sigmoid_f32/_bf16` | `sigmoid` | Oui — gate du shared expert |
| `mul` | `claymore_mul_f32/_bf16` | `mul` | Pas d'utilisation directe identifiée dans le backend actuel |

Il s'agit donc de **4 familles**, **8 symboles de kernels** (F32/BF16) et **4 launchers**, et non de six éléments au total.

Le backend appelle explicitement `TensorOp::RmsNormZeroCentered`, `TensorOp::AttentionOutputGate` et `TensorOp::Sigmoid`. L'opération `Mul` est ajoutée au moteur/dispatch mais son utilisation directe dans le backend n'a pas été identifiée dans le code audité.

### 2.1 Pourquoi ces opérations sont M11.6 et non M11.5 WP0

Le registre M11.5 WP0 énumère 8 kinds : GDN gates, causal conv SiLU, block conv SiLU, recurrent commit, block preview, RMSNorm-SiLU-Gate, SiLU-Mul-Up et RouterTopK Clover.

Les quatre familles ci-dessus ne figurent pas dans cette liste contractuelle M11.5. Elles apparaissent dans la branche de campagne comme nouvelles opérations de dispatch et comme dépendances du backend de modèle. Leur présence dans `contracts.rs`, `cuda.rs` et `cuda_tensor.rs` de la branche de campagne ne les transforme pas rétroactivement en livrables de PR #75.

**Point important :** le document de provenance de PR #75 indiquant qu'`attention_output_gate` n'a pas d'`OpKind` décrit bien le périmètre du HEAD PR #75. Sur la branche de campagne, un `OpKind::AttentionOutputGate` a depuis été ajouté. Il faut donc distinguer les deux arbres de code au lieu de présenter ces deux constats comme contradictoires.

---

## 3. Rattachement du backend

### 3.1 `CloverCudaBackend`

Le backend de `crates/claymore-model-clover/src/cuda_backend.rs` orchestre les opérations CUDA pour le forward Clover et la gestion des poids/activations. Il constitue précisément la migration du forward Clover vers le dispatch, reportée en M11.6 par le registre WP0.

**Attribution : M11.6.** Il ne doit pas être présenté comme un composant livré par PR #75.

Le backend est toutefois utilisé par le harness G8.4 de l'issue #76. Son inclusion dans la branche de campagne est donc nécessaire à la reproductibilité du rejeu exécuté sur cette branche ; cela ne change pas son rattachement fonctionnel.

### 3.2 Fix de tiling `linear()`

Le correctif `scatter_projection_tile` / projection tuilée concerne le chemin de projection du backend intégré. Il est nécessaire au comportement de ce backend et à son rejeu G8.4, mais il n'appartient pas aux huit primitives du registre M11.5 WP0.

**Attribution : M11.6**, à rattacher au livrable du backend, avec ses tests propres. Ne pas l'utiliser comme preuve que le HEAD de PR #75 a été corrigé ou validé.

### 3.3 Harness G8.4

`issue_76_g8_cuda_replay.rs` est un outil de validation de l'issue #76. Il utilise le backend intégré M11.6 pour rejouer le chemin modèle G8.4 ; il n'est pas une fonctionnalité M11.5 de PR #75.

**Attribution : #76 (validation)**, dépendance technique : backend M11.6 emprunté.

---

## 4. Classement des tests matériels de `hardware_m11_5_clover_primitives.rs`

Le fichier et les noms de tests sont mixtes. Le préfixe `hw_m11_5_` ne suffit pas à prouver que chaque test appartient au périmètre M11.5.

| Tests | Nombre | Attribution |
|---|---:|---|
| `01` à `09` et `11` — huit primitives WP0, identité dispatch et continuation récurrente | 10 | M11.5 |
| `12` — RoPE partielle ; `13` — attention FP32 scores | 2 | Couverture moteur/PTX hors forward, classée M11.6 dans la provenance M11.5 |
| `14` — RMSNorm zero-centered ; `15` — attention output gate ; `16` — sigmoid ; `17` — mul | 4 | M11.6 |

Ainsi, les **16 tests matériels ignorés** de ce fichier ne sont pas 16 validations M11.5. La ventilation fonctionnelle est **10 M11.5 + 6 hors périmètre M11.5**.

Le test `10_refusals_without_gpu` n'est pas un test matériel ignoré : il vérifie des refus de dispatch sans allouer de contexte GPU et relève du contrôle logiciel/CI.

Les résultats 16/16, 17/17 et 19/19 des trois groupes de campagne doivent également rester séparés :
- primitives : groupe mixte décrit ci-dessus ;
- mémoire : orchestrateur matériel partagé et couverture mémoire préexistante ;
- tensor : couverture tensor préexistante, notamment M8/M8-BF16.

Il est incorrect d'additionner ces résultats et de les présenter comme 52 validations propres à M11.5.

---

## 5. Séparation des preuves et portée du résultat G8.4

Le rejeu G8.4 matériel a été exécuté sur le SHA autorisé `1eeef7560bdd85c1d83d6d669c9589a6c8703d83`, qui contient le backend M11.6 et les opérations supplémentaires décrites ci-dessus.

Les journaux finaux restaurés et recalculés démontrent, pour ce SHA :
- CUDA : 680 comparaisons gated, 0 hors borne, pire `rel_l2 = 3.992537519959103e-3`, borne `7.8125e-3` ;
- CPU : 1 400 comparaisons gated, 0 hors borne ;
- CPU/CUDA : 1 400 paires, pire `rel_l2 = 0.0`.

Cela constitue une preuve G8.4 ciblée sur le code exact de campagne. Cela ne valide pas le HEAD de PR #75, puisque les deux références divergent et que le backend utilisé par le rejeu n'existe pas dans ce HEAD.

Par ailleurs, le statut global de campagne reste **PARTIAL** : le script s'est arrêté à l'étape G8.5 avec le code 101 ; les artefacts postflight de succès, le journal Xid/NVRM de campagne et le manifeste natif complet n'ont pas été produits. Le PASS ciblé de G8.4 ne doit pas être transformé en PASS global de campagne.

---

## 6. Décision de rattachement recommandée

### À conserver sur la branche de validation #76

- `issue_76_g8_cuda_replay.rs` et ses contrats de rejeu ;
- les tests matériels M11.5 et les tests hors périmètre, en documentant leur ventilation ;
- script de campagne, rapports d'audit et preuves brutes ;
- les composants M11.6 nécessaires pour reproduire le rejeu sur le SHA historique, identifiés explicitement comme dépendances empruntées.

La branche de validation doit rester reproductible et ne doit pas être réécrite pour faire disparaître les composants qui ont réellement servi à la campagne déjà exécutée.

### À rattacher à un livrable M11.6 distinct

- `CloverCudaBackend` et son export ;
- les quatre familles `rms_norm_zero_centered`, `attention_output_gate`, `sigmoid` et `mul`, leurs kernels F32/BF16, launchers et contrats ;
- les ajouts de dispatch dans `contracts.rs`, `cuda.rs` et `cuda_tensor.rs` ;
- le fix de tiling `linear()` et ses tests ;
- le forward intégré Clover et les tests de bout en bout correspondants.

Ce livrable devra être comparé à PR #75 et dépendre explicitement des primitives M11.5, sans faire passer le SHA de campagne pour le HEAD de PR #75.

### PR #75

PR #75 reste le livrable M11.5 des huit opérations WP0 et de la couverture moteur/PTX complémentaire déjà déclarée dans sa description. La campagne #76 ne constitue pas une validation matérielle du SHA exact de cette PR.

Aucun changement de statut, demande de review ou fusion n'est impliqué par cette clarification.

---

## 7. Conclusion

Le rattachement correct est le suivant :

- **M11.5 / PR #75 :** huit opérations WP0, leurs kernels/launchers/contrats, plus la couverture PTX complémentaire explicitement documentée ;
- **M11.6 :** backend de forward Clover, quatre familles d'opérations supplémentaires, leur intégration au dispatch et le fix de tiling du backend ;
- **Issue #76 :** harness, campagne, preuves et audit. Le rejeu G8.4 de #76 emprunte le backend M11.6 ;
- **Résultat matériel :** G8.4 ciblé démontré sur `1eeef756…`, mais campagne globale PARTIAL et aucune validation matérielle du HEAD PR #75.

Cette séparation est fondée sur les contrats WP0, les symboles CUDA, les OpKind réellement présents dans chaque arbre, les appels du backend, les noms et le contenu des tests, ainsi que la comparaison des deux SHA — et non sur les seuls noms de fichiers ou préfixes de tests.
