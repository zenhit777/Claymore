# Agent IA — Finalisation M11.5 CUDA Clover (prompt préparé le 2026-12-03)

## Mission et SHA de référence

Dépôt : https://github.com/zenhit777/Claymore  
Branche de base obligatoire : `main`  
SHA de départ audité : `58ce98fff8cd41a50cda18d533af8f5b5495037e`  
CI sur ce SHA : run Rust CI `46961652331`, jobs stable et Rust 1.86 = success.  
Issue parent : #47. Issue de travail : #52.

Créer une branche dédiée à partir de ce SHA. Ne pas travailler sur #41 / PR #72. Ne pas fusionner de PR et ne pas pousser sur `main`.

## État déjà livré — ne pas réimplémenter

- #55 M11.3 et #56 M11.4 fusionnées.
- #37 graphe unifié livré via #59.
- #36 rétention et #61 hôte Clover CPU livrés via #58/#63.
- #57 clôturée après approbation architecturale C1–C6 et PR #71.
- #62 WP0 : huit OpKind Clover, contrats et références CPU enregistrés dans TensorDispatcher.
- #70 : G8.4, deux passes sur checkpoint authentique, 700 paires SdpaBf16, zéro hors borne, pire relL2 0.003992538, 700/700 identiques au bit ; G8.5 reste une caractérisation naturel/injecté séparée.
- #52 autorise le développement CUDA sous C1–C6 ; cette décision ne donne aucune autorisation matérielle.

Consulter avant toute modification :
- `docs/m11-clover.md`
- `docs/audits/m11-finalization-audit-2026-12-03.md`
- `docs/audits/m11-architect-decisions.md`
- `docs/audits/issue57-g8-execution-2026-12-01.md`
- `docs/audits/issue57-g8-preregistration-2026-12-01.md`
- `crates/claymore-tensor/src/contracts.rs`
- `crates/claymore-tensor/src/clover_gdn.rs`
- `crates/claymore-tensor/src/clover_router.rs`
- `crates/claymore-cuda/kernels/m10.cu`
- `crates/claymore-cuda/src/compute.rs`

## Règles non négociables

1. TDD : ajouter d'abord les tests qui échouent, puis implémenter.
2. Ne pas modifier les tolérances, fixtures, références upstream, mesures G8.4 ou décisions C1–C6.
3. Ne pas modifier les kernels M10 déjà validés matériellement ni leur PTX.
4. Ne pas réutiliser `RouterTopK` générique pour `RouterTopKClover`.
5. Ne pas réutiliser `GeluMulUp` Gemma pour `SiluMulUp`.
6. Aucun fallback CPU implicite, cast, conversion, copie ou dispatch approximatif.
7. Ne pas transporter tenseurs/buffers dans le scheduler.
8. Ne pas prétendre que le routage naturel est identique à l'amont ; publier séparément naturel et routage injecté.
9. Aucun benchmark/tuning M12.
10. Aucune opération GPU/VRAM n'est autorisée par ce prompt.

## Travaux de développement autorisés sans GPU

### A. Revalider les contrats

À partir des références CPU WP0, définir exactement les couples opération/dtype/shape/layout, règles d'aliasing, alignement, erreurs et limites pour :
- GdnGates
- CausalConvSilu
- BlockConvSilu
- RecurrentCommit
- BlockPreview
- RmsNormSiluGate
- SiluMulUp
- RouterTopKClover

Examiner les kernels M10 attention et rotary avant de décider s'ils satisfont réellement GQA 16Q/2KV, head_dim 256, RoPE partiel 0.25, masques prefix/block, invalid query rows et SdpaBf16. Leur existence seule ne prouve pas la compatibilité.

### B. Implémenter les kernels Clover manquants

Créer les sources CUDA/PTX Clover dédiées, sans modifier `m10.cu`, et enregistrer les symboles dans le chargement CUDA explicite. Préserver les règles BF16/FP32, points d'arrondi, ordre des réductions et ordre de mise à jour des états. Tout couple non supporté doit être refusé par erreur typée.

### C. Tests TDD CPU et tests CUDA sans exécution GPU

Ajouter :
- tests de contrats et refus pour chaque dtype/shape/layout non supporté ;
- tests de dimensions limites, overflow, tailles nulles, aliasing et mémoire ;
- tests de parité du dispatch et de sélection exacte du kernel ;
- tests CPU de référence pour toutes les formes effectivement ajoutées ;
- harnais différentiel CPU/CUDA piloté par TensorDispatcher, avec entrées identiques ;
- tests ciblés sur G8.4, sans élargir `relL2 ≤ 2^-7` ;
- continuation après un préfixe d'au moins 128 tokens : fixer la longueur et les entrées dans le protocole avant mesure ;
- tests de streaming d'experts séquentiels, admission, éviction et garde IN_FLIGHT.

Les tests nécessitant un contexte CUDA ou de la VRAM doivent rester explicitement gated/ignorés et ne doivent pas être exécutés sans autorisation.

### D. Compilation et provenance PTX sans GPU

Sur environnement disposant de la toolchain CUDA 13.0+ :
- consigner `nvcc --version`, `rustc -Vv`, `cargo -V`, OS/kernel, version driver disponible ;
- compiler chaque source Clover vers PTX pour sm_120, avec commande reproductible dérivée du modèle M10 :
  `nvcc -arch=compute_120 -code=compute_120 -O3 -ptx -fmad=false -o <clover.ptx> <clover.cu>`
- calculer SHA-256 de chaque source .cu, header inclus, PTX, binaire et manifeste ;
- documenter exactement la chaîne source → PTX → symbole chargé ;
- ne jamais régénérer les PTX M10.

Compilation PTX et tests purement CPU peuvent être exécutés sans autorisation GPU. Ne pas instancier CudaComputeEngine si cela crée un contexte CUDA.

## Validation obligatoire avant review

Exécuter sur le HEAD de la branche :
```bash
cargo fmt --all -- --check
cargo test --workspace --all-targets --locked
cargo clippy --workspace --all-targets --locked -- -D warnings
python3 -m unittest discover tools/m11 -v
```

Répéter les tests workspace et Clippy avec Rust 1.86. Vérifier la CI stable et MSRV verte sur le HEAD exact. Vérifier aussi les cibles optionnelles CUDA en compilation seulement, sans exécuter de test matériel.

Pour le checkpoint authentique, utiliser exclusivement la révision Clover épinglée `4b0402b65e523d0183a14c431955438714cb16ff` et les empreintes des manifestes existants. Si le checkpoint n'est pas disponible, ne pas télécharger une révision flottante, ne pas substituer une fixture synthétique et déclarer NOT RUN.

## Campagne RTX 5090 — INTERDITE sans nouvelle autorisation

Aucune commande de préflight, initialisation de contexte, allocation, test CUDA, lancement de kernel ou campagne RTX 5090 ne doit être lancée dans le cadre de ce prompt.

Une session matérielle séparée nécessitera, avant tout test :
1. un SHA code + PTX annoncé et gelé ;
2. CI stable et Rust 1.86 vertes sur ce SHA ;
3. checkpoint, fixtures et driver vérifiés ;
4. préflight explicite `nvidia-smi`, VRAM libre et aucun processus compute concurrent ;
5. commandes exactes, ordre, budget VRAM/RAM et critères d'arrêt publiés ;
6. autorisation écrite explicite du propriétaire pour cette session précise.

Si une seule condition manque, arrêter sans initialiser CUDA ni allouer de VRAM. Une autorisation antérieure ne vaut jamais pour une nouvelle session. Si la carte n'est pas libre, arrêter immédiatement.

## Livrables attendus

- PR dédiée, non fusionnée, base `main`, périmètre exclusivement M11.5.
- Tests ajoutés avant code et journaux de résultats.
- Table opération/dtype/shape/layout/backend/symbole/état de validation.
- Sources CUDA/PTX et manifeste SHA-256 reproductible.
- Différentiel CPU/CUDA et bornes pré-enregistrées.
- Rapport séparant PASS / FAIL / NOT RUN, tests CPU, compilation PTX, tests CUDA, matériel et checkpoint.
- Aucun claim de compatibilité GPU ni performance tant que la campagne autorisée n'est pas terminée et revue.
- Mettre à jour #52 et la matrice M11 sans fermer #47 ni #52 prématurément.

En cas d'écart numérique, d'ambiguïté du contrat ou de besoin de modifier un kernel M10, arrêter le changement concerné et demander une décision Tech-Lead/architecte. Ne jamais corriger en élargissant une tolérance.
