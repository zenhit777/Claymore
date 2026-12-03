# Audit de finalisation M11 — 2026-12-03

## Portée et méthode

Dépôt : `zenhit777/Claymore`  
Branche auditée : `main`  
SHA exact : `58ce98fff8cd41a50cda18d533af8f5b5495037e`  
Dernier commit : merge PR #71 (documentation du contrat C1–C6).  
CI du SHA : workflow Rust CI #46961652331, jobs **Format, test, and lint** et **Minimum supported Rust 1.86** terminés avec `success`.

L'audit a utilisé les métadonnées GitHub, les diffs/états des PR, les issues, l'arbre Git récursif et la lecture des fichiers source/documentation de `main`. Le clone Git local a échoué avant transfert de données (`Could not resolve host: github.com`). Aucun checkout local, `cargo`, `rustfmt`, `clippy`, `nvcc` ou test n'a donc été exécuté dans cet environnement. Les validations CI et journaux historiques sont rapportés comme tels, jamais comme des exécutions locales de cette mission.

## État GitHub et dépendances

| Élément | État vérifié au 2026-12-03 | Preuve |
|---|---|---|
| #55 M11.3 | Fusionnée le 29/11 | merge `a12ad0f5a9a26b94e20d28b1dca3984096c2999c` |
| #56 M11.4 | Fusionnée le 29/11 | merge `a8c8d82a57f7b63c1eefcfc025b0818b0e2eeb05` |
| #59 / #37 | Fusionnée / clôturée | merge `94f99374c922075ea56cca4a95542b612963ea0d` |
| #58 / rétention #36 | Fusionnée | merge `671b23e4f0bc3b106ce2289ec16bc277c4d44a94` |
| #63 / hôte #61 | Fusionnée / #61 clôturée | merge `edabc2d538af25d6424f7043793342244cf12dce` |
| #62 / WP0 dispatch | Fusionnée | merge `8effadf34b095c2c75b89043663e91a3f8d1d568` |
| #70 / preuve G8 | Fusionnée | merge `79bd4597cc206d1b7ea933a9593381f3c85c765b` |
| #71 / décision documentaire C1–C6 | Fusionnée | merge = SHA courant `58ce98fff8cd41a50cda18d533af8f5b5495037e` |
| #36, #37, #57, #61 | Fermées | état GitHub vérifié |
| #47, #52 | Ouvertes | état GitHub vérifié |
| PR ouverte hors périmètre | #72 (#41 serving) | exclue de cette mission |

Aucune PR M11 en attente n'a été trouvée dans la recherche des PR ouvertes. Les branches `audit/issue-57-*`, `scratch/m11-37-*`, `feat/m11-g71-*` et `ci/tools-m11-tests-in-rust-ci` existent encore. Leur présence ne prouve ni qu'elles sont actives ni qu'elles sont nécessaires ; aucune suppression n'a été faite.

## Matrice exigences / implémentation / tests / lacunes / action

| Exigence | Implémentation existante sur `main` | Tests / preuves présents | Lacune restante | Action |
|---|---|---|---|---|
| M11.1 provenance/config/checkpoint | Config Clover typée, inventaire strict 813 tenseurs, 28 artefacts, load plan borné à 8 MiB | Audits M11.1, manifests et empreintes versionnés ; tests checkpoint ignorés sans artefacts | Le checkpoint complet n'est pas disponible dans cet environnement ; pas de nouveau rejeu local | Réutiliser les SHA/manifestes épinglés ; ne pas re-télécharger ni modifier les fixtures |
| M11.2 primitives CPU | GDN, attention GQA, RoPE partiel, SiLU, masques et états | Fixtures CPU amont, tests de primitives et de stage | Aucun défaut de production nouvellement démontré par cet audit | Ne pas réimplémenter ; conserver les contrats |
| M11.3 MoE / coreset | Routeur naturel 256 experts/top-8, expert partagé, dispatch/gather/scatter, coreset par bloc, streaming et résidence via gestionnaire mémoire commun | Tests d'égalité/tie-break, NaN, masse nulle, lignes invalides, poids partagés, chunks, rollback, admission/éviction, IN_FLIGHT ; B1 et N1 appliqués dans #55 | Pas de preuve CUDA ; les tests CPU/fakes ne sont pas une preuve matérielle | Considérer le périmètre CPU livré ; ne pas dupliquer ces tests |
| M11.4 forward | Graphe Clover GDN/full attention, RoPE, KV, MoE, preview read-only, causal, LowConfidence et transitions de blocs dans le DiffusionExecutor commun | Tests low-confidence, états, sessions ; A3 rejoué après B1 dans le dossier G8 sur checkpoint authentique | L'exécution de cette mission ne peut pas rejouer le checkpoint faute d'artefacts montés | Conserver les preuves G8/A3 et demander un rejeu uniquement si les pins ou sources changent |
| Scheduler unifié #37 | Un graphe partagé typé pour diffusion/request/transfer/prefetch ; chaîne diffusion→transfert→prefetch→calcul | Suite #37, tests d'identité partagée, propagation annulation/échec et purge ; CI #59 | Le sens inverse tâche externe→pas diffusion est explicitement exclu par arbitrage | Ne pas étendre le graphe hors décision architecturale |
| Rétention / hôte #36/#61 | `retire_diffusion_session` et hôte Clover CPU `submit → advance/drain → consume → retire` | #58 : campagne 512 sessions ; #63 : 9 tests hôte, résultat retenu si non réclamé, annulation et notifications | Pas de revendication serving/long-running en production (C6) | Maintenir cette limite dans toutes les docs |
| Fidélité #57 | Contrat architectural C1–C6 approuvé ; #57 fermée après #71 | G8.4 : 700 paires `SdpaBf16`, 2 passes authentiques, 0 hors borne, pire `relL2=0.003992538`, 700/700 mesures identiques ; G8.5 naturel/injecté séparé | Le routage naturel n'est pas identique à l'amont ; l'interprétation de sensibilité BF16 reste non démontrée ; pas de préfixe ≥128 tokens | Respecter C1–C6 ; étendre la référence CPU G8 au préfixe long avant toute revendication serving |
| WP0 dispatch #62 | Huit OpKind Clover distincts et contrats dtype/layout/shape ; références CPU enregistrées dans TensorDispatcher | Tests bit-identité dispatch↔direct, refus explicites et harnais différentiel piloté par dispatch | Aucun kernel Clover CUDA enregistré/exécuté | Utiliser le registre existant ; ne pas créer un second registre |
| CUDA M8/M10 existant | Modules PTX M8 F32/BF16 et M10 ; kernels add/matmul/softmax/RMSNorm, linear, rotary, attention, soft-cap, scale, widen, router générique, GELU, gather/scatter, embed gather, row mask, scale-bias | CI compile/teste le crate contre stub Driver sans GPU ; source `m10.cu` et PTX versionnés | Pas de validation de périphérique sur le SHA courant ; ne pas toucher aux kernels M10 déjà validés | Réutiliser uniquement après preuve de compatibilité exacte et préserver les sources M10 |
| CUDA Clover manquant | Les OpKind CPU Clover existent dans `contracts.rs` | Pas de symbole correspondant trouvé dans `m10.cu` ni de chargement dans `CudaComputeEngine` | GDN gates, causal conv+SiLU, block conv+SiLU, recurrent commit, block preview, RMSNorm-SiLU-gate, SiLU-mul-up, routeur Clover stable/coreset | Développer les kernels manquants et leurs tests de contrat/différentiel sur branche dédiée |
| M11.5 matériel | Aucune autorisation de session dans cette mission | Pas de preuve RTX 5090 sur SHA courant | Compilation PTX, différentiel CUDA, préflight, budget et campagne restent à faire | Strictement interdit de lancer une opération GPU/VRAM sans autorisation explicite de session |

## Audit CUDA précis

### Ce qui existe

`crates/claymore-cuda/kernels/m10.cu` déclare 26 symboles de kernel. `CudaComputeEngine` charge ces symboles ainsi que les modules M8 F32/BF16. Les opérations existantes incluent les primitives générales de calcul, les projections linéaires, RoPE, attention, opérations de routage générique, GELU-Mul-Up, gather/scatter et masquage.

Le routeur générique `RouterTopK` n'est pas interchangeable avec `RouterTopKClover` : le contrat Clover classe les logits bruts avec ordre stable et tie-break par index, applique le coreset et renormalise selon sa propre sémantique. De même, `GeluMulUp` est une primitive Gemma ; elle ne remplace pas `SiluMulUp`. Ne pas modifier ces kernels M10 pour les faire servir de façon implicite à Clover.

### Kernels Clover à développer

| OpKind WP0 | Contrat de calcul | Dtype/layout à déclarer | État CUDA |
|---|---|---|---|
| `GdnGates` | decay `-exp(A_log)*softplus(a+dt_bias)`, sigmoid beta, arrondis explicites | F32 états/gates + sortie selon contrat | Absent |
| `CausalConvSilu` | convolution depthwise causale, état de convolution, invalid tokens sans avance | BF16 poids/entrée, FP32 intermédiaires/état | Absent |
| `BlockConvSilu` | convolution bidirectionnelle preview avec right-context, historique propre | mêmes contrats à préciser depuis CPU | Absent |
| `RecurrentCommit` | delta-rule GDN, accumulation et ordre d'update approuvés | FP32 state, entrées/poids typés | Absent |
| `BlockPreview` | attention intra-bloc bidirectionnelle read-only sur état propre | BF16/FP32 selon sous-opération | Absent |
| `RmsNormSiluGate` | RMSNorm zero-centered + SiLU gate | BF16 entrée/poids, FP32 réduction | Absent |
| `SiluMulUp` | SiLU gate puis arrondi BF16 avant multiplication par up selon référence | BF16 inputs/output, FP32 activation intermédiaire | Absent |
| `RouterTopKClover` | classement stable des logits, coreset, top-k 8, tie-break, renormalisation | logits FP32 issus de projection BF16, layouts contigus | Absent |

Les dimensions/formes exactes, règles d'aliasing, alignements, tailles maximales et erreurs doivent être dérivés des contrats CPU et du dispatch WP0 avant de déclarer un support CUDA. Le tableau n'autorise aucun fallback implicite.

### Attention et RoPE

Les symboles M10 `attention_f32/bf16` et `rotary_embed_f32/bf16` existent. Leur réutilisation pour Clover n'est pas encore prouvée par la seule présence des symboles : vérifier explicitement GQA 16Q/2KV, head_dim 256, partial RoPE 0.25, masques prefix/block, invalid query rows, causal commit et `SdpaBf16`. Si le contrat ne correspond pas exactement, créer un kernel Clover distinct sans modifier M10.

## Gates et critères impératifs

1. C1 : conserver l'oracle G8.4 (700 paires, `SdpaBf16`, `relL2 ≤ 2^-7`) ; toute borne CUDA est pré-enregistrée et n'est jamais assouplie après mesure.
2. C2 : les quatre métriques d'état G7.5 restent `diagnostic_only`, avec dépassements historiques conservés.
3. C3 : conserver exactement les quatre bornes approuvées dans le JSON d'architecture.
4. C4 : publier séparément naturel et routage amont injecté ; l'injection ne prouve jamais la fidélité naturelle.
5. C5 : `SdpaBf16` est la référence d'acceptation ; le défaut de production demeure `F32`.
6. C6 : ajouter une continuation CPU/CUDA après préfixe ≥128 tokens, longueur gelée avant campagne. Pas de revendication serving avant extension CPU de G8 à ce même préfixe.
7. Ne modifier aucun kernel M10 déjà validé matériellement.
8. Aucun test qui initialise un contexte CUDA, aucune allocation VRAM, aucun kernel et aucune campagne RTX 5090 sans autorisation explicite du propriétaire pour cette session précise.

## Validations non réalisées dans cet environnement

- Le clone Git local a échoué par absence de résolution DNS GitHub ; les commandes Rust ne pouvaient pas être exécutées.
- Aucun checkpoint authentique n'est présent/monté dans l'environnement de travail courant.
- Aucun compilateur CUDA/nvcc ou périphérique RTX 5090 n'a été interrogé.
- Aucun test local, compilation PTX, test GPU, préflight matériel ou benchmark n'a été lancé.
- La CI GitHub sur le SHA courant est verte (run #46961652331, stable et MSRV 1.86). Les résultats G8/A3 sont des preuves historiques publiées par #70 et non des exécutions de cette mission.

## Décision de l'audit

Les livraisons M11.1 à M11.4, le graphe unifié, l'hôte CPU, le contrat G8 et le registre WP0 sont intégrés. Le principal travail technique restant de M11 est M11.5 : kernels CUDA Clover manquants, dispatch CUDA explicite, tests différentiels CPU/CUDA et campagne matérielle #52 sous autorisation. La phase M11 **n'est pas terminée** et #47 doit rester ouverte.

