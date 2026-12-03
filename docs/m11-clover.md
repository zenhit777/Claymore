# M11 — Adaptateur Clover-35B-A3B-Preview

## Statut

M11 est découpé en cinq incréments (#48 à #52). M11.1 (#48) et M11.2 (#49) sont fusionnés via #53 et #54. M11.3 (#50) et M11.4 (#51) sont fusionnés dans `main` via les PR #55 et #56 le 2026-11-29 (merge commits `a12ad0f5a9a26b94e20d28b1dca3984096c2999c` et `a8c8d82a57f7b63c1eefcfc025b0818b0e2eeb05`). Le registre de dispatch CPU WP0 est fusionné via #62 (`8effadf34b095c2c75b89043663e91a3f8d1d568`). Le dossier de fidélité G8 est livré via #70 (`79bd4597cc206d1b7ea933a9593381f3c85c765b`) et sa décision/documentation C1–C6 est synchronisée via #71 (`58ce98fff8cd41a50cda18d533af8f5b5495037e`). Les issues #36, #37 et #57 sont désormais fermées : #37 via #59, #36/#61 via l'hôte CPU #63, et #57 après la décision architecturale C1–C6 et #71. La PR #63 a livré l'hôte CPU Clover et le cycle de vie borné ; elle ne revendique pas de serving/long-running en production. L'issue parent #47 et l'issue M11.5 #52 restent ouvertes. L'architecte a levé le gate de fidélité pour le développement CUDA sous C1–C6, mais n'a autorisé aucune allocation VRAM, exécution GPU ou campagne RTX 5090. Le développement peut avancer sans matériel ; toute session matérielle reste soumise au gel SHA/PTX, à la CI stable + Rust 1.86, à la vérification checkpoint/driver, au préflight, au budget VRAM et à l'autorisation explicite ponctuelle du propriétaire. Voir `docs/audits/m11-finalization-audit-2026-12-03.md` et `docs/agents/m11-5-cuda-development-agent-prompt-2026-12-03.md`.

- PR #53 : `feat/m11-clover-foundation` → `main`, fusionnée le 2026-11-27.
- PR #54 : `feat/m11-clover-cpu-primitives` → `main`, fusionnée le 2026-11-27.
- PR #55 : `feat/m11-3-clover-moe` → `main`, fusionnée le 2026-11-29 (merge commit `a12ad0f5a9a26b94e20d28b1dca3984096c2999c`).
- Issues de suivi M11.1 à M11.3 : #48 à #50.
- Les tests M11.3 utilisent le backend CPU simulé ; aucun contexte CUDA ni aucune VRAM physique n'est initialisé.

## Référence upstream

- Modèle : `Diffuspace/Clover-35B-A3B-Preview`.
- Révision immuable : `4b0402b65e523d0183a14c431955438714cb16ff`.
- Licence : Apache-2.0 ; conserver `LICENSE` et `ATTRIBUTIONS.md`, y compris les attributions Qwen / Hugging Face applicables.
- Rapport technique : [Clover](https://arxiv.org/abs/2611.24636).
- Manifeste : `docs/audits/clover-upstream-manifest.md`.

L'audit réel publié rapporte 13/13 empreintes non-Xet et 28/28 empreintes Safetensors concordantes avec la table Xet. Il relève 813 tenseurs, 34 661 350 848 paramètres et 69 322 701 696 octets de payload. Ces preuves ont été **rejouées en post-correctif** le 2026-11-26 sur le HEAD `443b1c4d`, puis **une troisième fois sur le HEAD de publication `580a8984`** : hachage intégral Claymore des 28 artefacts (`artifact_sha256=verified`, 55 min 08,79 s puis 55 min 11,51 s, ~20,9 Mo/s, `payloads_read=false`), hachage indépendant `sha256sum` 28/28 sur les trois passes, gates négatives T0–T3 et porte BF16 de sidecar (T4) reproduites, plan de chargement exercé (28 shards / 813 tenseurs / 8 845 chunks, 8 MiB maximum, déterministe, byte-identique entre passes postfix et finale), parité réelle de tokenisation directe ↔ rendu retokenisé sur les 9 cas positifs et fixtures byte-identiques entre ces deux passes. Détail et journaux : `docs/audits/m11.1-final-replay-2026-11-26.md`, `docs/audits/m11.1-cpu-evidence-refresh-2026-11-26.md` et l'addendum `docs/audits/m11.1-audit-corrections-2026-11-26.md` § 10–11.

Ne jamais utiliser `main` comme source reproductible pour le checkpoint et ne pas déclarer Clover pris en charge tant que les gates de provenance, de schéma, de tokenisation et d'exécution n'ont pas été satisfaites.

## Architecture publiée à prendre en charge

| Élément | Valeur de référence |
|---|---:|
| Paramètres totaux | environ 35B |
| Paramètres actifs/token | environ 3B |
| Couches | 40 |
| Motif | 3 × GDN puis 1 × full attention, répété |
| Hidden size | 2048 |
| Experts routés | 256 |
| Top-k par token | 8 |
| Expert partagé | 1 par couche |
| Attention complète | 16 têtes Q, 2 têtes KV, dimension 256 |
| GDN | 16 têtes K, 32 têtes V, dimensions 128 |
| Convolution GDN | largeur 4 |
| RoPE | partiel, facteur 0.25, theta 10 000 000 |
| Poids stockés | BF16, sidecars GDN inclus |
| État SSM/GDN à l'exécution | FP32 |
| Contexte maximal | 131 072 |
| Bloc par défaut | 32 |
| Coreset | activé, masse top-p 0.9 |
| Décodage | LowConfidence, seuil 0.95 |

La génération est une diffusion par blocs : le préfixe validé reste causal ; le bloc actif est bidirectionnel. GDN combine mémoire récurrente historique et attention intra-bloc, avec une branche de convolution de contexte droit. Ce calcul ne doit pas être remplacé par une attention standard ni par une boucle autoregressive token-par-token.

Le coreset agrège les scores top-8 sur le bloc et sélectionne un sous-ensemble d'experts couvrant une fraction de masse. Il n'altère ni les poids stockés, ni le top-8 par token, ni le sens du routeur.

Les valeurs EOS/PAD ne sont pas interchangeables entre `tokenizer.json`, `config.json` et `generation_config.json`. La décision A2 proposée est consignée dans `docs/audits/m11-architect-decisions.md` et attend explicitement l'architecte.

## Découpage

- #48 — audit upstream, config typée, inventaire checkpoint et provenance.
- #49 — références CPU et contrats numériques GDN/full attention/RoPE/SiLU.
- #50 — routage MoE, coreset, streaming et résidence d'experts.
- #51 — graphe complet et LowConfidence sur le `DiffusionExecutor` commun.
- #52 — kernels CUDA, différentiel et campagne RTX 5090.

## M11.1 — fondation livrée dans la PR #53

`crates/claymore-model-clover/src/config.rs` introduit le contrat typé de tous les champs du `config.json` de release, y compris `auto_map` et `initializer_range`, avec validation pinned et désérialisation fail-closed.

`claymore-checkpoint` mutualise les primitives indépendantes des modèles : JSON strict, Safetensors et SHA-256 streaming. Les adaptateurs Gemma et Clover réutilisent ces primitives sans dépendre l'un de l'autre et conservent leurs propres inventaires et sémantiques.

Le socle Clover comprend :
- un parseur strict de `model.safetensors.index.json` ;
- l'inspection header-only des 26 shards de modèle et des deux sidecars GDN ;
- le contrôle des noms, formes, offsets, tailles, couverture, dtypes BF16 et du schéma pinned des 813 tenseurs ;
- un rejet explicite des sidecars GDN F32 ;
- `CloverCheckpointInventory::load_plan()`, qui dérive un plan déterministe par shard/tenseur/chunk à partir des offsets validés, avec des chunks de 8 MiB maximum ;
- la commande CPU-only `inspect_checkpoint`, qui expose l'inventaire et les compteurs du plan, avec option `--verify-sha256` ;
- les scripts d'audit tokenizer/template, les fixtures et les démonstrations fail-closed T0–T3.

Le plan de chargement est **metadata-only** : il ne lit pas les payloads, n'alloue aucun tenseur, ne réserve aucune mémoire et n'initialise aucun device. Il n'est pas encore un ordonnanceur de lecture, un transfert asynchrone ou une intégration au MemoryOrchestrator. Ces responsabilités appartiennent aux incréments suivants.

## M11.2 — références CPU et contrats numériques (fusionnée, PR #54)

La PR #54 cible `main` après l'intégration de #53. Elle est prête pour la revue finale ; la CI GitHub stable et MSRV 1.86 est verte sur le HEAD source `c737e02` et sur le HEAD documentaire ultérieur `d5a1de2` (2/2 jobs sur les événements push et pull_request).

Les primitives communes déjà présentes dans M8/M10 sont réutilisées : projections linéaires, RMSNorm, attention GQA, RoPE, masques, softmax, top-k et gather/scatter. Les ajouts Clover restent dans `claymore-tensor` :

- activations SiLU/sigmoid, multiplication élémentaire et variantes RMSNorm zero-centered / RMSNorm-SiLU-gate ;
- références GDN : gates `A_log` / `dt_bias`, transition récurrente FP32, convolution causale, convolution de preview avec right-context indépendant, preview softmax bidirectionnel et bucket historique ;
- masque full-attention causal-prefix / bloc bidirectionnel en preview et causal au commit, avec lignes de requêtes invalides entièrement masquées dans les deux modes ;
- gate de sortie full-attention et voie RoPE partielle qui ne tourne que les 25 % initiaux du head Clover.

Le crate `claymore-model-clover` n'introduit pas de dépendance vers le crate tensor : il consommera ces primitives lorsqu'il assemblera le graphe. Les états de preview restent en lecture seule ; seul le commit causal avance les états persistants.

**Références différentielles ajoutées :** `tools/m11/gen_cpu_reference.py` transcrit les équations des fonctions Clover épinglées et produit 17 tenseurs dorés (1 356 valeurs) à partir de petits tenseurs PyTorch CPU BF16/F32. Les fixtures sont enregistrées dans `clover_gdn_upstream_fixtures.rs`, avec provenance dans `docs/audits/m11.2-cpu-reference-manifest.json` : révision et SHA-256 du source, environnements de génération et de vérification séparés, seed, plateforme et observation `cuda_used=false`. Les tests couvrent GDN commit/preview, convolutions causale/right-context, gates, RMSNorm, RoPE partiel (dont la configuration de production) et pipeline full-attention 16Q/2KV avec output gate. Les tolérances BF16 sont une borne relative 2⁻⁷ (au plus 2 ULP BF16), explicitement documentée.

**État CI :** le premier passage après correction du masque a détecté deux attentes obsolètes : une ligne preview invalide encore visible dans un test, et des sorties dorées non nulles pour une requête invalide. Le générateur a été corrigé pour construire le masque preview avec les validités amont ; les 64 sorties de la requête invalide sont nulles dans les fixtures. Sur le HEAD `c737e02`, les workflows GitHub `Format, test, and lint` et `Minimum supported Rust 1.86` sont **verts** sur les événements push et pull_request (2/2 jobs chacun). Le workflow stable confirme notamment les 120 tests `claymore-tensor` réussis, les tests workspace, les contrôles CUDA sur stub sans GPU et Clippy. Aucun test matériel ni accès VRAM n'a été exécuté.

Source d'implémentation : `modeling_clover_moe.py` à la révision `4b0402b65e523d0183a14c431955438714cb16ff`. Aucun kernel CUDA, benchmark ni accès VRAM n'est inclus.

## M11.3 — routage MoE, coreset et résidence (PR #55 fusionnée)

La PR #55 implémente l'issue #50 sans créer de runtime, scheduler ou gestionnaire mémoire parallèle.

- `project_router_logits_cpu` reproduit la projection BF16 sans biais, puis élargit les logits BF16 en FP32 pour le softmax et le routage.
- `CloverMoeRouter::route_batched` préserve le périmètre du coreset par élément de batch. Le top-k est stable (égalité départagée par l'index expert), le top-p sélectionne le préfixe minimal couvrant la masse, les tokens invalides ne contribuent pas au coreset et ne sont pas masqués.
- Le coreset est appliqué uniquement en preview. Le top-k du routeur par token reste inchangé ; les experts exclus restent présents dans le top-k avec un poids nul, comme après masquage des logits par `-inf` dans la référence.
- `execute_moe_cpu` fournit la référence BF16 du calcul SwiGLU, de la réduction FP32 des contributions routées et de la combinaison avec l'expert partagé.
- `CloverExpertCache` utilise le `DeviceMemoryManager` commun, donc les budgets, l'admission/éviction et les gardes IN_FLIGHT du `MemoryOrchestrator` existant. Les poids des experts routés **et de l'expert partagé** sont lus à partir du `CloverLoadPlan` par intersections de chunks Safetensors bornés ; aucune allocation de payload complet du modèle n'est créée. Le backend CPU peut matérialiser un seul expert résident en BF16 pour la référence numérique.
- `prefetch_requests_for_routing` déduplique les experts issus du coreset et les routes actives des tokens invalides ; les experts masqués à poids nul ne sont pas préchargés. `CloverExpertPrefetchRequest` ordonne le préchargement par priorité décroissante, puis couche/expert croissants.
- `CloverExpertLoadSchedule` soumet au scheduler commun un identifiant de tâche Prefetch puis une tâche Compute qui en dépend. Les plages/chunks restent dans les descripteurs du transfert, hors du graphe scheduler ; aucun tenseur ou buffer n'est stocké dans les tâches.
- Les compteurs exposent requêtes, hits/misses, résidents, évictions, octets transférés, échecs, annulations, admissions refusées, synchronisations et protections IN_FLIGHT. Les écritures de ce chemin sont synchrones ; il n'ajoute pas d'attente asynchrone artificielle.

Les tests CPU/fakes couvrent les égalités, la projection BF16, le routage par batch, les lignes invalides, NaN, le calcul expert partagé, les plages de chunks, le chargement, l'annulation après transfert partiel, le rollback sur erreur de lecture, la pression mémoire, le refus d'éviction d'un expert en vol et l'ordre déterministe de préchargement.

**État de validation historique avant fusion :** les workflows `Format, test, and lint` et `Minimum supported Rust 1.86` étaient verts sur le HEAD de la PR #55 `15c9c539421df171e9ce4d15cca0d2489921382b` (runs #46194325301 et #46194321655, événements push et pull_request, 4/4 jobs `success`). La PR #55 a ensuite été fusionnée dans `main` le 2026-11-29 ; son implémentation est donc intégrée. Aucune validation matérielle n'est revendiquée. Aucun test GPU, kernel CUDA ou benchmark n'était requis pour #50.

## Contraintes d'intégration

- Le seul runtime et orchestrateur de génération restent ceux de Claymore.
- Les tenseurs et buffers restent possédés par les couches d'exécution et de mémoire ; le scheduler ne transporte que des identifiants.
- Le streaming par shards/chunks, l'admission et la résidence/éviction des experts ont été intégrés dans `main` via la PR #55 fusionnée le 2026-11-29.
- Pas de fallback CPU implicite, cast implicite, FP16, quantification, multi-GPU ou benchmark M12 sans décision architecturale.
- Toute opération CUDA sur RTX 5090 requiert un préflight, un budget annoncé et une autorisation explicite ponctuelle de l'utilisateur. Aucun agent ne peut consommer de VRAM sans cette autorisation.

## Validation et gates restantes

La CI Rust stable et Rust 1.86 est **verte sur le HEAD `443b1c4d`** (run [45859382944](https://github.com/zenhit777/Claymore/actions/runs/45859382944)) et **verte sur le commit des preuves finales `9333242d`** (runs [45908958747](https://github.com/zenhit777/Claymore/actions/runs/45908958747) push et [45908963012](https://github.com/zenhit777/Claymore/actions/runs/45908963012) pull_request, 2/2 jobs chacun) ; la réplique locale complète (`cargo fmt --check`, `clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace --all-targets --locked` sur stable et 1.86.0 : 284 tests, 0 échec, 12 ignorés) est **verte sur le HEAD de publication**.

Items de validation du rafraîchissement CPU-only (`docs/audits/prompts/m11.1-cpu-evidence-refresh-agent.md`), exécutés le 2026-11-26 puis rejoués sur le HEAD de publication :

1. ~~rejouer le hachage complet de 69,3 GB avec la nouvelle primitive SHA-256~~ — **fait deux fois** : 28/28, exit 0, 55 min 08,79 s (postfix) puis 55 min 11,51 s (finale), avec contrôle croisé `sha256sum` 28/28 ;
2. ~~régénérer les fixtures tokenizer/template et vérifier la parité entre tokenisation directe et rendu retokenisé~~ — **fait deux fois**, 9/9 identités d'identifiants, 3/3 rejets aux motifs attendus, fixtures byte-identiques entre les deux passes ; un défaut d'outillage du script (`BatchEncoding` itéré par `list`) avait été trouvé et corrigé au passage postfix ;
3. ~~mettre à jour les journaux/checksums sans modifier les empreintes épinglées~~ — **fait** sous les préfixes `m11.1-postfix-2026-11-26-` et `m11.1-final-2026-11-26-`, attestations historiques laissées intactes et revérifiées (29/29 postfix ; 17/18 checkpoint, écart N4 préexistant et documenté) ;
4. **fait** : la PR #53 a été fusionnée et la décision A2 acceptée avec amendements. A2-B a ensuite été tranchée par l'architecte le 2026-11-28 ; voir le registre architectural et l'addendum §13.

Aucun forward pass, aucune génération, aucun kernel CUDA ni aucune validation RTX 5090 n'est requis pour M11.1. La campagne RTX appartient à #52, après les incréments CPU. Voir `docs/audits/m11.1-final-replay-2026-11-26.md`, `docs/audits/m11.1-audit-corrections-2026-11-26.md` et `docs/audits/prompts/m11.1-cpu-evidence-refresh-agent.md`.


## M11.4 — graphe et LowConfidence (PR #56 fusionnée)

L'incrément M11.4 livre le graphe Clover, le backend CPU concret et la génération LowConfidence au-dessus de l'orchestrateur commun M9. La PR étend le contrat M9 pour lier chaque session à son adaptateur, router les notifications terminales, rendre le nettoyage observable et retentable, borner la rétention des sessions et typer les identifiants de tâches ; Gemma est migré vers cette API. Aucun runtime ni moteur de génération parallèle n'est créé.

- `CloverGraph` construit l'ordre exact à partir de `config.layer_types`. Pour chaque couche, il exécute la normalisation d'entrée, GDN ou full-attention, le résiduel, la normalisation post-attention, la projection routeur, le top-k/coreset de #50, le MoE incluant l'expert partagé, puis le résiduel. La normalisation finale et la projection LM head same-position sont exécutées pour le preview seulement.
- `CloverGraphBackend` est le contrat de calcul : les poids, tenseurs, caches GDN/KV et la résidence des experts restent détenus par le backend et les services mémoire communs. Un preview doit être strictement read-only sur les états propres ; le préfill et le replay causal sont les seuls chemins qui les avancent.
- `CloverDiffusionExecutor` implémente `DiffusionExecutor` de M9. Il prépare un bloc complet de tokens masque, lance les previews same-position, applique LowConfidence strict (`confidence > threshold`), remplit toutes les positions admissibles ou la plus confiante si aucune ne passe, valide le bloc, puis ne rejoue causalement que le préfixe émis lorsqu'un bloc suivant est nécessaire.
- Les blocs de sortie incomplets sont tout de même débruités à leur taille de preview complète, conformément à l'upstream. EOS est évalué en ordre positionnel après résolution complète du bloc ; les positions antérieures à l'EOS sont conservées.
- La sémantique terminale est fournie par la requête : `eos_token_ids ∪ stop_token_ids`, sans repli sur `config.eos_token_id`. Le host chat doit transmettre `[248046, 248044]` depuis `generation_config.json`. Le PAD est `Option<u32>` issu uniquement de la requête/host ; `None` signifie aucune rampe PAD et `output().pad_token_id == None`.
- Le raccourci `greedy()` fige block_size=32 et threshold=0.95 pour les tests ; il ne remplace pas la configuration de génération d'un host de production. Les options de production doivent être construites explicitement à partir de generation_config.json.

Les pénalités présence/fréquence/répétition et les biais longueur/think-end ne comptent que les tokens de réponse déjà committés. Les tokens non committés du bloc ne se pénalisent pas mutuellement. La confiance reste calculée sur les logits FP32 non divisés par la température, même en mode sampling.
- M9 lie chaque session à une clé d'exécuteur, route les notifications vers le propriétaire, expose les erreurs de nettoyage et retente les callbacks échoués au prochain `run_one`. La réclamation des sessions closes est différée jusqu'à la réussite du nettoyage ; le scheduler ne transporte toujours que des identifiants et dépendances.
- A2-B est tranchée : `Reject` conserve le softmax complet puis échoue typiquement si l'argmax sort du vocabulaire tokenizer ; `Mask` exclut les 243 lignes du dénominateur de confiance et constitue un écart de service explicitement rapporté. Aucun ID hors tokenizer n'est publié, pénalisé ou utilisé comme terminal.

**Couverture CPU ajoutée :** parcours layer-by-layer avec résidus et logits same-position dorés, motif pinned 30 GDN / 10 full-attention, top-8 sur 256 experts, LowConfidence multi-blocs et bloc final incomplet, fallback strict, EOS/stop/PAD, répétition/présence/fréquence, length/think-end, politiques Reject/Mask explicites, replay causal, annulation avant/pendant/après bloc, échec MoE, limite de contexte et isolation par exécuteurs/orchestrateurs indépendants.

**Première brique de chargement réel (commit `78c6918`) :** `CloverCheckpointInventory::read_bf16_range()` lit une plage d'éléments BF16 d'un tenseur indexé en s'appuyant sur les offsets Safetensors déjà validés. Chaque lecture est limitée à 8 MiB, vérifie le dtype et les bornes en éléments, et n'alloue ni le shard complet ni le tenseur complet. L'API retourne les motifs BF16 stockés sans conversion numérique ; le consommateur peut ainsi construire des lecteurs de matrices et des opérateurs en streaming. Les tests couvrent la lecture d'une plage, une plage hors limites et un nom de tenseur absent. Cette API ne constitue pas encore le backend d'exécution. Le nouveau `CloverCpuWeightStore` s'appuie sur ce lecteur pour effectuer le gather d'embeddings et les projections linéaires BF16 bias-free. Les projections accumulent en FP32, arrondissent en BF16 en sortie et lisent les matrices par tuiles de 8 MiB maximum. Les tests de fixture Safetensors vérifient l'embedding, la projection dense, la projection routeur (sortie BF16 élargie en FP32), RMSNorm zero-centered, les IDs hors vocabulaire ainsi que les erreurs de forme et de tenseur absent.

**État livré :** le backend CPU concret charge les poids du checkpoint via le lecteur Safetensors par chunks bornés et exécute le graphe complet. La validation CPU sur le checkpoint authentique inclut une génération LowConfidence multi-blocs ; voir les preuves de campagne ci-dessous et le dossier de préparation de revue. L'issue #51 et la PR #56 ont été fermées/fusionnées le 2026-11-29 ; cette implémentation est intégrée dans `main`. Aucun contexte CUDA ni aucune VRAM ne sont initialisés dans cette validation.

### Backend CPU concret et boucle LowConfidence de bout en bout (M11.4)

`CloverCpuBackend` (`crates/claymore-model-clover/src/cpu_backend.rs`) implémente `CloverGraphBackend` en composant strictement les primitives CPU épinglées de `claymore-tensor` et les services M9/M10 existants : aucune arithmétique propre.

- GDN : dérivation des portes (decay FP32, beta arrondi en BF16 comme l'upstream), convolution causale avec historique propre avancé seulement après le dernier read faillible de la couche (`out_proj`), convolution bidirectionnelle de preview avec poids de contexte droit distincts, `recurrent_commit` causale ou `preview` lecture seule, RMSNorm non centré sur la largeur de tête de valeur × `silu(z)` en un seul arrondi, puis `out_proj`. Les tokens invalides sont remis à zéro avant toute projection, comme `CloverGatedDeltaNet.forward`.
- Full-attention : dé-interleassage `[tête | gate]` de `q_proj`, RMSNorm zéro-centrés Q/K, RoPE partiel avec cos/sin arrondis en BF16 avant rotation (production du `theta` et du `partial_rotary_factor` épinglés), masque additif `full_attention_mask(prefix, block, preview)`, scores FP32 à l'échelle `1/sqrt(head_dim)`, GQA, gate de sortie, puis `o_proj`. La clé est stockée après norm+RoPE, la valeur brute ; l'état KV est FP32, arrondi BF16 uniquement aux points d'activation épinglés — documenté dans le code. Trois chaînes d'activation coexistent dans `AttentionDType`, et **le défaut Clover reste `F32`** : `F32` (contrat runtime, sélectionné par l'unique appelant), `Bf16` (parité des fixtures M11.2, construit par le seul test de parité), `SdpaBf16` (branche amont `attention_backend == "sdpa"` : cache KV en BF16, accumulation scores/softmax/`probs @ v` en FP32, **sortie d'attention arrondie en BF16 avant** le gate de sortie BF16 — l'arrondi que `F32` ne fait jamais). `SdpaBf16` est additif et explicite : aucun chemin Clover ne le sélectionne, seul le test différentiel G7.1 le construit (`attention_stage_sdpa_bf16_matches_upstream_sdpa_at_real_dims`, issue #57) ; sa référence vient du module amont épinglé exécuté, poids réels de L03 et L39 (`tools/m11/gen_g71_attention_stage_reference.py`).
- Résidence : ordre de prefetch déterministe identique à `prefetch_ordered` (priorité décroissante, puis couche et expert croissants), puis pour chaque expert routé à poids non nul un `ensure_resident` immédiatement suivi du read — sous budget plus petit que l'ensemble routé, le LRU ne peut pas strandé un expert entre son chargement et son usage. Les experts à poids nul (tokens invalides masqués) ne sont jamais chargés ; l'expert partagé est chargé après les routés.
- Le cache KV n'est avancé qu'après succès complet de l'opération causale ; une erreur en cours de calcul (shard tronqué après construction, test `attention_rollback_on_io_failure_keeps_cache` et son équivalent GDN) laisse tous les états bit à bit identiques. La politique d'annulation est transmise à `ensure_resident_with_cancel` et comptée dans les métriques de résidence.

`tests/m11_4_low_confidence.rs` exécute la boucle complète : `CloverDiffusionExecutor` + `CloverCpuBackend` + `DiffusionOrchestrator`/`Scheduler` sur un checkpoint synthétique à topologie épinglée (générateur `synth_checkpoint`, aucun téléchargement). Vérifié : acceptation LowConfidence du premier bloc puis coupure stricte à l'EOS ; threshold 1.0 → fallback sur toutes les itérations du bloc avec longueur complète ; trajectoire gloutonne reproductible entre deux backends neufs ; préfill commité (compteurs GDN/KV = prompt) et previews postérieurs laissant tout l'état propre bit à bit identique ; nettoyage des états et de la résidence des experts à la fin de session. Le checkpoint réel n'est pas requis par ces tests.

`tests/m11_4_pinned_checkpoint.rs` (ignoré, `CLAYMORE_M11_CHECKPOINT` obligatoire, `CLAYMORE_M11_VERIFY_SHA=1` optionnel pour le re-hash complet des 28 artefacts) couvre l'inspection épinglée (813 tenseurs, 26 shards, 2 sidecars, 34 661 350 848 paramètres, payload 69 322 701 696 octets), le schéma, le plan de chargement (28 shards / 8 845 chunks ≤ 8 MiB), le preview read-only et le préfill causal sur le checkpoint authentique. **Le scénario LowConfidence multi-blocs sur poids réels** (`pinned_checkpoint_runs_multiblock_lowconfidence_generation_on_real_weights`, 3 tokens, bloc 2) a été exécuté le 28/11 sur le snapshot local : deux tests pinned verts en 154,97 s, tokens générés consignés (`[198, 198, 198]`). Il vérifie le rejeu causal du premier bloc, les états GDN/KV avant le second bloc et l'adressabilité tokenizer des tokens produits ; journal `docs/audits/logs/m11.4-checkpoint-multiblock-2026-11-28.txt`.

**Exécution sur le checkpoint authentique (27–28/11).** Le snapshot complet est présent en local (26 shards, 69,32 GB, sidecars GDN et sources Python) ; rien n'est téléchargé par les tests, `CLAYMORE_M11_CHECKPOINT` pointe sur le snapshot local et l'absence du chemin ignore proprement les tests. Les campagnes initiales ci-dessous sont complétées par la génération multi-blocs réelle décrite juste avant :

- `tests/m11_4_pinned_checkpoint.rs` — inspection épinglée, schéma, plan de chargement, puis `forward_preview` de bout en bout sur les poids réels : **vert en 651,47 s** (campagne initiale, sans le test multi-blocs ajouté ensuite).
- `tests/m11_4_low_confidence.rs` — contrat LowConfidence de bout en bout sur le backend CPU réel (`CloverCpuBackend` + graphe complet 40 couches) : 15 tests, dont le rejet d'une pénalité dont l'empreinte ne correspond pas aux tenseurs nommés (`active_penalties_are_validated_and_executed_end_to_end`), l'exécution effective de la trajectoire pénalisée (le point le plus bas de la pénalité est atteint et modifie les logits), l'annulation pendant le streaming expert, terminale et nettoyée (`cancellation_during_expert_streaming_is_terminal_and_clears_state`), l'absence de tout forward quand la session est annulée avant son premier pas (`a_session_cancelled_before_its_first_step_runs_no_forward`), l'échec d'E/S expert terminal avec nettoyage (`expert_stream_io_failure_is_terminal_and_clears_state`), le refus avant tout forward d'un bloc dépassant le contexte, l'isolation de deux sessions à budgets indépendants et la égalité du rejeu causal incrémental avec un préfill en une passe : **16/16 verts** (la campagne postcorrective ajoute des scénarios de robustesse et le dossier de revue M9).
- `tests/m11_4_upstream_differential.rs` + `tools/m11/gen_m114_reference.py` — différentiel de couches contre l'implémentation upstream épinglée, jouée sur CPU par PyTorch 2.12 pour le prompt `[151644, 872, 198, 9707]`, le préfill 4 tokens et la continuation d'un token, avec un échantillon stride-païen par tenseur et par couche et les agrégats de ligne complète (`absmax`, somme des carrés) : **les deux modes sont verts en 1569,14 s**. Mesures, politique de tolérance et divergences consignées dans [`docs/audits/m11.4-upstream-differential-2026-11-27.md`](audits/m11.4-upstream-differential-2026-11-27.md).

**Limites assumées, mesurées plutôt que supposées.** En routage naturel, les jeux de 8 experts parmi 256 divergent de upstream à partir de la couche 3 (`preview`, `continuation`) et de la couche 1 (`prefill`) — 0 flip à la couche 0 — parce que le top-k sur des logits BF16 est discret sur des quasi-égalités ; le mode épinglé, qui injecte les identifiants et poids amont couche par couche, valide la chaîne numérique complète sur les 40 couches et reproduit le classement des logits (top-1 sur les 4 lignes de preview, recouvrement top-10 complet). La passe causale GDN dérive de l'upstream à mesure que l'état récurrent avance : l'écart élémentaire relatif passe de 1,7·10⁻³ à 5,2·10⁻² entre les couches 0 et 39, alors que la passe bidirectionnelle reste à 2,9·10⁻³ sur la même profondeur. La relecture du code épinglé montre que `causal_conv_silu` upstream utilise des produits dans le dtype d'entrée, une somme FP32, une SiLU FP32 et un cast final, ce que reproduit le chemin Rust ; l'explication initiale par un arrondi séparé de la somme était incorrecte. La cause résiduelle est à isoler dans la récurrence FP32 (`l2_normalize`, réductions `einsum`/`dot`, exponentielle et ordre d'accumulation). **La dérive est mesurée, pas corrigée** : elle reste une limite numérique connue de la référence CPU. La décision du 2026-12-02 ne la transforme pas en parité naturelle ; elle la traite par le contrat C1–C6, avec G8.4 comme oracle dur et G8.5 comme caractérisation sans seuil. Le différentiel CPU/CUDA de M11.5 doit publier séparément les bras naturel et injecté ; les tolérances de M11.4 ne constituent pas une parité bit à bit. Le code est exécuté exclusivement sur CPU ; aucun contexte CUDA et aucune VRAM ne sont initialisés.

### Corrections de la revue technique (28/11, PR #56)

Cinq défauts trouvés en revue ont été corrigés en TDD strict — test de non-régression écrit et exécuté
en **rouge** sur le code d'avant correction, correction minimale, puis vert. Aucune référence dorée ni
aucune tolérance n'a été modifiée pour faire passer.

1. **Atomicité du commit** (`executor.rs`) : `commit_block` publiait les tokens avant le rejouement
   causal ; un échec de `forward_causal` laissait donc des tokens publiés sans base causale sur une
   session Failed. Le rejouement devient la dernière opération faillible, la publication suit.
   Test : `a_failed_causal_replay_publishes_no_tokens`.
2. **Réutilisation d'un adaptateur** (`executor.rs`) : rejouer un adaptateur dont la session était
   terminée marquait la seconde session `Completed` sans préfill et exposait les tokens de la requête
   précédente. Contrat « un adaptateur = une session » rendu explicite par `on_session_end` qui ferme
   l'adaptateur ; tout pas ultérieur renvoie `CloverExecutorError::SessionClosed`, le résultat de la
   requête terminée restant lisible. Test : `a_closed_adapter_refuses_a_second_plan_instead_of_reusing_request_state`.
3. **Périmètre de la rampe de longueur** (`generation.rs`) : l'amont épinglé construit l'ensemble ciblé
   comme `eos ∪ stop ∪ {pad}` (`modeling_clover_moe.py:899-901`, `sampling_clover_moe.py:79,116-120`) ;
   la rampe ne visait que les terminaux. Le PAD n'y entre que s'il vient d'une source réelle, jamais d'un
   repli inventé. Test : `length_penalty_ramps_the_explicit_pad_token_as_well`. Le cas épinglé masque ce
   défaut (`pad_token_id 248044 ∈ eos [248046, 248044]`), d'où l'absence de signal jusqu'ici.
4. **Borne de `think_end_token_id`** (`generation.rs`) : un id au-dessus du vocabulaire tokenizer était
   accepté, ce qui rend le biais inopérant sous `Mask` (lignes à −inf) et produit une prédiction
   inutilisable sous `Reject`. `validate` le refuse maintenant par `InvalidTokenId`.
   Test : `rejects_a_think_end_token_outside_the_tokenizer_vocabulary`.
5. **Containment de panique dans l'orchestrateur** (`claymore-runtime/src/diffusion.rs`) : `run_one`
   appelait `execute_step` sans `catch_unwind` ; une panique laissait la tâche `Running` indéfiniment,
   la session hors de l'ensemble clos, et `on_session_end` (libération de la résidence et des caches)
   jamais appelé. La panique est convertie dans le chemin d'échec ordinaire, comme le font déjà
   `claymore-scheduler/src/executor.rs:119-121` et `claymore-runtime/src/scheduled.rs:201-213`.
   Test : `a_panicking_adapter_fails_the_session_instead_of_leaking_the_task`.

**Revalidation après correction (28/11, CPU uniquement).** `cargo test --workspace --all-targets --locked`
= 432 passed / 0 failed / 15 ignored (base 427, +5 tests de non-régression), vert aussi sous rustc 1.86.0 ;
`cargo fmt --all -- --check` et `cargo clippy -p claymore-model-clover -p claymore-tensor -p claymore-runtime
--all-targets -- -D warnings` propres ; `m11_4_pinned_checkpoint` rejoué sur le checkpoint épinglé **vert en
664,20 s** ; `m11_4_upstream_differential` rejoué dans les deux modes : **2 tests verts en 1573,95 s,
`routing_mismatches=0 divergences=0** uniquement dans le mode à routage injecté ; ce résultat ne démontre pas la fidélité en routage naturel.
Les corrections C3 et C4 sont numériquement inertes sur le cas épinglé (`pad 248044 ∈ eos`) et C1/C2/C5 ne
touchent pas à l'arithmétique — le différentiel le confirme. Détail complet dans
[`docs/audits/m11.4-review-readiness-2026-11-28.md`](audits/m11.4-review-readiness-2026-11-28.md) §8.

Les défauts R1/R2 de résidence des experts ont été corrigés sur la branche de base M11.3 `feat/m11-3-clover-moe` (commit `6d56e63b71d25725f646cdbf8076a68a14196869`). Les défauts M9 P1/P2/P4/P5/P6/P7/P8/P10 ont été corrigés dans #56 (commit `b556a6704`) ; le complément P4 `58d1518` garde la notification pending, retente le nettoyage après échec et bloque la réclamation jusqu'au succès. Le test ajouté avant correction a échoué comme attendu sur le commit `ea364b8`, puis la CI est devenue verte sur le correctif `58d1518` (run #46164732897, stable + MSRV 1.86). La review thread P4 obsolète est résolue.

**État historique au 28/11/2026, avant les fusions #55/#56 et la clôture de #37 :** La PR #56 restait alors Draft, non fusionnée et empilée sur #55. Les amendements A1–A3 du verdict architecte sont obligatoires avant fusion. Les arbitrages A2-B sont rendus ; les issues #36 et #37 restent ouvertes, et le gate de fidélité #57 est levé pour le développement par la décision C1–C6 du 2026-12-02 ; #57 attend uniquement sa PR documentaire de clôture. #37 est fermée et ne constitue plus un prérequis ouvert de #52. Aucune campagne GPU/VRAM n'est autorisée sans les conditions matérielles propres à #52 et l'autorisation explicite ponctuelle du propriétaire. Le dossier [`docs/audits/m11.4-review-readiness-2026-11-28.md`](audits/m11.4-review-readiness-2026-11-28.md) contient la matrice exigences #51 → implémentation → tests → preuves, les résultats CPU, les changements d'API et les décisions restantes.


## Addendum architecte — verdicts du 28/11/2026

- **#55 : APPROUVÉE AVEC AMENDEMENTS.** B1 (SiLU/sigmoid uniques) et N1 (tests de double release, cache hit/miss, streaming byte-exact, nommage précis) ont été appliqués. La CI doit être verte sur le nouveau HEAD avant fusion.
- **#56 : APPROUVÉE AVEC AMENDEMENTS.** A1 impose PAD optionnel fourni uniquement par la requête ; A2 impose la requalification de toutes les revendications et l'ouverture de #57 ; A3 impose le rejeu checkpoint et différentiel après B1. La PR reste Draft jusqu'à satisfaction de ces amendements.
- **Fidélité (constat historique du 28/11, avant G8) : non établie en routage naturel.** Jeux d'experts divergents dès L01 prefill / L03 preview-continuation ; top-1 différent sur 4/4 lignes de preview. Le top-1 amont de la ligne 1 est au rang 359 dans Claymore. Sur la voie causale GDN, l'erreur layer_output croît de 1,7e-3 à L00 à 5,2e-2 à L39 ; preview ≤ 4,9e-3. Le routage injecté concorde (top-1 identique, top-10 10/10) et ne prouve que le plumbing.
- **LowConfidence threshold=0 :** le test exerce l'acceptation (la condition est strictement `confidence > threshold` et une softmax valide est positive), pas le fallback. Le fallback est exercé par threshold=1.0 ; le dossier doit le dire sans ambiguïté.
- **#52 (état au 28/11/2026) :** alors bloquée par #37 et #57 ; cette photographie est supersédée par la clôture de #37 et la décision C1–C6 du 02/12/2026. Aucune campagne RTX 5090 sans les gates matériels et l'autorisation ponctuelle du propriétaire.


**Audit Tech-Lead complémentaire :** le compteur diagnostique `gdn_committed_tokens` incrémente désormais uniquement les lignes valides du batch causal ; le test avec ligne invalide vérifie que l'état récurrent et le compteur restent cohérents. Correctif `f7ad046`, CI stable/MSRV verte sur le HEAD courant.


## Contrat de fidélité CPU/upstream approuvé — décision architecturale du 2026-12-02

La PR #70 est fusionnée dans `main` au commit `79bd4597cc206d1b7ea933a9593381f3c85c765b`. L'architecte a approuvé le contrat C1–C6 dans son commentaire du 2026-12-02 sur [l'issue #57](https://github.com/zenhit777/Claymore/issues/57#issuecomment-7341180136). La PR #71 (`58ce98fff8cd41a50cda18d533af8f5b5495037e`) a synchronisé la décision et permis la clôture de #57. Le gate de fidélité est levé pour le développement CUDA de M11.5 ; cette décision ne valide pas la campagne matérielle de #52 et n'autorise aucune opération GPU/VRAM.


### C1 — Gate dur G8.4

Les **700 comparaisons** de la matrice G8.4 sous `SdpaBf16` restent l'oracle obligatoire des futurs tests d'étage CUDA : `relL2 ≤ 2⁻⁷` sur chaque paire couche × métrique. Résultat : zéro paire hors borne, pire `relL2 = 0,003992538`, et 700/700 mesures identiques au bit près entre les deux passes. Configuration, nombre, borne et mesures sont immuables. G8.4 doit être rejoué si l'arithmétique de la référence CPU Clover, la variante d'attention, le pin upstream ou le manifeste change. Les bornes CUDA de campagne doivent être pré-définies ; elles ne sont pas automatiquement héritées de G8.4.

### C2 — Métriques d'état G7.5

Les quatre métriques `gdn_conv_state`, `gdn_ssm_state`, `kv_key` et `kv_value` sont désormais `diagnostic_only`. Les résultats historiques restent publiés : G7.5 avait relevé **16 cas hors borne en SdpaBf16** et **12 en F32**. Ces dépassements ne sont ni effacés ni requalifiés en succès ; ils ne sont plus des critères bloquants automatiques. Cette décision n'est ni une amélioration numérique ni une satisfaction rétroactive de G7.5.

### C3 — Sensibilité du routage

Les quatre bornes approuvées, reprises exactement depuis l'artefact G5, sont `expert_set_divergence = 0.5`, `terminal_top1_disagreement = 0.75`, `terminal_top10_disagreement = 0.65` et `routing_layer_disagreement = 0.6954822954822955`. Aucune valeur n'est arrondie, recalculée ou élargie ; la valeur machine complète de la dernière borne est normative.

### C4 — G8.5

G8.5 reste une caractérisation sans seuil d'acceptation automatique. Toute comparaison naturelle future doit publier séparément les résultats du routage naturel et ceux du routage amont injecté. Les résultats injectés ne prouvent jamais la parité du routage naturel.

### C5 — Variante d'attention

`SdpaBf16` est la référence d'acceptation des futurs kernels CUDA. Le défaut de production reste `F32` ; cette décision ne change pas le dtype par défaut et n'autorise pas un basculement implicite vers `SdpaBf16`. Toute évolution du défaut de production nécessite une décision architecturale distincte.

### C6 — Préfixe long et portée des revendications

Les tests d'étage CPU↔CUDA de #52 devront inclure une continuation après un préfixe long d'au moins 128 tokens, dont la longueur sera fixée avant la campagne. Aucune revendication de serving n'est permise sans extension CPU de G8 à ce même préfixe.

### Limites de preuve et conditions M11.5

G8.4 couvre un checkpoint authentique et quatre prompts de 32 tokens maximum ; aucun préfixe long n'a été testé. Les 60 paires GDN de preview comparent 0 à 0 et attestent seulement le caractère read-only. La seule sous-passe avec préfixe non vide est une continuation d'un token après un préfixe de quatre tokens. Les divergences naturelles demeurent observées ; leur interprétation comme sensibilité du modèle BF16 est retenue mais explicitement non démontrée.

Le développement CUDA de Clover peut commencer sous C1–C6. G8.4 reste obligatoire et aucune tolérance ne peut être élargie après mesure. Toute opération consommant de la VRAM exige une autorisation explicite et ponctuelle du propriétaire. Cette PR documentaire n'autorise aucune campagne GPU ni RTX 5090. Les validations matérielles de #52 restent soumises à leurs propres conditions, notamment gel SHA/PTX, CI stable + Rust 1.86, vérification checkpoint/driver, préflight, budget VRAM et autorisation de session.
