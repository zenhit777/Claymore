# Issue #57 — G8 : dossier d'exécution du différentiel de fidélité numérique (2026-12-01)

Statut : **G8.4 satisfait ; G8.5 caractérisé ; contrat C1–C6 approuvé par l'architecte le 2026-12-02**. Le protocole a été appliqué tel que
pré-enregistré : commit `53e7c53aacebd7c9d8dbff6a9a0bfceb5e793c09`,
`docs/audits/issue57-g8-preregistration-2026-12-01.md`.

## 1. Provenance

- Checkpoint amont : `~/models/Clover-35B-A3B-Preview-4b0402b`
  (`CloverPFE/Clover-35B-A3B-Preview`), **authentique** — re-vérification
  `sha256sum -c` des 41 digests épinglés (28 safetensors Xet + 13 non-Xet,
  tables `m11.1-final-2026-11-26-pinned-asset-sha256.txt` et
  `…-nonxet-sha256.txt`) : 41/41 OK avant tout dump.
- upstream : `modeling_clover_moe.py` `2584bd55…`, `sampling_clover_moe.py`
  `56768a0b…` (digests épinglés dans `tools/m11/g8_pinned_digests.json`,
  vérifiés par le dumper avant exécution).
- Torch : 2.12.0+cu130, `cuda_used=false` (CPU, bf16, `attn_implementation=sdpa` —
  l'implémentation que le protocole fixe comme bras de gating ; aucun champ de
  config n'a été modifié, vérification d'invariance de config intégrée au dumper).
- Matrices de référence : **totalement inconnues de l'implémentation testée**
  (le harnais Rust ne lit que les activations journalisées ; le routage est
  injecté tel que décidé amont, jamais re-dérivé).

## 2. Bases et protocole

| élément | SHA |
|---|---|
| base d'exécution (HEAD du code testé) | `d134681e37ab7246c051196580d87bd3e52fedfa` |
| protocole pré-enregistré (§9.2 du protocole) | `53e7c53aacebd7c9d8dbff6a9a0bfceb5e793c09` |
| branche | `feat/issue-57-g8-preregistration` (premier commit = protocole) |

Le harnais encode la borne **en dur** (`const G8_4_BOUND: f64 = 1.0/128.0`),
le code de production ne peut pas la relâcher.

## 3. Reproductibilité des deux passes (§9.3)

- Deux dumps indépendants complets (`run-a`, `run-b`) : 2 486 fichiers chacun
  (40 couches × {stage par couche, router, routage épinglé, états pré/post})
  + états d'attention pour `continuation` (seul sub-passe avec préfixe non
  vide : le contrat de production des couches d'attention en mode *causal* est
  « cache propre, zéro », les passes `prefill`/`g3_*` ont donc un préfixe vide
  — traité comme tel par le harnais ; c'est la définition du préfixe propre).
- `compare_manifests(run-a, run-b)` : **identique byte à byte** (tous les
  SHA-256 de fichiers concordants), passé du dumper consigné dans
  `~/g8-dumps/issue57-g8-2026-12-01/pipeline.log`.
- Manifestes (inventaires SHA-256 complets, **publiés dans le dépôt** sous
  `docs/audits/manifests/`, 2 486 entrées chacun) :
  `docs/audits/manifests/issue-57-g8-run-a.manifest.json` `13167ec5588c0ec14af5078b0c0064fdd9f8ab473cd4a887755f9e6d70eeca70`,
  `docs/audits/manifests/issue-57-g8-run-b.manifest.json` `02062871209c659a26a92fe1b459d017e48a7d8fde41373a726b2f823ae46519`
  **Écart §2.5/§9 résolu :** les deux manifestes complets sont livrés byte-exact dans la PR. Vérification indépendante à ce HEAD : re-sommation SHA-256 des 2 486 fichiers de chaque passe (0 divergence de digest, 0 taille hors concordance, géométrie dtype/shape/éléments cohérente), identité byte à byte des deux inventaires (0 entrée divergente), provenance identique hors `pass_id`. La reproductibilité est désormais vérifiable depuis le dépôt.
- Sub-passes (6) : `preview` (4 tok, causal_mask=False, propre), `prefill`
  (= prompt épinglé, 4 tok, causal), `continuation` (1 tok, préfixe 4,
  positions [4]), `g3_p8`/`g3_p16`/`g3_p31` (3 prompts G3 supplémentaires
  épinglés, préfixe 0 causal — G8.5 exigeait ≥ 3 prompts G3 ; le prompt
  épinglé est le sub-passe `prefill`, ce qui fait 6 sub-passes au total).
  Les 3 prompts G3 additionnels : prompts du jeu G3
  (`docs/audits/fixtures/issue57-g3-prompts.json`, index 1..3), token_ids
  exacts journalisés dans la provenance des manifestes.
- Deux passes d'exécution Claymore sur dumps indépendants : run-a et run-b,
  verdicts identiques (§4) ; le pipeline de dump est donc déterministe byte à
  byte et les métriques reproductibles (worst relL2 identique au bit près).

## 4. Différentiel forcé par couche (G8.2/G8.3)

Harnais : `crates/claymore-model-clover/tests/issue_57_g8_forced_layer.rs`
(ignoré ; `--ignored --nocapture --test-threads 1`). Pour chaque
(sub-passe, couche, bras d'attention) : entrée amont journalisée, états
récurrents/KV amont pré-chargés par l'API additive
`CloverCpuBackend::load_gdn_state`/`load_kv_cache` (documentée G8-only ;
la production ne les appelle jamais), routage amont **injecté** via
`CloverRoutingPlan`, exécution du stage unique via le trait
`CloverGraphBackend`, comparaison aux références amont post-stage. Les
méthodes de préchargement refusent aussi les indices de couche hors plage
sans panic, les types de couche incompatibles et toute géométrie de tenseur
incorrecte ; les tests vérifient que les échecs ne mutent pas l'état.

Métriques par couche : `layer_output` (obligatoire), `gdn_conv_state`,
`gdn_ssm_state`, `kv_key`, `kv_value` (post-stage), plus diagnostics
intermédiaires (`attention_norm_in`, `attention_output`, `moe_output`) — les
diagnostics ne sont **jamais** comptés dans le verdict. Convention : relL2
`‖a−r‖₂ / max(‖r‖₂, ε)` (identique à `m11_4::compare_sample`) ; le rapport de
normes `‖a‖₂/‖r‖₂` est `null` quand `‖r‖` est sous le plancher
(`f64::EPSILON`), jamais clamé. Bornes G8.4 : `relL2 ≤ 2⁻⁷` sur **chaque**
paire gated (SdpaBf16, 2 passes), `|norm_ratio−1| ≤ 2⁻⁷` et `max_abs ≤ 2⁻⁵`
informatifs.

**Résultat (HEAD de réexécution `c4020bdff9`, après correctif d'ordre des
opérandes KV des commits develop `e065639`/`ae5fa11`/`415ee32`) :**

```
run-a: [issue-57][G8] gated_pairs=700 outside=0 worst_rel_l2=3.992538e-3 bound=7.812500e-3 verdict=G8.4 satisfied
run-b: [issue-57][G8] gated_pairs=700 outside=0 worst_rel_l2=3.992538e-3 bound=7.812500e-3 verdict=G8.4 satisfied
```

- 700 paires gated SdpaBf16 par passe, exactement la matrice publiée
  (`g8_4_matrix` des journaux : 6 sub-passes × 40 `layer_output` = 240 ;
  6 × 30 GDN × 2 états = 360 ; 5 sub-passes × 10 couches d'attention × 2 KV
  = 100 — le KV de preview n'est pas une référence requise : contrat
  production = cache read-only en preview, l'invariance est vérifiée
  localement). Plus 280 paires F32 journalisées comme informatives, plus les  diagnostics intermédiaires journalisés. `tools/m11/g8_report.py` recalcule
  cette matrice et **refuse** le verdict (exit 2) sur paire manquante,
  dupliquée, sub-passe absent, pass IDs non distincts ou ligne déclarée
  gated hors bras SdpaBf16. Le contrôle des manifestes valide les SHA-256,
  rejette les entrées malformées et compare aussi dtype/shape/tailles, pas
  seulement le digest du payload. Les tests couvrent ces régressions.
- 0 paire hors borne ; `relL2` maximal 3,992538e-3 (≈ 2⁻⁸, `layer_output`
  L39 / `continuation`), marge ×2 sous la borne. Les **700 paires gated sont identiques
  au bit près entre run-a et run-b** (comparaison directe des deux journaux).
- Ordres de grandeur par métrique (gated, deux passes confondues, identiques) :
  `kv_key` relL2 max 7,05e-4, `kv_value` 5,58e-4, rapports de normes dans
  [0,999978 ; 1,000020] — l'inversion du ratio KV pré-correctif (≈ 1/err) a  disparu ; `gdn_conv_state` max 6,31e-4, `gdn_ssm_state` max 1,02e-3 ;  `layer_output` max 3,99e-3.
- Aucun NaN/Inf : 0 ligne `NON-FINITE` dans les deux journaux.
- Sous routage injecté, toutes les sub-passes G3 (`g3_p8`/`g3_p16`/`g3_p31`)
  sont inside : les formules par couche ne reproduisent pas l'amplification
  G3/G7. La comparaison cumulative plein-graphe naturel vs injecté est
  exécutée séparément (§5) ; elle ne résout pas les écarts naturels résiduels
  documentés par G3/G7.
- Table complète couche×métrique : `docs/audits/issue57-g8-table-2026-12-01.md`
  (`tools/m11/g8_report.py`, merge worst-wins des deux passes — pas de moyenne).

## 5. G8.5 : plein graphe naturel vs routage injecté

La première exécution plein-graphe (`c4020bd`, journal
`issue-57-g8-g85-run-a-2026-12-01.json`) est conservée comme **trace
historique, mais ses mesures ne sont plus probantes** : elle capturait
L39 après `final_norm` et renormalisait les logits une seconde fois.
Le correctif TDD est couvert par
`g85_full_graph_recorder_captures_pre_final_norm_hidden` et
`g85_lm_head_consumes_the_already_normalized_graph_output`. Les valeurs
de cette première exécution (dont les ratios proches de 1) sont donc
supersédées et ne doivent pas être utilisées pour conclure.

**Exécution corrigée faisant foi** : `g8_5_full_graph_natural_vs_injected`,
sur le harnais corrigé au commit `79d2de3323d1a6fe2f987541f138c0f5b40d733f`,
republiée par `730866cd17aa6f03d15466a102c566ccabd413d0`, exit 0,
4 584 s (1 h 16 min 27 s), journal
`issue-57-g8-g85-g3-variants-run-a-2026-12-01.json` et console
`issue-57-g8-g85-g3-variants-run-a-console-2026-12-01.txt`. Le HEAD
actuel `36db728d33fc0fa0c4113321dedbf906a1e9cfc7` ajoute ensuite du
formatage, les artefacts republiés et un test non-identitaire de
`final_norm` ; aucun changement sémantique du chemin exécuté n'intervient
après `79d2de3`.

Harnais : forward causal complet (embed → 40 couches → `final_norm` →
`lm_head`) du prompt épinglé (`prefill`) et des trois prompts G3
(`g3_p8`, `g3_p16`, `g3_p31`), bras **naturel** (routage Claymore)
et bras **injecté** (plan amont substitué à chacune des 40 couches,
compteur de swaps vérifié), en SdpaBf16 et F32. Les sorties de chaque
couche, les états GDN/KV et les logits sont comparés aux références
amont. La métrique de synthèse est le pire `relL2` sur ces sorties,
états et logits, par prompt et par bras. **Caractérisation seule :
aucune borne assertée, jamais gated.**

| prompt | SdpaBf16 naturel | SdpaBf16 injecté | ratio | F32 naturel | F32 injecté | ratio |
|---|---:|---:|---:|---:|---:|---:|
| `prefill` | 0,773327 | 0,242454 | 3,190 | 0,806586 | 0,322898 | 2,498 |
| `g3_p8` | 0,616229 | 0,192354 | 3,204 | 0,587545 | 0,255121 | 2,303 |
| `g3_p16` | 0,506977 | 0,167706 | 3,023 | 0,484322 | 0,207725 | 2,332 |
| `g3_p31` | 0,435895 | 0,121088 | 3,600 | 0,436834 | 0,165917 | 2,633 |

Ces ratios comparent les pires valeurs agrégées de chaque bras ; ils ne
prétendent pas comparer un même tenseur/layer précis. Les lignes brutes
per-métrique et par couche sont publiées dans le JSON. La comparaison A3/G8.5 doit être lue selon le domaine des éléments mesurés (échantillon stridé contre tenseur complet), comme détaillé au §5.1 ; les valeurs A3 ne sont pas directement substituables aux maxima full-tensor G8.5. Les ratios 3,02–3,60 restent des ratios de maxima full-tensor par bras, et non une comparaison du même tenseur/layer. Ils restent une caractérisation, sans seuil d'acceptation ni conclusion architecturale automatique.

La campagne comporte **64 forwards complets** : 4 prompts ×
{naturel, injecté} × {SdpaBf16, F32}, plus 4 prompts × 12 variantes
SdpaBf16 sous routage amont injecté à chaque couche. Les 12 variantes
reprennent les familles G3 : quatre perturbations ULP BF16 des logits
routeur (seeds 1/2, ±1 ULP, L00), quatre ordres de réduction du routeur
(bloqué 64/256, pairwise, inverse), et quatre perturbations ULP BF16 de
l'entrée de L00. Référence : baseline injectée du même prompt.

- Les huit variantes routeur (logits ULP et ordres de réduction) donnent
  un delta exactement nul sur les quatre prompts : le plan amont reste
  appliqué, les logits perturbés ne peuvent pas le remplacer.
- Les quatre variantes d'entrée L00 donnent des deltas non nuls ; leur
  pire `relL2` varie de 0,0576 à 0,3612. À routage fixé, la perturbation
  de l'opérande initial se propage dans la chaîne résiduelle.

Le journal corrigé contient 13 552 enregistrements (13 552 objets
`rows`, 201 453 lignes JSON après pretty-print), 0 non-fini et le
processus termine avec exit 0. Le run G8.5 corrigé est une seule passe
(`run-a`) ; l'exigence des deux passes s'applique au gate G8.4, pas à
cette caractérisation G8.5. Le rapport G8.5 reste descriptif : aucun
seuil d'acceptation n'a été ajouté et aucune décision architecte de
clôture n'est présumée.

### 5.1 Réconciliation A3 / G8.5 — domaines de mesure différents

Le contrôle A3 `natural_routing_matches_upstream_with_attention_sdpa_bf16` sur `prefill` rapporte `gdn_ssm_state` L25 `relL2=2.430271` et `kv_value` L35 `relL2=1.081456`. Le résumé G8.5 annonce `0.773327` comme pire valeur naturelle SdpaBf16 du même sub-passe. L'audit du code explique pourquoi ces nombres ne sont pas directement comparables :

- A3 (`m11_4_upstream_differential.rs::compare_sample`) calcule son `relL2` sur les seuls éléments échantillonnés (`reference.values`, lus aux positions `position * stride`). Les agrégats `row_absmax` et `row_sum_squares` couvrent séparément le tenseur entier, mais le `worst_rel_l2` imprimé correspond à l'échantillon.
- G8.5 (`issue_57_g8_forced_layer.rs::measure`) calcule `relL2` sur l'intégralité des tableaux `actual` et `reference` des états capturés, puis inclut ces valeurs dans le maximum `worst`.

Les deux fonctions utilisent bien un plancher `f64::EPSILON`, mais les vecteurs/normes au numérateur et au dénominateur ne sont pas les mêmes : A3 = sous-échantillon stridé ; G8.5 = tenseur complet. Les valeurs 2.430271 et 1.081456 ne démontrent donc pas, à elles seules, un défaut ou une omission dans G8.5. **La réserve de l'auditeur est fondée sur une comparaison de métriques de domaines différents ; elle est maintenant expliquée par le code, et non par une différence de formule nominale.**

Cette réconciliation est désormais directement vérifiable : le crosswalk exécuté sur le checkpoint authentique publie, pour les mêmes états du prompt `prefill`, `a3_sampled_rel_l2` et `rel_l2` full-tensor côte à côte. Il confirme l'identité des 3 040 valeurs de référence A3/G8 échantillonnées (0 divergence : conv 0/1 440, SSM 0/960, KV 0/640) et conserve les deux domaines de mesure distincts. Ne pas comparer numériquement ces deux `relL2` comme s'ils étaient la même statistique. Les ratios G8.5 restent des ratios de maxima full-tensor par bras ; ils ne sont pas des comparaisons du même tenseur/layer et restent une caractérisation, non un seuil d'acceptation.

Le crosswalk TDD a été implémenté puis exécuté avec succès dans le harnais (tests d'abord, commits `955e3bbb6b2f34300bc289a19d66d07114dc6bf5` puis `a4333a7ce52281f448b35be4df449c6e9dce4172`, avec correction ultérieure de l'assertion de comparaison à la précision native f32). Pour le prompt `prefill`, il lit les strides et les échantillons du fixture A3 épinglé, vérifie que les IDs de prompt et les valeurs de référence échantillonnées correspondent au dump G8 complet, puis journalise `a3_sampled_rel_l2` à côté du `rel_l2` full-tensor pour chaque état GDN/KV. Pour KV, il reproduit l'agrégation A3 par ligne de token (pire ligne), pas une réduction aplatie. L'exécution authentique CPU du 2026-12-02 a terminé avec `1 passed; 0 failed`, sur 13 552 enregistrements. Les 3 040 valeurs de référence échantillonnées sont identiques à la précision native ; les 7 744 mesures full-tensor comparables sont inchangées bit-à-bit. Le crosswalk ne modifie ni les tolérances ni l'arithmétique de production.

Autre limite d'interprétation : les 60 paires GDN de `preview` (30 couches × 2 états) comparent l'état propre à l'état propre (0 contre 0) et sont donc triviales ; elles vérifient l'invariance/read-only du preview, pas l'évolution d'un état récurrent non vide. La seule sous-passe G8.4 avec préfixe non vide est `continuation` (1 token après un préfixe de 4 tokens). Ce point doit être explicite dans l'interprétation architecturale de G8.4.

Bras A3 naturel re-joués sur le HEAD final (exit 0) :
`issue-57-g8-a3-natural-prefill-console-2026-12-01.txt`(`natural_routing_matches_upstream_to_the_routing_frontier`, F32
informatif, 44,8 s — accord des jeux d'experts jusqu'à la frontière de
routage, preview L0–L6) ; `issue-57-g8-a3-sdpa-console-2026-12-01.txt`
(`natural_routing_matches_upstream_with_attention_sdpa_bf16`, bras de
gating G7.5, 44,1 s) ; `issue-57-g8-a3-pinned-console-2026-12-01.txt`
(`pinned_upstream_routing_matches_the_full_numeric_chain` = contrôle
injecté full-graph par couches épinglées, 56,9 s). Constat inchangé :
l'accord naturel s'arrête à la frontière de routage ; ces contrôles ne
sont pas comptés comme preuve de fidélité des formules par couche.

## 6. Premier divergent et sous-stage

Aucune paire gated hors borne → pas de premier divergent dans le périmètre
G8.2/G8.3. Pour les cas connus hors périmètre G8.2 (divergences naturelles
causales G3/G7), les preuves de sous-stade préexistantes sont re-jouées §7 et
les journaux publiés G3/G7 demeurent la référence.

## 7. Preuves des points 8 du cadrage
`docs/audits/logs/issue-57-g8-point8-evidence-2026-12-01.txt` :
- **arrondis BF16 SiLU/up** : `issue_57_bf16_silu_up_rounding` — 5/5 OK
  (bits épinglés torch, discriminations : un arrondi en amont du SiLU est
  rejeté par les cas qui séparent les formules).- **ordre `recurrent_commit`** : `issue_57_gdn_lifecycle` (6/6 OK :
  `causal_commit_advances_state_exactly_once`,
  `incremental_commit_equals_batched_commit_bitwise`,
  `invalid_tokens_do_not_advance_recurrent_state`, …) et
  `issue_57_gdn_causal_stage_isolation` (5/5 OK : commit épinglé bit-identique).
- **masquage des lignes invalides en preview** :
  `claymore-tensor::clover_gdn` — `preview_is_read_only_and_masks_invalid_tokens`,
  `block_preview_preserves_nan_from_invalid_queries_and_values`,
  `preview_with_all_tokens_invalid_returns_zero_without_nan`,
  `recurrent_commit_preserves_nan_output_for_invalid_query_without_state_commit`,
  `invalid_tokens_do_not_change_recurrent_state` (suite tensor : 126+14+1 OK).
- **registre contracts/dispatch des primitives** : `m11_5_wp0_router_parity`
  (3/3 OK — routeur dispatché bit-identique à `route_batched` et suit la règle
  amont gather+clamp ; `silu_mul_up` dispatché bit-identique à la formule MoE).

## 8. Divergences corrigées / ouvertes

- **Aucune correction de code de production** : le différentiel forcé n'a
  localisé aucun défaut d'arithmétique par couche ; rien n'a donc été « corrigé
  par élargissement » ni autrement. (Seul le harnais G8 a reçu des ajouts
  additifs : API de pré-chargement des états, outil de dump, outil de rapport.)
- Divergences naturelles causales G3/G7 : **inchangées, hors périmètre G8.2**,
  caractérisées par les runs amplification §4 (`g3_*` sous routage injecté :
  tout inside → les formules par couche ne reproduisent pas l'amplification)
  et des journaux publiés G3/G7. Le bras plein-graphe G8.5 (§5) précise
  l'attribution : le routage naturel **amplifie matériellement** l'écart
  cumulatif par rapport au bras injecté (ratio des pires relL2 : 3,02–3,60
  en SdpaBf16). Le bras injecté conserve toutefois un écart non nul à l'amont
  (pire relL2 0,121–0,242), donc le routage n'est pas l'unique source.
  G8.5 reste une caractérisation sans seuil d'acceptation ; les écarts
  naturels ne sont pas corrigés. La décision architecturale C1–C6 du 2026-12-02
  lève le gate de fidélité pour le développement M11.5 ; #57 reste ouverte
  uniquement en attente de sa PR documentaire et #52 reste ouverte pour ses
  propres travaux et conditions matérielles.

## 9. Reproduction

Empreinte d'environnement (identique pour dumps, runs et contrôles) :
rustc 1.100.0 (0ef1bc386 2026-11-09) / cargo 1.100.0 ; torch 2.12.0+cu130
(CPU) ; AMD Ryzen 9 7950X3D (16 threads pour les runs :
`RAYON_NUM_THREADS=8 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8`) ; noyau
6.18.58.1-microsoft-standard-WSL2. Wall times : dumps ≈ 13 s/passe ;
runs forcés ≈ 10 min/passe ; G8.5 902 s ; contrôles A3 44–57 s. Exit
codes : tous 0 (lignes `G8_RUN-[AB]_EXIT`/`G85_EXIT`/`A3_EXIT` dans les
consoles ou sorties de service). Le rejeu G8.5 corrigé avec variantes a
pris 4 584 s (1 h 16 min 27 s) ; l'ancienne exécution 902 s est historique
et ses mesures sont invalidées par le défaut de double normalisation.

Refs fixes (jamais `git rev-parse HEAD`, qui dérive avec les commits de code) :
`CLAYMORE_M11_G8_PROTOCOL_SHA=53e7c53aacebd7c9d8dbff6a9a0bfceb5e793c09` et
`CLAYMORE_M11_G8_BASE_SHA=d134681e37ab7246c051196580d87bd3e52fedfa` sont passés
littéralement.

```sh
# G8.1 dump run-a (CPU, ~13 s ; idem run-b avec --pass-id run-b --out …/run-b)
python3 tools/m11/g8_dump.py \
    --checkpoint ~/models/Clover-35B-A3B-Preview-4b0402b \
    --out ~/g8-dumps/issue57-g8-2026-12-01/run-a --pass-id run-a \
    --g3-prompts docs/audits/fixtures/issue57-g3-prompts.json --g3-count 4

# comparaison des manifestes des deux passes (attendu : identique byte à byte)
python3 - <<'PY'
import json, sys
sys.path.insert(0, "tools/m11")
import g8_dump
a = json.load(open("/home/sjteb/g8-dumps/issue57-g8-2026-12-01/run-a.manifest.json"))
b = json.load(open("/home/sjteb/g8-dumps/issue57-g8-2026-12-01/run-b.manifest.json"))
g8_dump.compare_manifests(a, b)
print("byte-identical", len(a["files"]), "files")
PY

# G8.2/G8.3 run forcé run-a (CPU, ~9,5 min ; idem run-b avec PASS_IDS=run-b
# et OUT=…run-b…)
CLAYMORE_M11_G8_OUT=docs/audits/logs/issue-57-g8-run-a-2026-12-01.json \
CLAYMORE_M11_CHECKPOINT=$HOME/models/Clover-35B-A3B-Preview-4b0402b \
CLAYMORE_M11_G8_DIR=$HOME/g8-dumps/issue57-g8-2026-12-01 \
CLAYMORE_M11_G8_PASS_IDS=run-a \
CLAYMORE_M11_G8_PROTOCOL_SHA=53e7c53aacebd7c9d8dbff6a9a0bfceb5e793c09 \
CLAYMORE_M11_G8_BASE_SHA=d134681e37ab7246c051196580d87bd3e52fedfa \
RAYON_NUM_THREADS=8 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 \cargo test -p claymore-model-clover --release --locked \
    --test issue_57_g8_forced_layer -- --ignored --nocapture --test-threads 1 \
    g8_forced_layer_differential

# G8.5 full-graph naturel vs injecté (CPU, ~25 min ; journal JSON via OUT)
# (campagne de variantes G3 : même commande avec
#  CLAYMORE_M11_G85_OUT=docs/audits/logs/issue-57-g8-g85-g3-variants-run-a-2026-12-01.json
#  — le test exécute alors les 12 variantes en plus, ~82 min)
CLAYMORE_M11_G85_OUT=docs/audits/logs/issue-57-g8-full-graph-2026-12-01.json \
CLAYMORE_M11_CHECKPOINT=$HOME/models/Clover-35B-A3B-Preview-4b0402b \
CLAYMORE_M11_G8_DIR=$HOME/g8-dumps/issue57-g8-2026-12-01 \
CLAYMORE_M11_G8_PASS_IDS=run-a \
CLAYMORE_M11_G8_PROTOCOL_SHA=53e7c53aacebd7c9d8dbff6a9a0bfceb5e793c09 \
CLAYMORE_M11_G8_BASE_SHA=d134681e37ab7246c051196580d87bd3e52fedfa \
RAYON_NUM_THREADS=8 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 \
cargo test -p claymore-model-clover --release --locked \
    --test issue_57_g8_forced_layer -- --ignored --nocapture --test-threads 1 \
    g8_5_full_graph_natural_vs_injected

# contrôles A3 naturels (bras distincts, jamais la preuve des formules)
CLAYMORE_M11_CHECKPOINT=$HOME/models/Clover-35B-A3B-Preview-4b0402b \
RAYON_NUM_THREADS=6 OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 \
cargo test -p claymore-model-clover --release --locked \
    --test m11_4_upstream_differential -- --ignored --nocapture --test-threads 1 \
    natural_routing_matches_upstream_to_the_routing_frontier
CLAYMORE_M11_CHECKPOINT=$HOME/models/Clover-35B-A3B-Preview-4b0402b \
RAYON_NUM_THREADS=6 OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 \
cargo test -p claymore-model-clover --release --locked \
    --test m11_4_upstream_differential -- --ignored --nocapture --test-threads 1 \
    natural_routing_matches_upstream_with_attention_sdpa_bf16
CLAYMORE_M11_CHECKPOINT=$HOME/models/Clover-35B-A3B-Preview-4b0402b \RAYON_NUM_THREADS=6 OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 \
cargo test -p claymore-model-clover --release --locked \
    --test m11_4_upstream_differential -- --ignored --nocapture --test-threads 1 \    pinned_upstream_routing_matches_the_full_numeric_chain

# preuves des points 8 (section 8 du protocole)
cargo test -p claymore-tensor
cargo test -p claymore-model-clover --release --locked \
    --test issue_57_bf16_silu_up_rounding
cargo test -p claymore-model-clover --release --locked --test issue_57_gdn_lifecycle
cargo test -p claymore-model-clover --release --locked --test issue_57_gdn_causal_stage_isolation
cargo test -p claymore-model-clover --release --locked --test m11_5_wp0_router_parity

# table + verdict (refuse le verdict si matrice non exhaustive — exit 2)
python3 tools/m11/g8_report.py \
    --journal docs/audits/logs/issue-57-g8-run-a-2026-12-01.json \
    --journal docs/audits/logs/issue-57-g8-run-b-2026-12-01.json \
    --manifest ~/g8-dumps/issue57-g8-2026-12-01/run-a.manifest.json \
    --manifest ~/g8-dumps/issue57-g8-2026-12-01/run-b.manifest.json \
    --out docs/audits/issue57-g8-table-2026-12-01.md
```

Artefacts et digests SHA-256 (table complète :
`docs/audits/issue57-g8-table-2026-12-01.md`, verdict cumulé 1 400 paires
gated, 0 hors borne, reproductibilité manifests : **identique**, 2 486
fichiers, dumps régénérés avec les logits `lm_head` — la version
précédente sans logits est archivée hors repo sous `*.nologits`) :

| artefact | SHA-256 |
|---|---|
| `docs/audits/logs/issue-57-g8-run-a-console-2026-12-01.txt` | `293f4bacdde13dd2bc92f660bdc94d1b4d27e3f79dd0b684c7c68c24a9089319` |
| `docs/audits/logs/issue-57-g8-run-b-console-2026-12-01.txt` | `5e2d48ba409c1ce39527cf5c237f1fa51aa3b33247fccfc09a36e388724b091a` |
| `docs/audits/logs/issue-57-g8-run-a-2026-12-01.json` | `a5f74dfb4fb64560291a42fa030641340fe483aacafce0c53a22073d763f9d9e` |
| `docs/audits/logs/issue-57-g8-run-b-2026-12-01.json` | `a1db66541ac5f4aa4bc73f5bd180a16eb5ab651e11ec9be8c2105a171118db29` |
| `docs/audits/logs/issue-57-g8-g85-run-a-console-2026-12-01.txt` (historique, non probant) | `7d8b56fb259ac35814bd2074934d92189384ce3cb752f92c59f25f95d4a6d0bc` |
| `docs/audits/logs/issue-57-g8-g85-run-a-2026-12-01.json` (historique, non probant) | `2c1a84fd4bad33abdcd08c26da7c70b6fcd8f4e61b982af7baa852ef16517c82` |
| `docs/audits/logs/issue-57-g8-g85-g3-variants-run-a-console-2026-12-01.txt` (rejeu corrigé) | `6337367292a103f2252c230edbea5e0da25ee8a18b367db05b40f6b9ce81fff2` |
| `docs/audits/logs/issue-57-g8-g85-g3-variants-run-a-2026-12-01.json` (rejeu corrigé, 13 552 enregistrements) | `627b07144ce870ea78800829a121e5484c5a3dab5d1d82f02f042544a1ccf171` |
| `docs/audits/logs/issue-57-g8-a3-natural-prefill-console-2026-12-01.txt` | `48d5c27addc002f7536624e589c57520c3c07c8989dbe1d3e025e2063ddade3c` |
| `docs/audits/logs/issue-57-g8-a3-sdpa-console-2026-12-01.txt` | `eb94072024f5b780575666a91935127055da9aed44a25204e10bb6e5b4ff60c0` |
| `docs/audits/logs/issue-57-g8-a3-pinned-console-2026-12-01.txt` | `cf7e842cdfaa31099694f216063ae89f01c4d1c65085f71b1068b940c6d7acea` |
| `docs/audits/logs/issue-57-g8-point8-evidence-2026-12-01.txt` | `ae2344d7d22019518115755997c80128a10ad1c8e8b1d82831f5345026972bcd` |
| `docs/audits/issue57-g8-table-2026-12-01.md` | `ce3ab4ed261018250eca85dad1cd44d413814814feea1473bea60478db34dc2b` |
| `tools/m11/g8_dump.py` (version avec logits `lm_head` par sub-passe) | `d1f0d0d3d30c2bc0a9ab448de8879f04ff7bf9142306b8381e7584f046d82031` |
| `tools/m11/g8_report.py` (gate d'exhaustivité + validation stricte des manifestes, liaison manifeste↔journal, contrôle des références préenregistrées des journaux) | `a4635374e1ec030b96a85ef052f556a568571bbee7655553419402787ba053af` |
| `tools/m11/test_g8_report.py` (tests TDD : manifestes, arm gated, liaison passe, références journal) | `6682be0d4f541d1b16a3c2c9fad136e776977445e7b8a614fff0009a56d936fa` |
| `crates/claymore-model-clover/src/cpu_backend.rs` (API de préchargement G8, indices bornés ; empreinte recalculée — l'ancienne datait d'avant `24151e3`, non modifiée depuis) | `64a4596d2c399e3de1f679d900a318cf00776dd2a72bf1f4a4c70fd09b6d81ac` |
| `tools/m11/g8_pinned_digests.json` | `37a9d82829f09a295fb9dd86fbdcc7f524adaccb3bc197dd0ea221b43ad8e3cb` |
| `crates/claymore-model-clover/tests/issue_57_g8_forced_layer.rs` (HEAD courant : crosswalk A3/G8.5 + fmt + correctif de la comparaison d'identité de référence) | `2d2fbb632c0bc1034bf2ac1d4f36bcd728c648efab26330abe8c931730c8592b` |
| `docs/audits/manifests/issue-57-g8-run-a.manifest.json` (publié, 2 486 entrées) | `13167ec5588c0ec14af5078b0c0064fdd9f8ab473cd4a887755f9e6d70eeca70` |
| `docs/audits/manifests/issue-57-g8-run-b.manifest.json` (publié, 2 486 entrées) | `02062871209c659a26a92fe1b459d017e48a7d8fde41373a726b2f823ae46519` |
| `docs/audits/logs/issue-57-g8-g85-a3-crosswalk-run-a-2026-12-02.json` (rejeu crosswalk A3/G8.5, run-a, CPU, 13 552 enregistrements, 2 domaines) | `1b908c009dfba5f95b1a909cac4c2476165d57d31e8e0e3f98ace45996b7b54a` |

**Inventaire SHA-256 — recalculé byte-exact.** Les digests de la table ci-dessus correspondent au HEAD de clôture de cette mission de validation (crosswalk A3/G8.5 + correction de l'assertion d'identité de référence + publication des manifestes). Les quatre entrées autrefois signalées comme périmées (`g8_report.py`, `test_g8_report.py`, `issue_57_g8_forced_layer.rs`, `cpu_backend.rs`) ont été re-sommées contre le HEAD courant ; l'écart `cpu_backend.rs` provenait d'une empreinte antérieure au commit `24151e3`, le fichier n'ayant été modifié ni par cette mission ni par les commits du crosswalk. Les deux manifestes sont publiés dans le dépôt. Le journal du rejeu crosswalk A3/G8.5 (run-a, CPU) est listé dans la table.

Les journaux d'exécution (`*.json`) publient la matrice gated promise
(`g8_4_matrix`), les 2 840 lignes (gated + F32 informatif + diagnostics)
par passe en format machine-readable, et sont la source recalculée par
`tools/m11/g8_report.py`. Les 700 paires gated de run-a et de run-b sont
**identiques au bit près** (mesuré sur les deux journaux ci-dessus) :
déterminisme de bout en bout établi.

## 10. Verdict

**G8.4 SATISFAIT** — sur les deux passes indépendantes (`run-a`, `run-b`),
700 paires gated SdpaBf16 par passe, exactement la matrice `g8_4_matrix`,
**0 paire hors `relL2 ≤ 2⁻⁷`**, worst `relL2 = 3.992538e-3`
(identique au bit près entre les deux passes), 0 non-fini. Aucune tolérance
n'a été relâchée.

**G8.5 exécuté et réconcilié avec A3 (§5.1)** : le rejeu corrigé plein-graphe
et le crosswalk A3/G8.5 ont été exécutés sur le checkpoint authentique.
Les domaines de mesure sont maintenant explicitement rapprochés sans
confondre les statistiques échantillonnées et full-tensor. Le routage naturel
amplifie l'écart à l'amont par rapport au routage injecté (ratio des pires
relL2 3,02–3,60 en SdpaBf16), mais le bras injecté conserve un écart non nul.
Les 12 variantes G3 sont exécutées ; aucune borne nouvelle n'est introduite
et la décision architecte du 2026-12-02 est rendue et consignée en §12.

La preuve G8.2/G8.4 porte sur la fidélité arithmétique par couche sous
entrée/états/routage amont forcés ; elle ne vaut pas conformité du
comportement naturel. Les divergences naturelles G3/G7 restent ouvertes
et non résolues (§5, §8). #57 et #52 restent ouvertes. Au HEAD `ea0750f`, la PR était Ready for review avec APPROVE Tech-Lead ; elle est repassée en Draft pendant la résolution des réserves de traçabilité et de métriques.

## 11. Crosswalk A3/G8.5 — rejeu CPU (2026-12-02)

Rejeu complet `g8_5_full_graph_natural_vs_injected` en **CPU seul** (aucun
GPU/CUDA/kernel/VRAM ; `cuda_used=false` dans la provenance des dumps), passe
`run-a`, checkpoint authentique, dumps `issue57-g8-2026-12-01`. Sortie :
`docs/audits/logs/issue-57-g8-g85-a3-crosswalk-run-a-2026-12-02.json`
(empreinte §9). Durée murale 1 h 20 min 02 s (4802,46 s de test), build
release déjà en cache. `test result: ok. 1 passed; 0 failed`.

**Couverture exécutée** : 4 prompts (`prefill` épinglé, `g3_p8`, `g3_p16`,
`g3_p31`) × 2 bras (`natural`, `injected`) × 12 variantes G3
(`router_logits_ulp_{up,down}_{s1,s2}`, `router_order_{blocked_64,blocked_256,pairwise,reverse}`,
`layer0_input_ulp_{up,down}_{s1,s2}`) × 2 arrières d'attention (SdpaBf16,
F32) × 40 couches. **13 552 enregistrements** (même matrice que le rejeu
corrigé du 2026-12-01) : `full_graph` 2 624, `full_graph_state` 5 120,
`g3_variant_delta` 5 808.

**Deux domaines de mesure présents dans le journal** :
- full-tenseur G8.5 (`rel_l2`) : 13 552 valeurs, **0 non-finie**, max 8,066e-1 ;
- échantillonné A3 (`a3_sampled_rel_l2`, sous-passe épinglée uniquement) :
  1 280 valeurs, **0 non-finie**, max 2,430.

**Identité des valeurs de référence A3/G8** : l'assertion d'identité
`assert_a3_sample_matches` compare, à chaque indice échantillonné, la
référence du dump G8 (f32/bf16) aux `sample_values` du fixture A3 épinglé.
Vérification indépendante des 3 040 valeurs échantillonnées de la sous-passe
épinglée : **conv 0/1 440, ssm 0/960, kv 0/640 de divergence** à la précision
native (le harnais transpose le KV `[1, têtes, tokens, dim]` en token-major
avant comparaison, comme dans `kv_token_major`). Les références A3 et G8 sont
identiques.

**Correction d'un défaut de test (harnais uniquement)** : la première
exécution a échoué sur `prefill/L00/gdn_ssm_state` indice échantillonné 6
(`left=0.00015406277088914067` vs `right=0.0001540627708891407`, écart d'1
ULP f64). Cause : `serde_json` désérialise les flottants **sans arrondi
correct au bit près** ; la comparaison exacte `f64::from(f32) == as_f64()`
rejetait donc des valeurs pourtant identiques. Ce n'était **pas** un écart
A3/G8 (prouvé ci-dessus à 0/3 040). Correction : comparaison à la précision
native de la référence (`f32`), qui continue de refuser toute différence
réelle à la précision de stockage. **Aucune tolérance de mesure ni
arithmétique de production n'a été modifiée.** Après correction, le rejeu va
au bout et le crosswalk valide tous les indices.

**Valeurs full-tenseur G8.5 inchangées** : comparaison clé à clé entre ce
journal crosswalk et le rejeu corrigé du 2026-12-01 (`627b0714…`) : **7 744 /
7 744 clés en commun identiques au bit près, 0 valeur divergente, 0 clé
unique**. L'ajout du domaine échantillonné A3 n'a altéré aucune mesure
full-tenseur existante.

**Aucun écart A3/crosswalk à signaler.** La réconciliation des domaines
A3/G8.5 est exécutée et documentée ; le verdict numérique G8.5 reste une
caractérisation, sans seuil d'acceptation ni décision architecturale présumée.

## 12. Décision architecturale post-G8 — contrat C1–C6 (2026-12-02)

L'architecte a rendu sa décision écrite sur [l'issue #57](https://github.com/zenhit777/Claymore/issues/57#issuecomment-7341180136), après fusion de la PR #70. Cette section met à jour le statut décisionnel du présent rapport ; elle ne modifie aucun résultat, journal, manifeste de mesure ni empreinte expérimentale. Le fixture de décision G7.5 est amendé conformément à C2 ; son original du 2026-12-01 est archivé séparément. Les deux fixtures de comparaison dérivées sont régénérées sans altérer les journaux sources.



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

### Limites de preuve et conditions M11.5

G8.4 couvre un checkpoint authentique et quatre prompts de 32 tokens maximum ; aucun préfixe long n'a été testé. Les 60 paires GDN de preview comparent 0 à 0 et attestent seulement le caractère read-only. La seule sous-passe avec préfixe non vide est une continuation d'un token après un préfixe de quatre tokens. Les divergences naturelles demeurent observées ; leur interprétation comme sensibilité du modèle BF16 est retenue mais explicitement non démontrée.

Le développement CUDA de Clover peut commencer sous C1–C6. G8.4 reste obligatoire et aucune tolérance ne peut être élargie après mesure. Toute opération consommant de la VRAM exige une autorisation explicite et ponctuelle du propriétaire. Cette PR documentaire n'autorise aucune campagne GPU ni RTX 5090. Les validations matérielles de #52 restent soumises à leurs propres conditions, notamment gel SHA/PTX, CI stable + Rust 1.86, vérification checkpoint/driver, préflight, budget VRAM et autorisation de session.


### G8.5 : résultats et interprétation

En `SdpaBf16`, les pires `relL2` naturel/injecté sont 0,773327/0,242454 (`prefill`), 0,616229/0,192354 (`g3_p8`), 0,506977/0,167706 (`g3_p16`) et 0,435895/0,121088 (`g3_p31`), soit des ratios de maxima 3,190 ; 3,204 ; 3,023 ; 3,600. En F32 informatif, les ratios sont 2,498 ; 2,303 ; 2,332 ; 2,633. Ces ratios comparent les maxima agrégés des bras et non le même tenseur/couche ; le bras injecté garde un écart non nul à l'amont. Les anciennes mesures issues de la capture après `final_norm` et de la double normalisation restent historiques, explicitement invalidées.

L'interprétation architecturale retenue est une sensibilité du modèle BF16 avec accumulation par couche et amplification par les bascules discrètes du routage. Elle est **retenue mais non démontrée**. Le plancher G3 naturel ne couvre qu'un point d'injection L00.

### C6 — Préfixe long et portée des revendications

Un seul checkpoint authentique et quatre prompts de 32 tokens maximum ont été utilisés ; aucun préfixe long n'est couvert. Les 60 paires GDN de preview comparent 0 à 0 (invariance/read-only) ; seule la continuation a un préfixe non vide, quatre tokens suivis d'un token. Les tests d'étage CPU↔CUDA de #52 doivent ajouter une continuation après un préfixe long d'au moins 128 tokens, fixé avant campagne. Aucune revendication de serving n'est permise sans extension CPU de G8 à ce même préfixe.
