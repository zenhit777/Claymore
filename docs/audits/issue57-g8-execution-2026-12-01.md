# Issue #57 — G8 : dossier d'exécution du différentiel de fidélité numérique (2026-12-01)

Statut : **exécution terminée** — verdict §10. Protocole appliqué tel que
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

- Deux dumps indépendants complets (`run-a`, `run-b`) : 2 480 fichiers chacun
  (40 couches × {stage par couche, router, routage épinglé, états pré/post})
  + états d'attention pour `continuation` (seul sub-passe avec préfixe non
  vide : le contrat de production des couches d'attention en mode *causal* est
  « cache propre, zéro », les passes `prefill`/`g3_*` ont donc un préfixe vide
  — traité comme tel par le harnais ; c'est la définition du préfixe propre).
- `compare_manifests(run-a, run-b)` : **identique byte à byte** (tous les
  SHA-256 de fichiers concordants), passé du dumper consigné dans
  `~/g8-dumps/issue57-g8-2026-12-01/pipeline.log`.
- Manifestes (inventaires SHA-256 complets) :
  `run-a.manifest.json` `eeff9f76…`, `run-b.manifest.json` `a5d5d962…`
  (hors repo, trop volumineux pour un commit ; les SHA-256 de chaque fichier
  sont dans les manifestes et les digests agrégés sont repris §9).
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
`CloverGraphBackend`, comparaison aux références amont post-stage.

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
  localement). Plus 280 paires F32 journalisées comme informatives, plus les
  diagnostics intermédiaires journalisés. `tools/m11/g8_report.py` recalcule
  cette matrice et **refuse** le verdict (exit 2) sur paire manquante,
  dupliquée ou sub-passe absent.
- 0 paire hors borne ; `relL2` maximal 3,992538e-3 (≈ 2⁻⁸, `layer_output`
  L39 / `continuation`), marge ×2 sous la borne. Les **700 paires gated sont identiques
  au bit près entre run-a et run-b** (comparaison directe des deux journaux).
- Ordres de grandeur par métrique (gated, deux passes confondues, identiques) :
  `kv_key` relL2 max 7,05e-4, `kv_value` 5,58e-4, rapports de normes dans
  [0,999978 ; 1,000020] — l'inversion du ratio KV pré-correctif (≈ 1/err) a
  disparu ; `gdn_conv_state` max 6,31e-4, `gdn_ssm_state` max 1,02e-3 ;
  `layer_output` max 3,99e-3.
- Aucun NaN/Inf : 0 ligne `NON-FINITE` dans les deux journaux.
- Sous routage injecté, toutes les sub-passes G3 (`g3_p8`/`g3_p16`/`g3_p31`)
  sont inside : les formules par couche ne reproduisent pas l'amplification
  G3/G7. La comparaison cumulative plein-graphe naturel vs injecté est
  exécutée séparément (§5) ; elle ne résout pas les écarts naturels résiduels
  documentés par G3/G7.
- Table complète couche×métrique : `docs/audits/issue57-g8-table-2026-12-01.md`
  (`tools/m11/g8_report.py`, merge worst-wins des deux passes — pas de moyenne).

## 5. G8.5 : plein graphe naturel vs routage injecté

Le module G8 annonçait un bras `full_graph_pinned` sans implémentation ;
il est **implémenté et exécuté** (`g8_5_full_graph_natural_vs_injected`,
commit `c4020bdff9`, exécuté sur `41e0fc1f22`, exit 0, 902 s, 656 lignes
journalisées `docs/audits/logs/issue-57-g8-g85-run-a-2026-12-01.json`,
console `issue-57-g8-g85-run-a-console-2026-12-01.txt`).

Harnais : forward causal complet (embed → 40 couches → `final_norm` →
`lm_head`) du prompt épinglé (`prefill`) et des 3 prompts G3 (`g3_p8`,
`g3_p16`, `g3_p31`), deux bras — **naturel** (routage Claymore) et
**injecté** (plan d'experts amont substitué à chaque couche via
`FullGraphRecorder`, swap vérifié par tests unitaires) — sous SdpaBf16
(informatif ici, le gating G8.4 reste celui de §4) et F32. Référence
cumulative : `layer_output` amont par couche (résidu complet) et
`lm_head_logits` amont. **Caractérisation seule : aucune borne assertée,
jamais gated.**

Pires `relL2` cumulés (dernière couche incluse, SdpaBf16 ; F32 entre
parenthèses) :

| sub-passe | naturel | injecté | ratio naturel/injecté |
|---|---|---|---|
| `prefill` | 4,879 (4,949) | 4,976 (5,014) | 0,980 (0,987) |
| `g3_p8` | 5,880 (5,857) | 5,878 (5,911) | 1,000 (0,991) |
| `g3_p16` | 6,929 (6,938) | 6,953 (6,965) | 0,997 (0,996) |
| `g3_p31` | 5,986 (5,983) | 5,904 (5,914) | 1,014 (1,012) |

**Constat central : injecter le routage amont complet ne réduit pas la
divergence cumulative (ratio 0,98–1,01 sur les 8 comparaisons).**
L'amplification plein-graphe documentée par G3/G7 n'est donc **pas**
attribuable au seul choix de routage naturel : elle est produite par la
chaîne numérique complète (chaîne résiduelle BF16/SDPA sur 40 couches —
le rapport de normes au point de pire écart atteint 5,5–6,8 dans les
**deux** bras). Revendiquer que « toute l'amplification vient du routage
naturel » serait faux au sens de cette mesure ; l'inverse (routage
naturel innocent) n'est pas non plus établi : les deux bras divergent
l'un et l'autre fortement de l'amont, et le point 2 de l'audit demandait
justement cette comparaison avant toute conclusion.

Dernière ligne des logits (SdpaBf16) : `relL2` naturel 0,26–0,40 vs
injecté 0,13–0,25 ; top-1 concordant dans le bras injecté sur les trois
prompts G3 (1340/1340, 198/198, 12/12) mais divergent sur le prompt
épinglé (9707 vs 198, **aussi bien naturel qu'injecté**) — cohérent avec
la divergence des logits du prompt épinglé déjà documentée en G7.5 ;
recouvrement top-10 5–9/10 (injecté) contre 2–5/10 (naturel).

**Campagne G3 de variantes sous routage injecté (commits `a6db8f2`..`c67ef25`,
exécutée sur `c67ef25313`/`bb14a99103`, exit 0, 4 915 s, journal
`issue-57-g8-g85-g3-variants-run-a-2026-12-01.json`, 13 552 lignes)** :
64 forwards complet = 4 prompts (épinglé + 3 G3) × {naturel, injecté} ×
{SdpaBf16, F32} + 4 prompts × 12 variantes SdpaBf16 sous **routage amont
injecté à chacune des 40 couches** (affirmé par compteur de swaps dans le
test). Les 12 variantes = 4 perturbations ULP BF16 des logits du routeur
(seeds 1/2, ±1 ULP), 4 ordres de réduction du produit scalaire du routeur
(bloqué 64/256, pairwise, inverse), 4 perturbations ULP BF16 de l'entrée
de L00. Référence : baseline injectée du même prompt. Résultats (pires
`relL2` variante vs baseline injectée, jamais bornés) :

- les 8 variantes routeur (logits ULP × 4, ordres × 4) donnent un delta
  **exactement nul** sur les 4 prompts : sous routage amont injecté,
  aucune substitution par un routage recalculé à partir des logits
  perturbés n'est possible — la chaîne aval est bit à bit inchangée ;
- les 4 variantes entrée L00 donnent des deltas non nuls (9,5e-2 à
  3,6e-1 en pire) : à routage fixé, la sensibilité aux opérandes de la
  couche 0 se propage dans la chaîne résiduelle — cohérent avec
  l'attribution de l'amplification à la chaîne numérique (§5, premier
  constat).

Les comparaisons naturel vs injecté du bras historique sont **inchangées
au bit près** (ratios 0,980–1,014) entre l'exécution `41e0fc1` et cette
exécution `c67ef25` : déterminisme inter-versions du harnais. Le journal
historique (`issue-57-g8-g85-run-a-2026-12-01.json`) est conservé
inchangé ; la campagne est un artefact distinct. Mesures journalisées :
sorties de couche (`full_graph`), états GDN/KV vs amont
(`full_graph_state`), deltas variante/baseline (`g3_variant_delta`),
logits + top-1/top-10 — distinction explicite `arm` naturel / injecté /
g3_variant, `variant` par ligne.

Bras A3 naturel re-joués sur le HEAD final (exit 0) :
`issue-57-g8-a3-natural-prefill-console-2026-12-01.txt`
(`natural_routing_matches_upstream_to_the_routing_frontier`, F32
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
  rejeté par les cas qui séparent les formules).
- **ordre `recurrent_commit`** : `issue_57_gdn_lifecycle` (6/6 OK :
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
  l'attribution : le routage n'est **pas** le moteur de l'amplification
  cumulative (naturel ≈ injecté, ratio ≈ 1,0) ; la chaîne numérique complète
  l'est. Ces écarts résiduels naturels ne sont ni résolus ni réduits par les
  succès §4/§5 ; ils restent ouverts, documentés, et #57/#52 restent ouvertes.

## 9. Reproduction

Empreinte d'environnement (identique pour dumps, runs et contrôles) :
rustc 1.100.0 (0ef1bc386 2026-11-09) / cargo 1.100.0 ; torch 2.12.0+cu130
(CPU) ; AMD Ryzen 9 7950X3D (16 threads pour les runs :
`RAYON_NUM_THREADS=8 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8`) ; noyau
6.18.58.1-microsoft-standard-WSL2. Wall times : dumps ≈ 13 s/passe ;
runs forcés ≈ 10 min/passe ; G8.5 902 s ; contrôles A3 44–57 s. Exit
codes : tous 0 (lignes `G8_RUN-[AB]_EXIT`/`G85_EXIT`/`A3_EXIT` dans les
consoles ou sorties de service).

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
RAYON_NUM_THREADS=8 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 \
cargo test -p claymore-model-clover --release --locked \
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
CLAYMORE_M11_CHECKPOINT=$HOME/models/Clover-35B-A3B-Preview-4b0402b \
RAYON_NUM_THREADS=6 OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 \
cargo test -p claymore-model-clover --release --locked \
    --test m11_4_upstream_differential -- --ignored --nocapture --test-threads 1 \
    pinned_upstream_routing_matches_the_full_numeric_chain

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
| `docs/audits/logs/issue-57-g8-g85-run-a-console-2026-12-01.txt` | `7d8b56fb259ac35814bd2074934d92189384ce3cb752f92c59f25f95d4a6d0bc` |
| `docs/audits/logs/issue-57-g8-g85-run-a-2026-12-01.json` (bras historique, conservé) | `2c1a84fd4bad33abdcd08c26da7c70b6fcd8f4e61b982af7baa852ef16517c82` |
| `docs/audits/logs/issue-57-g8-g85-g3-variants-run-a-console-2026-12-01.txt` | `f1d37491325141a305c445c788cc44692600291bdee5151704fa5fe1950c39e7` |
| `docs/audits/logs/issue-57-g8-g85-g3-variants-run-a-2026-12-01.json` (campagne 12 variantes) | `acf84546c4ba4c57c34c2df262cf83217b6284ae94b5608544727aeb38cd2f15` |
| `docs/audits/logs/issue-57-g8-a3-natural-prefill-console-2026-12-01.txt` | `48d5c27addc002f7536624e589c57520c3c07c8989dbe1d3e025e2063ddade3c` |
| `docs/audits/logs/issue-57-g8-a3-sdpa-console-2026-12-01.txt` | `eb94072024f5b780575666a91935127055da9aed44a25204e10bb6e5b4ff60c0` |
| `docs/audits/logs/issue-57-g8-a3-pinned-console-2026-12-01.txt` | `cf7e842cdfaa31099694f216063ae89f01c4d1c65085f71b1068b940c6d7acea` |
| `docs/audits/logs/issue-57-g8-point8-evidence-2026-12-01.txt` | `ae2344d7d22019518115755997c80128a10ad1c8e8b1d82831f5345026972bcd` |
| `docs/audits/issue57-g8-table-2026-12-01.md` | `ce3ab4ed261018250eca85dad1cd44d413814814feea1473bea60478db34dc2b` |
| `tools/m11/g8_dump.py` (version avec logits `lm_head` par sub-passe) | `d1f0d0d3d30c2bc0a9ab448de8879f04ff7bf9142306b8381e7584f046d82031` |
| `tools/m11/g8_report.py` (gate d'exhaustivité durci, fail-closed sur artefacts) | `9427f29eb76e1d990e084094616fd30511bd5a5484c11b0aa23a07add3d6677e` |
| `tools/m11/g8_pinned_digests.json` | `37a9d82829f09a295fb9dd86fbdcc7f524adaccb3bc197dd0ea221b43ad8e3cb` |
| `crates/claymore-model-clover/tests/issue_57_g8_forced_layer.rs` (avec bras G8.5 + campagne G3 de variantes, fmt inclus) | `614fe0cedd23ba0508faeccf7fbfc79de72e2c074342101c42594b9a0c579029` |
| dump `run-a.manifest.json` (hors repo, 2 486 entrées) | `13167ec5588c0ec14af5078b0c0064fdd9f8ab473cd4a887755f9e6d70eeca70` |
| dump `run-b.manifest.json` (hors repo, 2 486 entrées) | `02062871209c659a26a92fe1b459d017e48a7d8fde41373a726b2f823ae46519` |

Les journaux d'exécution (`*.json`) publient la matrice gated promise
(`g8_4_matrix`), les 2 840 lignes (gated + F32 informatif + diagnostics)
par passe en format machine-readable, et sont la source recalculée par
`tools/m11/g8_report.py`. Les 700 paires gated de run-a et de run-b sont
**identiques au bit près** (mesuré sur les deux journaux ci-dessus) :
déterminisme de bout en bout établi.

## 10. Verdict

**G8.4 SATISFAIT** — sur les deux passes indépendantes (`run-a`, `run-b`),
avec le code harnais commité (`c4020bdff9`/`9939f99338`) : 700 paires gated
SdpaBf16 par passe — exactement la matrice `g8_4_matrix` publiée et
recalculée, **0 paire hors `relL2 ≤ 2⁻⁷`**, worst `relL2 = 3.992538e-3`
(identique au bit près sur les deux passes), 0 non-fini. Les tolérances n'ont
été relâchées à aucun moment (borne en dur dans le harnais). G8.5 exécuté
comme bras plein-graphe réel : l'injection du routage amont ne réduit pas la
divergence cumulative (ratio 0,98–1,01) — l'amplification n'est pas
attribuable au seul routage naturel (§5). Preuve restreinte au périmètre
G8.2/G8.3 : exactitude arithmétique par couche sous entrée/états/routage
amont forcés ; elle ne s'étend pas au comportement naturel, dont les
divergences causales G3/G7 restent **ouvertes et non résolues** (§5, §8).
#57 et #52 restent ouvertes ; PR #70 maintenue en draft.
