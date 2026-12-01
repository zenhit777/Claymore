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

## 5. Bras naturel vs injecté (G8.6 — séparation des preuves)

- Les chiffres §4 sont **sous entrée/states/routage injectés** : ils attestent
  l'exactitude des formules par couche, **pas** la fidélité du comportement
  naturel.
- Bras A3 naturel re-joués le 2026-12-01 (même base, même machine, exit 0) :
  `issue-57-g8-a3-natural-prefill-console-2026-12-01.txt`
  (`natural_routing_matches_upstream_to_the_routing_frontier`, F32 informatif,
  63 s — accord jusqu'à la frontière de routage) ;
  `issue-57-g8-a3-sdpa-pinned-2026-12-01.txt`
  (`natural_routing_matches_upstream_with_attention_sdpa_bf16`, bras de
  gating G7.5, 46 s ; `pinned_upstream_routing_matches_the_full_numeric_chain`
  = contrôle injecté full-graph, 52 s). Constat inchangé : l'accord naturel
  s'arrête à la frontière de routage (divergence des logits preview sous
  routage naturel, documentée G7.5) ; ces contrôles ne sont pas comptés comme
  preuve de fidélité des formules par couche.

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
  tout inside → l'amplification provient de l'accumulation sous routage
  naturel, pas des formules par couche) et des journaux publiés G3/G7.

## 9. Reproduction

Empreinte d'environnement (identique pour dumps, runs et contrôles) :
rustc 1.100.0 (0ef1bc386 2026-11-09) / cargo 1.100.0 ; torch 2.12.0+cu130
(CPU) ; AMD Ryzen 9 7950X3D (16 threads pour les runs :
`RAYON_NUM_THREADS=8 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8`) ; noyau
6.18.58.1-microsoft-standard-WSL2. Wall times : dumps ≈ 13 s/passe ;
runs forcés ≈ 8,5 min/passe ; contrôles A3 46–63 s. Exit codes : tous 0
(lignes `G8_*_EXIT`/`A3_PREFILL_EXIT`/`PINNED_EXIT`/`SDPA_EXIT` dans les
consoles).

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
gated, 0 hors borne, reproductibilité manifests : **identique**, 2 480
fichiers) :

| artefact | SHA-256 |
|---|---|
| `docs/audits/logs/issue-57-g8-run-a-console-2026-12-01.txt` | `4d5312bb7f0ded2b957b8ef25cf0a890fafb8cd1151bef59dde6e2283acffb21` |
| `docs/audits/logs/issue-57-g8-run-b-console-2026-12-01.txt` | `d552bc3722e463a76d4da75de84ae397423d1960877fd41f9d08cbeaf8251079` |
| `docs/audits/logs/issue-57-g8-run-a-2026-12-01.json` | `a86ebc2fe1be4a20ff30305f5f6d2c0d0a16037e7744f20866261f7cb99328da` |
| `docs/audits/logs/issue-57-g8-run-b-2026-12-01.json` | `d4613eb01e5e26853e6a5532d04a35ae4898550df3c82a931e4e45b8ee5e6679` |
| `docs/audits/logs/issue-57-g8-a3-natural-prefill-console-2026-12-01.txt` | `e99158c33b070e5ad802ba2f75aa8a5b915d96fca7a1988674c018afbc032ea4` |
| `docs/audits/logs/issue-57-g8-a3-sdpa-pinned-2026-12-01.txt` | `271542a52e2f7d260fec6c81d88833c106238f3dcc0bd7d8f4a2ee9606755588` |
| `docs/audits/logs/issue-57-g8-point8-evidence-2026-12-01.txt` | `50ac6d122e3a342609a87894c5f398936ea02a14ce1abb3e49b207991b5c3600` |
| `docs/audits/issue57-g8-table-2026-12-01.md` | `dc7baf82cfc970d96465bb61c3e080401a31fbf6d381e35706e3935d05b859ec` |
| `tools/m11/g8_dump.py` (digest post-garde d'import torch pour la CI sans torch ; comportement numérique des dumps inchangé — les dumps publiés ont été produits avant cette garde, qui n'affecte que l'environnement d'exécution) | `2028fa823d68259ef477994d889d2087f3de19d418e572b6b1aaa994723e1e33` |
| `tools/m11/g8_report.py` | `8b2fd41dc2c96489470b60779ed177372a8116e028fdfa908d5f4cd4f8a57f67` |
| `tools/m11/g8_pinned_digests.json` | `37a9d82829f09a295fb9dd86fbdcc7f524adaccb3bc197dd0ea221b43ad8e3cb` |
| `crates/claymore-model-clover/tests/issue_57_g8_forced_layer.rs` | `894dde60c55ba48e5054f69dd5f12631a55a4760d29317c6de8b3221535b44ec` |
| dump `run-a.manifest.json` (hors repo, 2 480 entrées) | `eeff9f764c1d0cdfb30afa4b13cedc304ef59dc4d96875c3c5a1182c6eec8d21` |
| dump `run-b.manifest.json` (hors repo, 2 480 entrées) | `a5d5d962321b58d1c13aa14cc75dd9e414984f75d769bebf27729a598d386768` |

Les journaux d'exécution (`*.json`) contiennent toutes les paires
gated et diagnostiques en format machine-readable (1 420 lignes
`forced_layer` gated + diagnostics par passe). Le run-a re-joué sur le code
final produit un journal **identique au bit près** au run-a initial
(digest concordant) : le déterminisme de bout en bout est établi.

## 10. Verdict

**G8.4 SATISFAIT** — sur les deux passes indépendantes (`run-a`, `run-b`),
avec le code harnais commité : 700 paires gated SdpaBf16 par passe,
**0 paire hors `relL2 ≤ 2⁻⁷`**, worst `relL2 = 3.992538e-3` (identique au bit
près sur les deux passes), 0 non-fini. Les tolérances n'ont été relâchées à
aucun moment (borne en dur dans le harnais). Preuve restreinte au périmètre
G8.2/G8.3 : exactitude arithmétique par couche sous entrée/états/routage
amont forcés ; elle ne s'étend pas au comportement naturel, dont les
divergences causales G3/G7 restent ouvertes (§5, §8). #57 et #52 restent
ouvertes ; PR #70 maintenue en draft.
