# Issue #57 — Dossier de décision G6 (2026-11-30)

> **Statut : EN ATTENTE D'APPROBATION ÉCRITE DE L'ARCHITECTE.**
> Ce dossier est la demande formelle visée par G6. Il ne vaut pas approbation :
> #57 reste ouverte et **le gate de #52 n'est pas levé** — le tracker #52 est ouvert
> depuis sa création (il n'a jamais été fermé), mais aucune ligne de kernel M11.5
> n'a été écrite et aucune borne `proposed_unapproved` ne peut être consommée par un
> test avant une réponse explicite de l'architecte sur l'issue #57.

Mission : CPU uniquement. Aucun accès GPU/VRAM, aucun kernel CUDA touché,
aucune tolérance modifiée, aucun checkpoint autre que le release épinglé
`Clover-35B-A3B-Preview-4b0402b`.

**Conclusion en une phrase.** Les bornes dérivées de la campagne G3 complète
(8 prompts × 12 variantes, deux points d'injection) couvrent la divergence de
routage naturelle **y compris en couche 0**, mais ne couvrent pas la divergence
des états profonds. La cause de celle-ci est mesurée : le seul axe dtype du noyau
d'attention amont reproduit le phénomène `relL2 > 1,0` à la profondeur que la règle
pré-déclarée nommait (L22 : 96,5 % de l'amplitude naturelle), donc **la récurrence
GDN n'est pas en cause** — mais il n'explique pas le profil complet, et le résiduel
reste non attribué. Trancher demande une décision d'architecte, pas une borne.

## 1. Ce que ce dossier contient

| Gate | Artefact | Nature |
|---|---|---|
| G2 | `docs/audits/issue57-clover-numerical-fidelity-2026-11-29.md` §P (`P.1`–`P.7`) | différentiel par étage aux dimensions réelles (L00 GDN, L03 full-attention, L38 GDN) |
| G3 | `docs/audits/fixtures/issue57-g3-noise-floor-combined-2026-11-30.json` | **plancher de bruit opposable** : 8 prompts × 12 variantes (96 observations) |
| G3 (sources) | `…-noise-floor-2026-11-30.json` (72 obs., logits du routeur) · `…-noise-floor-layer0-input-2026-11-30.json` (32 obs., entrée de L00) | les deux campagnes mesurées, fusionnées sans recalcul libre |
| G3 (journal) | `docs/audits/logs/issue-57-g3-noise-floor-2026-11-30.txt` · `docs/audits/logs/issue-57-g3-layer0-input-2026-11-30.txt` | sorties brutes `--nocapture` |
| G4 | `docs/audits/fixtures/issue57-g4-natural-comparison-2026-11-30.json` | confrontation divergence naturelle ↔ enveloppe G3 fusionnée |
| G4 (attribution) | `docs/audits/fixtures/issue57-g4-dtype-attribution-2026-11-30.json` | cause de la divergence des états profonds : axe dtype d'attention |
| G5 | `docs/audits/fixtures/issue57-g5-bounds-combined-2026-11-30.json` | bornes candidates, `status: proposed_unapproved` |
| G6 | ce dossier | demande d'approbation écrite |

`issue57-g5-bounds-2026-11-30.json` (dérivée du rapport routeur seul, enveloppe
plus étroite) reste commitée pour traçabilité mais **n'est pas l'objet de la
demande d'approbation**.

## 2. G2 — différentiel par étage aux dimensions réelles

Exécuté sur CPU avec le checkpoint épinglé ; 36 comparaisons d'étage
(3 couches × 3 passes), aucune violation de la borne `relL2 ≤ 1.0` épinglée.

**Premier étage divergent : le bloc attention/GDN**, dans les neuf cases
couche × passe. La norme d'entrée et la projection du routeur ne sont pas en
cause ; le bloc MoE, quand il reçoit le plan de routage enregistré, est
bit-à-bit identique sur la passe continuation et sous la borne primitive ailleurs.

Distinction demandée par la mission :

- **différence de dtype** : profil mesuré compatible avec une divergence
  d'implémentation de l'attention (amont SDPA BF16, production F32) ;
  **hypothèse à l'époque de G2 — mesurée au §4.2 comme la cause dominante du
  phénomène `> 1,0`, mais non épuisée**. `AttentionDType` n'a pas été modifié.
- **différence d'ordre de réduction** : l'ordre de réduction du routeur ne
  change aucun logit arrondi sur les lignes bien conditionnées ; sur des lignes
  en absorption FP32 il change jusqu'à 100 % de la valeur relative. Le
  conditionnement réel du checkpoint devait donc être mesuré (G3), pas supposé —
  §3.2 le réfute sur le checkpoint réel.
- **différence de calcul** : primitives non linéaires bit-exactes contre la
  transcription amont ; arithmétique MoE bit-exacte.
- **propagation dans l'état récurrent** : le `relL2` par étage reste ≤ 4,209e-3 ;
  la croissance `relL2 > 1.0` des états profonds est donc une accumulation sur la
  profondeur, pas une sortie d'étage décorrélée. G4 porte sur cette propagation.

Empreintes (§P.4 du rapport) :

| Artefact | SHA-256 |
|---|---|
| dump G2 agrégé (140 fichiers) | `a51d91c481c393d962774314547ca9c1989b2c3da237950679b4d49a3f51a076` |
| `manifest.json` du dump | `73418c1e86ad9a65b409d407dba50e728e62f1cc391a7cfb581c72f1cb1bb079` |
| référence M11.4 régénérée | `b81c13bcc36e8220a096cbb9250458ab0cd581dacda7d2310f4ed02c23a7e876` |

## 3. G3 — plancher de bruit complet

### 3.1 Les deux points d'injection admis par l'arbitrage, mesurés

L'arbitrage autorisait une perturbation ±1 ULP « à un point déterministe choisi à
l'avance (les logits du routeur L00 / l'entrée de L00) ». **Les deux** sont exécutés,
sur la même fixture de 8 prompts (4, 8, 16, 31, 32, 33, 64, 128 jetons — 1 à 8 blocs
de `block_size`), avec vérification de `config_sha256`, `index_sha256` et
`prompt_fixture_sha256` avant chaque mesure, `cuda_used=False` :

```console
# famille A — logits du routeur + 4 ordres de réduction (72 observations)
CLAYMORE_M11_CHECKPOINT=… CLAYMORE_M11_G3_OUT=docs/audits/fixtures/issue57-g3-noise-floor-2026-11-30.json \
  cargo test -p claymore-model-clover --release --locked --test issue_57_g3_noise_floor -- --ignored --nocapture --test-threads 1
# G3_EXIT=0

# famille B — ±1 ULP sur l'entrée de la couche 0 (32 observations, 7632,25 s)
CLAYMORE_M11_CHECKPOINT=… CLAYMORE_M11_G3_VARIANTS=baseline,layer0_input_ulp_{up,down}_{s1,s2} \
CLAYMORE_M11_G3_OUT=…/issue57-g3-noise-floor-layer0-input-2026-11-30.json \
  cargo test -p claymore-model-clover --release --locked --test issue_57_g3_noise_floor -- --ignored --nocapture --test-threads 1
# G3_EXIT=0
```

| variante | famille | injections |
|---|---|---|
| `baseline` | référence | aucune |
| `router_logits_ulp_up_s1` / `_down_s1` / `_up_s2` / `_down_s2` | A | ±1 ULP BF16, 1 ou 2 ULP, sur les logits du routeur |
| `router_order_blocked_64` / `_blocked_256` / `_pairwise` / `_reverse` | A | 4 ordres de réduction alternatifs |
| `layer0_input_ulp_up_s1` / `_down_s1` / `_up_s2` / `_down_s2` | B | ±1 ULP BF16 sur l'entrée de L00 |

### 3.2 Le plancher n'est pas nul, et il n'est pas insensible

| quantité | A · routeur+ordres (72 obs.) | B · entrée L00 (32 obs.) | **fusion (96 obs.)** |
|---|---|---|---|
| premier flip d'ensemble d'experts | L00 (et L01–L04, L08, L09) ; ordres dès **L05** | **L00 pour 22 obs. sur 32** (puis L01, L03, L04, L06) ; les 32 flippent | L00 |
| Jaccard d'ensemble minimal | 0,4011 (moy. 0,6534) | 0,3045 (moy. 0,6660) | 0,3045 |
| accord top-1 terminal minimal | 0,4839 | **0,2500** | **0,2500** |
| recouvrement top-10 minimal | 5,625 / 10 | **3,500 / 10** | **3,500 / 10** |
| `max_state_rel_l2` maximal | 0,70332 | 0,66082 | **0,70332** |

Enveloppe retenue (`envelope.worst_deviation`, statut `proposed_unapproved`) :

```json
{
  "expert_set_divergence":        0.3466128316128314,
  "max_state_rel_l2":             0.7033198623450125,
  "terminal_top1_disagreement":   0.75,
  "terminal_top10_disagreement":  0.65
}
```

Conséquences pour l'arbitrage :

1. **Un seul ULP BF16 suffit** à changer l'ensemble d'experts dès la couche 0 et à
   désaccorder jusqu'à **75 %** du top-1 terminal (4 ULP sur l'entrée de L00). Le
   « zéro flip en couche 0 » de §N n'est pas une propriété du routage naturel :
   c'est une propriété du cas non perturbé.
2. **Les quatre ordres de réduction ne sont pas neutres** : flips dès L05,
   `max_state_rel_l2` jusqu'à 0,1251. L'hypothèse d'exactitude de l'ordre est
   réfutée sur le checkpoint réel, même si l'effet reste 5 à 6 fois plus faible que
   celui d'un ULP — l'ordre n'est donc pas la cause de la divergence naturelle.
3. La fusion est **montante et calculée** : `tools/m11/g3_combine_reports.py`
   recalcule l'enveloppe à partir des 96 observations et refuse toute incohérence
   d'identité (checkpoint, index, fixture, configuration, `gate`, `issue`, doublon
   de label). Aucun nombre de l'enveloppe fusionnée n'existe sans une observation
   correspondante dans l'un des deux rapports.
4. L'enveloppe à zéro de l'épreuve de chemin (§P.7) était bien un artefact
   d'échantillon court ; la règle d'escalade de `g5_bounds.py` refusait déjà d'en
   faire une borne.

### 3.3 Ce qui reste vrai sous routage amont

Sous routage injecté (rappel §N.3, non regréé ici) la chaîne reste bit-à-bit
conforme : le plancher mesure la sensibilité du **décideur discret**, pas la
fidélité de la chaîne de calcul.

## 4. G4 — confrontation de la divergence naturelle

### 4.1 Confrontation à l'enveloppe fusionnée

`g4_compare.py` sur le rapport fusionné et le journal naturel commité → **exit 5**,
`status: measured_pending_architect_approval`.

| métrique | naturel | contrôle (fusion) | verdict |
|---|---|---|---|
| premier flip d'ensemble d'experts | L01 | L00 | **dans l'enveloppe** |
| accord top-1 terminal | 0,875 | 0,2500 | **dans l'enveloppe** |
| recouvrement top-10 terminal | 8,125 / 10 | 3,500 / 10 | **dans l'enveloppe** |
| `relL2` d'état par couche | 160 cas | — | **95 hors enveloppe**, 0 non comparable |

Répartition des 95 ruptures : `gdn_ssm_state` 37 (20 continuation, 17 préfill),
`gdn_conv_state` 26 (14 + 12), `kv_key` 16 (8 + 8), `kv_value` 16 (8 + 8). Pires
rapports `naturel / max_contrôle` : L22 continuation 3,55× (1,3899 / 0,3911),
L18 préfill 3,23× (0,8428 / 0,2612), L33 2,86×, L21 2,52×, L24 2,44×.

**Ce que le second point d'injection a changé, mesuré (97 → 95 ruptures).** Quatre
cas changent de verdict, **tous en couche 0** :

| cas | naturel | `control_max` A seul | `control_max` fusion |
|---|---|---|---|
| `prefill/gdn_conv_state#L00` | 2,097e-39 | 0 → *non comparable* | 2,49985e-3 |
| `continuation/gdn_conv_state#L00` | 2,486e-39 | 0 → *non comparable* | 2,49985e-3 |
| `prefill/gdn_ssm_state#L00` | 9,159e-5 | 0 → **rupture** | 4,36995e-3 |
| `continuation/gdn_ssm_state#L00` | 9,725e-5 | 0 → **rupture** | 4,36995e-3 |

La divergence d'état **dès la couche 0** était donc un artefact du **choix du point
d'injection** de la sonde (la famille A injecte en aval du routeur : son contrôle
vaut exactement 0 en L00), pas une divergence inexpliquée. C'est la réponse
quantitative à la question ouverte du §P.7 sur la localisation de la première
divergence.

**Application de la règle pré-déclarée.** « Si le `ssm_state` dépasse 1,0 vers
L21–L22 en naturel, le contrôle doit montrer le même phénomène à profondeur
comparable ; sinon la récurrence amplifie plus vite que le bruit n'explique. »
Aucune sonde à base de **décision de routage** ne le montre : le contrôle reste
≤ 0,70332 partout (et ≤ 0,57 aux couches concernées) alors que le naturel dépasse
1,0 à **sept** cas — continuation L21 (1,0837), L22 (1,3899), L24 (1,2121), L30
(1,0547), L33 (1,3527) ; préfill L24 (1,1526), L33 (1,0549). La condition n'est pas
remplie par cette famille — §4.2 établit que c'est le signal que la sonde était
mauvaise pour cette divergence, **pas** la preuve d'un défaut de la récurrence.

### 4.2 Attribution : l'expérience demandée par §P.6, exécutée

§P.6 écrivait : « La distinguer demande une exécution amont avec le noyau
d'attention forcé en F32 — à ordonner par l'architecte, pas à improviser. » Exécutée
comme **diagnostic** : aucun kernel touché, aucune tolérance modifiée, `AttentionDType`
non modifié, aucune VRAM, aucune confiance dans une release amont tierce — c'est **le
release épinglé lui-même** qui est rejoué avec un champ de config différent.

```console
python3 tools/m11/gen_m114_attention_dtype_reference.py \
  --checkpoint /home/sjteb/models/Clover-35B-A3B-Preview-4b0402b --out /tmp/m114-upstream-f32-attention.json
# 9,34 s ; attention_backend_pinned=sdpa -> effective=f32 ; cuda_used=False

python3 tools/m11/g4_dtype_attribution.py \
  --natural-log docs/audits/logs/issue-57-checkpoint-differential-2026-11-30.txt \
  --upstream-sdpa docs/audits/fixtures/m114-upstream-reference.json \
  --upstream-f32 /tmp/m114-upstream-f32-attention.json \
  --g3-report docs/audits/fixtures/issue57-g3-noise-floor-combined-2026-11-30.json \
  --out docs/audits/fixtures/issue57-g4-dtype-attribution-2026-11-30.json
```

L'amont expose les deux branches dans le code épinglé (`attention_backend == "sdpa"`
→ SDPA BF16 ; sinon scores F32). Forcer l'autre branche ne change **que** le noyau
d'attention : mêmes poids, prompt, routeur, convolution, récurrence, ordre.
`dtype_ratio = naturel / dtype_only` ; `< 1` = le dtype seul produit au moins
l'écart naturel à cette couche.

| état (continuation) | max `naturel` | max `dtype_only` | ratio médian | couches couvertes |
|---|---|---|---|---|
| `gdn_ssm_state` | 1,3899 | **2,6707** | 2,17 | 2 / 30 |
| `gdn_conv_state` | 0,8055 | 0,5839 | 1,66 | 2 / 30 |
| `kv_key` | 0,9638 | 0,7240 | 1,63 | **0 / 10** |
| `kv_value` | 0,9411 | 1,3710 | 0,90 | 7 / 10 |

Là où la règle se joue, `gdn_ssm_state` (contrôle = enveloppe G3 fusionnée) :

| couche | naturel | `dtype_only` | ratio | contrôle G3 |
|---|---|---|---|---|
| L18 préfill | 0,8428 | 0,2753 | 3,06 | 0,2612 |
| L21 continuation | 1,0837 | 0,3449 | 3,14 | 0,4294 |
| **L22 continuation** | **1,3899** | **1,3413** | **1,04** | 0,3911 |
| L24 continuation | 1,2121 | 0,7526 | 1,61 | 0,4973 |
| L30 continuation | 1,0547 | 0,5833 | 1,81 | 0,5703 |
| **L33 continuation** | 1,3527 | **2,6707** | **0,51** | 0,4722 |
| L33 préfill | 1,0549 | 1,4417 | 0,73 | 0,4722 |

Les deux lectures, toutes deux nécessaires :

1. **Le phénomène `> 1,0` n'est pas imputable à la récurrence GDN de Claymore.**
   Le seul changement de dtype d'attention amont fait dépasser 1,0 au `ssm_state`
   **à la couche que la règle nommait** : L22 continuation **1,3413** pour un
   naturel de 1,3899 — **96,5 % de l'amplitude naturelle** reproduits sans toucher
   au code — et L33 à 2,6707, soit **deux fois plus** que le naturel. Aucun contrôle
   de routage n'atteint ces valeurs (0,39–0,57). La règle pré-déclarée est donc
   satisfaite **par la bonne sonde**, et la conséquence opérationnelle est directe :
   l'amplification `> 1,0` des couches ≥ 18 **ne doit pas être imputée aux kernels
   de récurrence** que M11.5 doit écrire.
2. **Le dtype n'épuise pas l'écart.** Ratio médian 2,17 (continuation) / 2,44
   (préfill) ; 2 couches sur 30 couvertes en continuation, 3 en préfill ; `kv_key`
   jamais, `gdn_conv_state` 0/30 en préfill. Surtout, en **L00–L02 les deux branches
   amont concordent bit à bit** (`dtype_only = 0` exactement) alors que le naturel y
   vaut déjà 1e-4, 9e-4 à 5e-3 et 8e-3 à 1,15e-2 : cette divergence-là ne peut pas
   venir de l'axe dtype. Verdict outillé **`attributed_to_attention_dtype: false`**
   (`layers_reproduced_by_dtype_only: [33, 38]`). **Le résiduel n'est pas attribué.**

Réserves, énoncées parce qu'elles comptent : la branche FP32 de l'amont garde
`probs @ v` en BF16, donc `dtype_only` isole « SDPA BF16 fondu » contre « scores F32
en deux temps » et borne l'axe dtype **par défaut** (direction conservative) ; les
fixtures amont sont échantillonnées à pas (`ssm_state` 1/16 384, `conv_state` 1/512,
KV 1/64), d'où 30 couches comparées sur 40 ; les deux courbes comparent des paires
distinctes (Claymore↔amont-SDPA vs amont-FP32↔amont-SDPA), donc `dtype_ratio` est un
test de **couverture**, pas une décomposition additive ; et l'outil n'est consommé
par **aucun** test — observation, pas politique de comparaison.

### 4.3 Défaut de l'outil de confrontation, trouvé et corrigé (TDD)

`g4_compare.py` classait `outside_envelope` un cas dont le `relL2` naturel valait
**2,096744e-39** contre une enveloppe nulle. Un `relL2` sous le plus petit normal
positif F32 (`1,1754943508222875e-38`) ne peut pas être produit par deux vecteurs
d'état qui diffèrent sur un élément représentable : c'est le résidu dénormal de
quelques éléments échantillonnés d'une paire par ailleurs bit à bit identique. Le
produire comme rupture structurelle est exactement l'erreur « bruit présenté comme
défaut » que le contrat de #57 interdit. Inversement, `0,0` contre `0,0` était classé
`inside_envelope`, ce qui affirmait une conformité que le cas n'établissait pas.

- **Rouge** (branche de décision retirée d'une copie de l'outil) :
  `FAILED …test_bit_identical_pair_at_underflow_is_not_a_structural_breach —
  'outside_envelope' != 'not_comparable'` et
  `FAILED …test_zero_versus_zero_is_not_comparable — 'inside_envelope' != 'not_comparable'`
  → **2 échecs / 7 tests**.
- **Vert** : `7 passed` ; puis `18 passed` (outils G4/G5/attribution) et
  `28 passed` avec `test_g3_combine_reports.py`.
- Le cas devient `not_comparable`, **compté à l'écran** (`not_comparable=2`) pour que
  l'exclusion reste lisible ; un écart réel contre une enveloppe nulle reste une
  rupture (`test_zero_control_with_a_real_gap_still_is_a_breach`). Aucune tolérance
  introduite : le seuil est une constante de format, ~31 ordres sous toute mesure.
- Effet là où le défaut s'était manifesté : **99 → 97** ruptures. Sur le rapport
  fusionné, `control_max` n'est nul en aucun point et **aucun** cas n'est non
  comparable : les deux cas en cause sont devenus `inside_envelope` contre un
  contrôle mesuré (§4.1).

## 5. G5 — bornes proposées

`g5_bounds.py --report <fusion> --out <bornes>` → **exit 0** ; le même avec
`--check` → **exit 0** ; `status: proposed_unapproved`, `escalations: {}`.

| métrique | enveloppe (fusion) | borne candidate | règle |
|---|---|---|---|
| `expert_set_divergence` | 0,346613 | **2⁻¹** (0,5) | enveloppe arrondie à la puissance de deux supérieure |
| `terminal_top1_disagreement` | 0,750000 | **2⁻⁰** (1,0) | idem |
| `terminal_top10_disagreement` | 0,650000 | **2⁻⁰** (1,0) | idem |
| `max_state_rel_l2` | 0,703320 | **2⁻⁰** (1,0) | idem |
| `per_layer_state_rel_l2` | 0,703320 (P0, `router_logits_ulp_up_s2`, L26, `ssm`) | **2⁻⁰** (1,0) | pire `relL2` par couche, arrondi |
| `routing_layer_disagreement` | 0,695482 (P0, `layer0_input_ulp_down_s1`) | **2⁻⁰** (1,0) | 1 − Jaccard minimal par couche, arrondi |

Garantières vérifiées par l'outil et revérifiées : dérivées **de la seule campagne
G3** (aucune valeur lue dans la divergence naturelle, une attente de test ou un écart
Claymore↔amont) ; arrondi **vers la puissance de deux supérieure** ; **aucune enveloppe
nulle** ; **aucune métrique n'atteint 1,0** dans l'enveloppe, donc aucune escalade —
le fait que cinq bornes *candidates* vaillent 1,0 vient de l'arrondi, pas d'une mesure
à 1,0 ; `pinned_unchanged` : primitives `2⁻⁷`, `1e-6`, `2e-6` et `relL2 ≤ 1.0`
**inchangées**.

**Réserve de portée, à ne pas perdre lors de l'approbation** : `max_state_rel_l2` et
`per_layer_state_rel_l2` dérivent du plancher de bruit du décideur de routage, et
§4.1 montre que la divergence naturelle des états les franchit au-delà de la couche 18
(`ssm_state` jusqu'à 1,3899 contre un contrôle à 0,3911). Elles sont valides pour la
sensibilité du routage, **insuffisantes** pour les états récurrents profonds. Les
approuver telles quelles, sans traiter le §6, reviendrait à approuver une borne que
la divergence naturelle viole.

## 6. Divergences non résolues

1. **Résiduel non attribué des états profonds** (§4.2) : après retranchement de
   l'axe dtype mesuré, il reste un facteur 1,6 à 3,1 sur `ssm_state` aux couches
   hors enveloppe (L21 3,14×, L18 préfill 3,06×, L30 1,81×, L24 1,61×), sauf à L22
   (1,04×) et L33 (0,51×) où le dtype suffit. Candidate non éliminée, mesurable : la
   différence entre le F32 de Claymore et la branche FP32 de l'amont — celle-ci garde
   `probs @ v` en BF16, donc les deux « F32 » ne sont pas le même calcul. **Non
   mesurée ici** : elle touche `AttentionDType`, réservé à l'architecte.
2. **Divergence en L00–L02, hors de portée de tout axe dtype** : 1e-4 (L00),
   9e-4–5e-3 (L01), 8e-3–1,15e-2 (L02) alors que les deux branches d'attention amont
   y concordent bit à bit. Elle est **dans l'enveloppe G3** (contrôle 4,37e-3,
   2,71e-2, 4,28e-2) donc n'appelle pas de borne nouvelle, mais elle localise une
   différence d'implémentation **en amont de l'attention** (norme d'entrée, projection,
   ou ordre de réduction de la projection). §3.2 montre qu'un ordre de réduction
   suffit à produire des flips dès L05 : la piste est ouverte, non suivie ici.
3. **`ssm_state` au-dessus de 1,0** : les primitives existantes restent inchangées,
   mais cela laisse les couches ≥ 18 sans borne opposable en naturel.
4. **Aucune borne élémentaire au-delà de la concordance d'entrée** : la fidélité y
   est caractérisée par les courbes de croissance consignées, pas par un seuil unique.

## 7. Empreintes des artefacts

| Artefact | SHA-256 |
|---|---|
| `docs/audits/fixtures/issue57-g3-noise-floor-combined-2026-11-30.json` (**enveloppe opposable**) | `998fb468712aaa172de21b3342088365959cc3cba3c5c33257e7b332bc38d7b0` |
| `docs/audits/fixtures/issue57-g3-noise-floor-2026-11-30.json` (famille A) | `f25fad819d2018340ad6ca456fba10a1c7bef06c440e92841f3bf789cb7c53ff` |
| `docs/audits/fixtures/issue57-g3-noise-floor-layer0-input-2026-11-30.json` (famille B) | `da79081de9581f26af4c89f190da292606a7a2b181ad721bd79d5e5d9ae03f60` |
| `docs/audits/logs/issue-57-g3-noise-floor-2026-11-30.txt` | `f085511ee02aa11832bdb2013cf461ca9c477f118c5c6769366274dbff099174` |
| `docs/audits/logs/issue-57-g3-layer0-input-2026-11-30.txt` | `0d0cd0b41ad14a3528c2d1a260654bb25847dcf2941ce019ee505e4606cfc161` |
| `docs/audits/fixtures/issue57-g3-prompts.json` | `12f2865c4def8920d048bc58897ca200dca1e8066a2bfb8c2ae6b506012accd8` |
| `docs/audits/fixtures/issue57-g4-natural-comparison-2026-11-30.json` | `59fbc51074f9e56be98dbe9425d79056a6144444003fb246f5052033bf3357ee` |
| `docs/audits/fixtures/issue57-g4-dtype-attribution-2026-11-30.json` | `663a8c405823358f0682c739f1a4fc592ee9e4e1780889f8e62afb41f017be59` |
| `docs/audits/fixtures/issue57-g5-bounds-combined-2026-11-30.json` (**bornes soumises**) | `dbbbd5f7776ae33c4e31053e44281cca7cc8978f65f59a57f3b5f6304aead445` — **empreinte de la dérivation sous la règle abrogée le 2026-11-30** ; après décision, régénéré en `f6943a3a5be1d0e533314183ebef75adf3d213f1d94ea8e5b80e7ab1fca9ddf6` puis, après l'erratum architecte sur `routing_layer_disagreement`, en `e7af92801f72ba1edb1d55fdc86db483722b72aba56c27f021df61fdac9e228a` — c'est l'empreinte du fichier courant (voir l'addendum ci-dessous et §Q.5 bis de l'audit) |
| `docs/audits/fixtures/issue57-g5-bounds-2026-11-30.json` (traçabilité, non soumises) | `166ced43f0d5a15b459e76427079c0da0e5a6b3e508ff46eea7bc0bb14c7d389` |
| `docs/audits/logs/issue-57-checkpoint-differential-2026-11-30.txt` | `0e157570933af5b71f4531668973ce776aca04d1cf137d0d4c6d8e0db2089c3a` |
| `docs/audits/fixtures/m114-upstream-reference.json` (amont SDPA/BF16) | `a74609abb65199f099ab15b3c33afbdb9d62675e7c21616a45499febf32d2144` |
| référence amont FP32-attention (diagnostic, **non comitée** par conception) | `fc090ab54b880056cc1b5d0643674584ae8431d49fe9b16e38c8e273a31b727c` (consigné dans `inputs.upstream_f32.sha256`) |
| checkpoint épinglé — `config.json` | `e07639edf658af63dbbb52b6eb488d72d1a2f194f15638539b02e3e94b76ecf5` |
| checkpoint épinglé — `model.safetensors.index.json` | `6270f95c35739b2c40db0026e8683fb84544c258fa637cd88a3b4887a79fd063` |
| `modeling_clover_moe.py` épinglé | `2584bd5502d6109c2cea9bee2f2ec98f147bbb8954c43858c0315eb4af9ffb0c` |

## 8. Limites et risques

- **Échantillonnage à pas, non exhaustif** : le différentiel naturel et les fixtures
  amont lisent des sous-ensembles (`ssm_state` 1/16 384, `conv_state` 1/512, KV 1/64).
  Un `relL2` mesuré est une estimation du pire rang échantillonné, pas du vecteur
  entier. Les conclusions de §4 portent sur l'ordre de grandeur, pas la troisième
  décimale.
- **Une seule exécution par combinaison** : déterministe (aucune graine variable dans
  le chemin de production) mais sans répétition — la reproductibilité est établie par
  la commande, pas par un écart-type.
- **`dtype_ratio` compare deux paires différentes** : `naturel` = Claymore↔amont-SDPA,
  `dtype_only` = amont-FP32↔amont-SDPA. Le rapport est un test de **couverture** (le
  dtype seul produit-il au moins l'écart naturel ?), pas une décomposition additive.
  Un ratio > 1 prouve que le dtype seul ne suffit pas ; il ne quantifie pas
  précisément ce qui manque.
- **`g4_dtype_attribution.py` n'est consommé par aucun test** : observation, pas
  politique de comparaison ; il ne peut pas, par construction, élargir une tolérance.
- La fixture amont FP32 n'est **pas** commitée dans `docs/audits/fixtures/` : c'est
  voulu, pour qu'elle ne puisse être confondue avec une référence opposable. Son
  sha256 est néanmoins consigné dans le rapport d'attribution et au §7.
- **Risque principal si les bornes sont approuvées sans traiter le §6** : les kernels
  M11.5 seraient validés contre une CPU-reference dont les états profonds ne sont
  bornés par aucune des valeurs approuvées — exactement la situation que #57 existe
  pour empêcher. Le contre-risque, symétrique, est de bloquer M11.5 sur une
  amplification que §4.2 montre étrangère à la récurrence.

## 9. Ce qui est demandé à l'architecte

1. **Approuver ou rejeter** les six bornes du §5 metric par metric, en gardant la
   réserve de portée sur `max_state_rel_l2` et `per_layer_state_rel_l2`, ou les
   laisser explicitement non approuvées.
2. **Trancher l'attribution de la divergence du bloc attention/GDN**, maintenant
   mesurée (§4.2) : l'axe dtype explique le phénomène `> 1,0` à L22 (96,5 % de
   l'amplitude) et au-delà (L33), pas le profil complet. Deux issues distinctes :
   - approuver un alignement de l'attention Claymore sur la sémantique exacte de
     l'amont (ce qui rendrait le résiduel mesurable sans hypothèse), ou
   - accepter contractuellement la divergence d'implémentation, avec les courbes de
     croissance comme descripteur (§6.4).
   **Aucune modification de `AttentionDType` n'a été faite en l'absence de décision.**
3. **Statuer sur la portée de la campagne G3** telle que mesurée : 8 prompts ×
   12 variantes sur **les deux** points d'injection admis, avec les deux résultats
   contrefactuels à acter — un seul ULP BF16 flippe l'ensemble d'experts dès **L00**
   et désaccorde jusqu'à 75 % du top-1 terminal, et les quatre ordres de réduction
   produisent aussi des flips dès **L05**.
4. **Écrire** l'approbation sur l'issue #57 elle-même. Sans réponse explicite sur
   #57, G6 n'est pas acquis, #57 reste ouverte et **le gate de #52 n'est pas levé**
   (aucune ligne de kernel M11.5 ne sera écrite avant cette réponse).

Tant que cette approbation n'existe pas :

- `docs/audits/fixtures/issue57-g5-bounds-combined-2026-11-30.json` reste
  `proposed_unapproved` et n'est consommé par **aucun** test ;
- aucune tolérance primitive n'est modifiée (`2^-7`, `1e-6`, `2e-6`, `relL2 ≤ 1.0`
  restent inchangées) ;
- aucun kernel CUDA, aucun travail GPU/VRAM, aucune campagne RTX 5090.

**État depuis la décision (addendum 2026-11-30)** : l'approbation demandée ici a été
rendue, **partiellement** — voir
[`#57` commentaire `7278141224`](https://github.com/zenhit777/Claymore/issues/57#issuecomment-7278141224).
Les trois lignes ci-dessus restent vraies dans leur esprit : les deux bornes d'état
sont toujours `proposed_unapproved` et **aucun test ne consomme une borne** ; aucune
tolérance primitive n'a bougé ; aucun travail GPU engagé. Ce qui change : le fichier
de bornes porte maintenant un statut **par métrique** (quatre
`approved_architect_2026-11-30`, deux `proposed_unapproved`), sa règle d'arrondi est
celle de la décision — plus celle, abrogée, qui produisait cinq bornes à 1,0 — et son
empreinte est `e7af9280…` au lieu de `dbbbd5f7…` (via `f6943a3a…`, l'état
pré-erratum). Un erratum de l'architecte du même jour
([`#57` commentaire `7284920880`](https://github.com/zenhit777/Claymore/issues/57#issuecomment-7284920880))
a ensuite fixé la valeur normative de `routing_layer_disagreement` à la valeur
machine exacte de l'enveloppe (`0.6954822954822955`, comparaison en double
précision avec `≤`) : la troncature à six décimales que le tableau de la décision
avait recopiée depuis ce dossier n'a aucune valeur normative, et `g5_bounds.py`
refuse désormais toute borne strictement inférieure à son enveloppe mesurée. Le
détail est en §Q.5 bis de l'audit ; le tableau de §5 du présent dossier et son
tableau d'empreintes décrivent la demande **telle qu'elle a été soumise**, et ne
sont pas réécrits a posteriori.

## 10. Provenance de la campagne et des outils

- Branche : `fix/issue-57-clover-numerical-fidelity` (worktree
  `/home/sjteb/projets/claymore-wt-57`), base `main`. PR #60.
- Harnais : `crates/claymore-model-clover/tests/issue_57_g3_noise_floor.rs`
  (`#[ignore]`, exécuté explicitement, gate `CLAYMORE_M11_CHECKPOINT`, filtre
  `CLAYMORE_M11_G3_VARIANTS`).
- Outils : `tools/m11/g3_combine_reports.py`, `g4_compare.py`, `g5_bounds.py`,
  `g4_dtype_attribution.py`, `gen_m114_attention_dtype_reference.py`.
  Tests : `test_g3_combine_reports.py`, `test_g4_compare.py`, `test_g5_bounds.py`,
  `test_g4_dtype_attribution.py` — **28 tests, 0 échec**, hors checkpoint et hors GPU.
- Coûts mesurés : famille A `G3_EXIT=0` ; famille B **7632,25 s** ; replay amont FP32
  **9,34 s**. Aucun processus n'a alloué de mémoire GPU ; aucun test `cuda-driver`
  n'a été exécuté ; `nvidia-smi` consulté en lecture seule avant toute exécution
  lourde.
- Environnement : `x86_64` Linux (WSL2), Python `3.12.3`, `torch 2.12.0+cu130`
  utilisé **en CPU uniquement** (`cuda_used=False` consigné par chaque fixture),
  `torch.set_grad_enabled(False)` / `torch.inference_mode()`.
- Ce dossier et ses artefacts ne modifient ni les kernels Gemma/M10, ni les fixtures
  primitives, ni les contrats de dtype, et ne touchent à aucun fichier de
  `claymore-cuda`.

## 11. Addendum G7.3 — où la divergence des états est localisée (30 novembre 2026)

**Ce qui est ajouté.** Une localisation par sous-étages sur L01 et L02, avec les
opérandes authentiques de l'amont (fixture
`docs/audits/fixtures/issue57-g73-substage-reference-2026-11-30.json`, sha256
`cf3b5944dbe31bf4f1246a85ed16498710eabca04fa1520f3732201daf65b6e8`, `cuda_used=False`),
obtenu par l'option additive `--per-token-layers 1,2` du générateur épinglé
(`gen_issue57_stage_reference.py`), rejeu de 1 min 37 s à **16,86 GiB de RAM**, zéro VRAM.
Mesure : `crates/claymore-model-clover/tests/issue_57_gdn_causal_stage_isolation.rs::g73_substage_localization_on_authentic_l01_and_l02_operands`.
Tableau complet et conditions au §Q.6 du rapport d'audit.

**Ce que cela change au dossier.** Les quatre sous-étages du bloc GDN
(`causal_conv_silu`, portes → `exp(g)·état`, `recurrent_commit` état, lecture `y`)
reproduisent l'amont dans les bornes déjà épinglées sur L01 comme sur L02, la
convolution à l'identique bit près. La divergence portée par `gdn_ssm_state` à L01 et
L02 n'est donc **pas produite** par les primitives GDN : elle entre dans le bloc par
l'entrée de couche. Aucune borne d'état nouvelle n'est proposée ici pour ce chemin, et
les primitives `2⁻⁷`, `1e-6`, `2e-6`, `relL2 ≤ 1,0` restent inchangées.

**Ce que cela ne résout pas.** Les deux escalades issues de l'enveloppe union
(`tools/m11/g7_union_envelope.py`,
`docs/audits/fixtures/issue57-g7-state-envelope-union-2026-11-30.json`, PR #66 en
attente de fusion : `gdn_ssm_state` 2,670733664618272 à la couche 33,
`kv_value` 1,370993018368108 à la couche 35) restent ouvertes et **portées par la
branche FP32 amont elle-même** : l'arbitrage attendu de l'architecte n'est pas
affecté par G7.3. La localisation déplace seulement la question de « quelle primitive
GDN dérive » à « pourquoi l'entrée de couche diverge dès L00, à dtype identique ».

**Complément — les cinq sous-étages de la condition §4.3.** La condition nomme « norme
d'entrée, projections, convolution, portes, récurrence » ; la version ci-dessus de la
localisation n'en couvrait que trois. Le générateur a donc aussi déroulé `layer_input` et
`attention_norm_in` (motifs BF16 complets sur L01/L02) et le rejeu a été relancé : le
fixture **actuellement commité** est `sha256 aaa11a7d0326953ea90e5ab3d07e955b116981590a89751ada36205bb31fa232`,
5 112 976 o (le sha `cf3b5944…` ci-dessus est celui du premier rejeu, remplacé au même
chemin), 1 min 05 s 54, **16,83 GiB de RAM**, zéro VRAM, `cuda_used=False`. Norme
d'entrée et projections étant alimentées par des poids trop larges pour un JSON
committable (2048 et 8192 × 2048), elles sont mesurées par les appels de production
`rms_norm_zero_centered` et `linear` sur le dépôt épinglé, dans un test `#[ignore]` du
même fichier (`g73_input_side_substages_on_authentic_l01_and_l02_operands`), au critère
`relL2 ≤ 1,0` **déjà épinglé** par G2 — aucun nombre nouveau. Résultat : norme d'entrée
`relL2` 4,105e-5 / 1,021e-4 (1 et 4 éléments divergents sur 8 192, `max_rel` 5,917e-3 et
6,098e-3, donc sous `2⁻⁷` par élément) ; projections `in_proj_qkv` 3,384e-5 / 8,487e-6,
`in_proj_z` 5,023e-6 / 5,338e-6. Tableau complet, diagnostics de dénominateurs et
discussion au §Q.6 du rapport d'audit.

**Statut.** G7.3 livré sur les cinq sous-étages nommés par §4.3, G7.2 et G7.4 livrés
(PR #66, enveloppe union + escalade en code de sortie 6). **G7.5 déposée le 2026-11-30,
commentaire `7283587090` de #57** : deux bornes candidates à approuver telles quelles
(`gdn_conv_state` 0,5839099185610239 à la couche 28 ; `kv_key` 0,7240191247557651 à la
couche 35), deux escalades à trancher (`gdn_ssm_state` 2,6707336646182718 à la couche 33 ;
`kv_value` 1,3709930183681083 à la couche 35 — aucune tolérance ne se dérive d'une enveloppe
≥ 1,0), ; le point `routing_layer_disagreement` est désormais arbitré par l'erratum architecte du 2026-11-30 (commentaire `7284920880` de #57) : la valeur machine exacte `0.6954822954822955` du rapport G3 est normative, comparée en double précision avec `<=`, et la troncature `0.695482` n'a aucune valeur normative. Le fixture régénéré correspondant porte le SHA-256 `e7af92801f72ba1edb1d55fdc86db483722b72aba56c27f021df61fdac9e228a`.
Aucune borne n'est auto-approuvée ; les quatre métriques restent `proposed_unapproved` ou
`escalated_no_bound` dans le code et dans les fixtures.
