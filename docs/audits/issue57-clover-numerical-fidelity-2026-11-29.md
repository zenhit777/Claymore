# Issue #57 — Fidélité numérique Clover vs l'amont épinglé : audit, isolation, correctif, harness (2026-11-29)

Branche : `fix/issue-57-clover-numerical-fidelity` (base `main` `a8c8d82`).
Périmètre : critères 1–6 et 8 de l'issue #57, CPU uniquement, sans GPU/VRAM.
Le checkpoint épinglé a été utilisé pour les campagnes G2–G5 (rejeu upstream et
comparaisons aux dimensions réelles) ; les harnais A3.1/A3.2 restent des exécutions
distinctes décrites en §H. Critère 7 : report explicite vers #52 / WP0 (§I).

## A. Question posée

L'issue #57 (rapport de campagne 2026-11-27, §6.1–6.3 de
`m11.4-upstream-differential-2026-11-27.md`) constatait : routing naturel
dégradé (top-1 5566/1167/198/9707 amont vs 198/198/11024/4977 Claymore),
`layer_output` causale croissant de 1,74e-3 (L00) à 5,18e-2 (L39) pendant que
la preview reste ≤ 4,9e-3, avec attribution de l'asymétrie à l'évolution de
l'état récurrent GDN (`recurrent_commit`) et cause résiduelle « à isoler dans
les réductions FP32 (normalisation, einsum/dot, exponentielle, ordre
d'accumulation) ». Le SiLU/sigmoïde (B1) était déjà corrigé (parité A3.4
10/10, `m11.4-a34-silu-parity-2026-11-29.md`).

## B. Candidate auditée — ordre de mise à l'échelle de la requête GDN

Formule amont épinglée (`gen_cpu_reference.py:33`, transcription
`modeling_clover_moe.py:250-267`) : repli de `/key_dim**0.5` dans `q`
**avant** l'einsum ; Claymore multiplie le résultat du `dot` après coup
(`clover_gdn.rs:401`, `:492-493`). Mesure (sonde torch CPU 2.12.0+cu130 mono-
thread, domaine du micro-fixture récurrent, émulation FP32 des deux ordres,
toutes autres opérations identiques) :

| variante | `REC_OUTPUT` divergents (torch = référence) |
|---|---|
| ordre Claymore (échelle après dot) | 7/12 |
| repli division dans q (ordre amont) | 7/12 |
| repli multiplication dans q | 7/12 |

Les trois variantes sont au même niveau, dominé par le plancher d'ULP §D. Le
repli n'a **aucun gain mesurable** sur le domaine fixture ; il modifierait la
numérie de production sans preuve de fidélité. **Décision : production
inchangée**, écart documenté comme variante d'ordre à plancher ULP (pas un
défaut : le `dot` est une somme de 128 termes côté checkpoint, l'argument de
l'écart est un facteur d'accumulation, pas un ordre opératoire). Le harness §F
localise le premier étage divergent s'il bouge.

## C. Candidate auditée — normalisation L2/RMS `1/sqrt` vs `rsqrt`

`torch.rsqrt` (noyau glibc/aten) diffère de `1/x.sqrt()` sur **2 878 valeurs /
20 000** du domaine échantillonné [1e-6, 64] (100 % des écarts ≤ 1 ULP). Sur
les sommes de carrés du fixture récurrent : 0 écart (le code passe déjà les
asserts bit-à-bit du fixture §F). Reproduire `rsqrtf` exactement exigerait de
lier les internes glibc ; non fait, **plancher documenté**. Impact borne :
1 ULP d'entrée d'état → ≤ 2 ULP de sortie après récurrence, sous la borne
primitive 2⁻⁷.

## D. Candidate auditée — softplus de la porte de décroissance

`gdn_gates` (`clover_gdn.rs:91`) : `max(0,x) + ln_1p(exp(-|x|))` ; amont :
`F.softplus` torch (branche `x>20 → x`, sinon `log1p(exp(x))`, noyau CPU
fusionné). Mesures (torch CPU, `log1p`/`exp` tenseurs FP32) :

| forme évaluée sur [-80,80] (32 001 pts) | divergents vs `F.softplus` |
|---|---|
| forme Claymore | 1 671 |
| forme amont littérale (`where(x>20,x,log1p(exp x))`) | 1 528 |
| domaine fixture [-80,80]+bords (3 213 pts) | 181 |

Tous les écarts mesurés ≤ 1 ULP (ex. premier écart x=-79,05 :
4,6668076e-35 vs 4,6668073e-35). `F.softplus` est un **noyau fusionné**
qu'aucune séquence élémentaire FP32 ne reproduit bit-à-bit ; la forme Claymore
est celle de l'amont mathématiquement. **Décision : production inchangée**,
borne primitive épinglée par
`gdn_gate_softplus_stays_within_primitive_bound_vs_pinned_torch_kernel` et
compteur reproductible par le test ignoré
`gdn_gate_softplus_bitwise_divergence_metric` (181/3213). L'effet sur l'état
(decay × ~1 ULP, `exp(decay)` inchangé à ≤ 1e-7 près) est sous le plancher.

## E. Défaut confirmé et corrigé — renormalisation des poids de route

`route_batched` recalculait un softmax décalé restreint aux k sélectionnés
(`(score − max_k).exp()` sur k valeurs). L'amont (`routing_from_logits`,
épinglé par la fixture différentielle A3) **récolte les probabilités du softmax
pleine ligne**, les renormalise par une seule division sur la somme
sélectionnée bornée `1e-12`. Math identique, bits différents : déviation
relative max mesurée **3,0e-7** (400 tirages 8 experts/k∈{2,8}) — sous la
borne 2⁻⁷, donc **jamais visible dans A3**, mais c'est l'ordre opératoire de
la spécification épinglée que #57 demande d'aligner (critère 2).

Correctif (`crates/claymore-model-clover/src/moe.rs`, route_batched) :
réutilisation des probabilités pleine ligne déjà calculées (:163), récolte
des ids sélectionnés (probabilité exactement 0.0 pour un expert masqué par le
coreset, comme le masquage -infra-avant-softmax amont), somme séquentielle
dans l'ordre des fentes, `max(1e-12)`, une division. Suppression de la branche
`EmptyTokenRoute` (inatteignable : les logits non-finis sont rejetés à
l'entrée ; le dénominateur est borné par `1e-12` comme l'amont, qui ne
revient jamais en erreur).

Rouge : `docs/audits/logs/issue-57-red-renorm-2026-11-29.txt` —
`route_weights_follow_upstream_gather_renormalize_sequence` échoue de 1 ULP
(`1060841127 != 1060841128`, token 0 fente 0), exactement la classe d'écart
de la formule réimplémentée. Vert : même test + `issue_57_moe_natural_routing`
(§G). Non-régression : les 16 trajectoires épinglées `m11_4_low_confidence`
sont inchangées (l'écart < ulp d'argmax) ; suite model-clover 104/104.

## F. Harness différentiel obligatoire (CPU, sans checkpoint)

`crates/claymore-tensor/tests/issue_57_gdn_stage_harness.rs` — échelle
d'étapes de la chaîne GDN de production sur les micro-fixtures torch
(gates → conv causale → conv bloc → commit récurrent → preview), par étape :
`max_abs`, `max_rel`, `rms_rel`, nombre hors borne primitive, index du
premier élément divergent, plus la ligne `first divergent stage`. Bornes :
celles, inchangées, de la politique de la fixture (relatif 2⁻⁷ BF16, absolu
1e-6 portes FP32, 2e-6 état FP32 — `tools/m11/README.md`).

Résultat de la campagne fixture (log §J) : **les 8 étages sont à zéro écart
bit-à-bit** sur le domaine fixture. Conséquence pour l'isolation demandée :
sur le domaine échantillonnable CPU, `recurrent_commit` reproduit exactement
la formule amont — l'erreur causale croissante observée sur le checkpoint
(L39 5,2e-2) n'est **pas** reproductible sur micro-fixtures ; sa cause est
l'accumulation à grande échelle (`einsum` BLAS multi-blocs côté amont, `dot`
scalaire côté Claymore, `mul_add` vs additions appariées, §C et
`m11.4-upstream-differential-2026-11-27.md` §6.3 « bruit de front »),
amplifiée sur 40 couches par la récurrence d'état. Le harness §H (A3.3/A3.4,
checkpoint) localise la première couche divergente par étape et reste
l'instrument de référence pour ce domaine.

## G. Routing naturel (critère 2) — tests et résultats

`crates/claymore-model-clover/tests/issue_57_moe_natural_routing.rs`, sur la
nouvelle section de fixture `MOE_*` (logits 4×8, softmax pleine ligne /
`argsort(descending, stable)` / récolte / clamp-div, **preview off**, aucun
id injecté) :

- `natural_routing_matches_pinned_upstream_ids_and_weight_bound` : ids exacts
  **4/4**, poids **bit-à-bit égaux à torch 8/8** après le correctif §E
  (`max_rel=0`, métriques émises) — la borne 2⁻⁷ n'est pas nécessaire ici.
- `tie_groups_route_by_ascending_expert_index` : groupes ex-aequats en frontière
  de top-k et en queue de ligne, k=2 et k=4 — règle stable croissante par id
  (règle amont confirmée dans la forensique A3.4).
- `coreset_preview_zeroes_masked_slot_weights` : preview, masse top-p
  dominante → coreset singleton, fente masquée de poids exactement 0.0.
- `natural_routing_is_input_determined_and_reproducible` : ids dérivés des
  logits (jeux distincts → ids distincts) ; rejeu bit-à-bit identique
  (reproductibilité CPU demandée au critère 5).

Distinction naturel vs injecté (§H) : les tests §G n'utilisent **aucun**
mécanisme d'injection ; le sentier injecté reste exclusivement A3.4
(`pinned_plan`, routeurs épinglés par la fixture). Aucun des deux ne
re-étiquette l'autre.

## H. Harnais checkpoint (gated — non exécutés ici, autorisation requise)

Commandes exactes (CPU, release, ~90 s/test, jamais GPU ; `nvidia-smi` lu :
le travail ne demande aucune VRAM) :

```bash
CLAYMORE_M11_CHECKPOINT=/home/sjteb/models/Clover-35B-A3B-Preview-4b0402b \
  cargo test --release --locked -p claymore-model-clover --test m11_4_upstream_differential \
  -- --ignored --nocapture --test-threads=1   # A3.3 naturel + A3.4 injecté
CLAYMORE_M11_CHECKPOINT=/home/sjteb/models/Clover-35B-A3B-Preview-4b0402b \
  cargo test --release --locked -p claymore-model-clover --test m11_4_pinned_checkpoint \
  -- --ignored --nocapture --test-threads=1   # A3.1 intégrité + A3.2 génération
```

Ces harnais comparent par couche et par étape (embedding → GDN/attn → norm →
router → MoE → résiduelle) logits routeur, ids experts top-k, poids,
états intermédiaires et sorties finales ( Recorder + lignes de diff,
`tools/m11/summarize_differential_log.py` pour le tableau), avec
`DEFAULT_RTOL=2⁻⁴` et `REL_L2_BOUND=1.0` **inchangés** (politique §8 du
rapport 27/11 : « ne pas modifier DEFAULT_RTOL, REL_L2_BOUND ni la borne
primitive 2⁻⁷ pour faire passer le différentiel »). État attendu : A3.4 vert
depuis B1 ; A3.3 vert jusqu'au frontier L01/L03, puis divergence par couches
documentée (l'objet même de #57, localisable par ce harness).

## I. Critère 7 (enregistrement dispatch primitive) — report décidé et livré séparément

L'arbitrage architecte consigné sur #52 distingue explicitement deux travaux :
le registre WP0 est obligatoire **avant le premier kernel M11.5**, tandis que la
migration du forward Clover vers le dispatch est reportée à M11.6. Le registre
n'est donc pas abandonné ni laissé à une décision future : il est livré dans la
PR #62, avec huit `OpKind` Clover distincts, contrats CPU explicites, refus sans
fallback, exécution CPU de référence via `TensorDispatcher` et tests de parité
bit-à-bit dispatch ↔ appels directs. Cette PR #60 reste limitée à G1 pour la
fusion ; elle ne prétend pas satisfaire à elle seule le critère 7 ni lever le
gate #52.

## J. Preuves d'exécution

- Rouge : `docs/audits/logs/issue-57-red-renorm-2026-11-29.txt`
  (1 échec, 1 ULP — formule réimplémentée).
- Vert + métriques harness : `docs/audits/logs/issue-57-green-2026-11-29.txt`
  (harnais §F tous étages à zéro, sonde softplus ignorée 181/3213, §G 4/4,
  cycle de vie §K 6/6).
- Suites complètes des deux crates vertes (104 lib model-clover, 125 lib
  tensor, 16 low-confidence inchangés) — commande dans le vert §J.
- Workspace complet, fmt, clippy : voir validation globale (rapport final).

## K. Contrats de cycle de vie GDN (déterminisme CPU, critère 5)

`crates/claymore-model-clover/tests/issue_57_gdn_lifecycle.rs` (6 tests,
backend de production + checkpoint synthétique) : preview bit-à-bit
immutateur de l'état propre (GDN 3× et attention KV, avant/après identiques) ;
commit exactement une fois (`committed_tokens` +valides seulement) ; commit
incrémental == commit groupé bit-à-bit (sorties + conv + ssm) ; jeton invalide
transparent pour l'état (trou == compact) ; indépendance de frontière de
bloc (2+3 == 5) ; `reset_session` → preview après reset == preview backend
neuf, et la preview lit bien l'état avancé (≠ avant reset).

## L. Ce que ce rapport n'établit pas

- Comportement réel sur le checkpoint : les harnais §H sont `#[ignore]`d et
  non exécutés ici (pas d'autorisation) ; la chaîne CPU (fixtures + cycle de
  vie) est prouvée, la dérive L39 reste cantonnée au domaine grand-tenseur
  par le harness, pas corrigée.
- GPU/CUDA : hors périmètre, aucune allocation (politique AGENTS.md).
- La borne « erreur GDN causale dans les bornes définies et validées avant
  M11.5 » : les bornes actuelles (REL_L2=1.0, rtol 2⁻⁴, primitif 2⁻⁷) ne
  sont **pas** modifiées ; la validation de leur adéquation pour M11.5
  relève d'une décision Tech-Lead/Architecte sur les chiffres A3.x §H.

## M. Mission complémentaire — rejeu checkpoint 2026-11-30 (CPU, zéro VRAM)

> **Note de datation (correction documentaire, sans effet sur les résultats).** Les en-têtes §M et
> §N portent la mention « 2026-11-30 » alors que tous les commits de cette branche sont horodatés
> `2026-11-29 +0100` (`git log` : `7d3978b` 14:54:36, `e915c93` 14:54:45, `01ff634` 15:12:51,
> `3178102` 16:05:38) et que les journaux cités portent encore le suffixe
> `…-2026-11-30.txt`. C'est une artefact de nommage des journaux produit en fin de session, pas un
> fait d'exécution : les mesures décrites ont été produites le 2026-11-29. Les en-têtes et les noms
> de fichiers ne sont **pas** renommés — ils sont référencés tels quels dans la réponse de revue
> (§N.1) et dans le rapport de mission consolidé ; les renommer casserait les renvois croisés et
> ferait disparaître la correspondance avec les artefacts déjà publiés.

### Contexte d'exécution

`nvidia-smi` consulté avant les runs : 31 513/32 607 MiB utilisés, 98 % d'utilisation, un
processus compute utilisateur (pid 3283176) — **GPU non utilisé** : les quatre harnais sont
purement CPU (`torch` non instancié côté CUDA par les générateurs ; harnais Rust CPU only,
65 GiB RAM disponibles). Logs bruts versionnés :
`docs/audits/logs/issue-57-checkpoint-pinned-2026-11-30.txt` (A3.1+A3.2, exit 0, 2 passés,
108 s) et `docs/audits/logs/issue-57-checkpoint-differential-2026-11-30.txt` (A3.3 naturel +
A3.4 injecté, exit 0, 2 passés, 95,6 s). Post-fix renorm (`6904665`) : le harnais passe, les
bornes gelées (`DEFAULT_RTOL=1/16`, `REL_L2_BOUND=1.0`, primitif 2⁻⁷) inchangées.

### A3.1/A3.2 (intégrité + génération)

Intégrité du checkpoint vérifiée ; génération de 3 tokens (9707, 198, 9707) ; `causal_replay_verified`
sur les 40 couches (GDN linéaire et KV full-attention concordants sur le rejeu causal du premier
bloc résolu) ; libération des sessions : `retained sessions/tasks → 0/0` après réclamation
(co-vérification accidentelle de la frontière #36 sur le chemin de production).

### C3 — localisation de la première divergence (naturel)

- **Premier écart mesurable** : `attention_output#L00` max-rel 4,1e-4 (sous 2⁻⁶) ; **premier
  élément > 2⁻⁶** : `router_logits` **L00** (1/64 éléments, max-rel 4,2e-3) — dérive de bruit
  d'accumulation dans la chaîne embedding→norm→attention→route, pas une erreur structurelle.
- **Premier flip d'ensemble d'experts** : **L01** (prefill naturel ; preview L06, continuation L03) ;
  flips d'ordre seuls dès L00 ; **zéro flip d'ensemble en couche 0** (assert contractuel, passe).
- Premiers états > 2⁻⁶ : `kv_key/kv_value#L03`, `gdn_conv_state#L04`, `gdn_ssm_state#L13`.
- **Courbes de croissance (naturel, relL2)** : `gdn_conv_state` 7,4e-1 (prefill, L39) / 8,1e-1
  (continuation) ; `kv_key/value` ≈ 9,4–9,6e-1 (L39) ; `gdn_ssm_state` **franchit 1,0 à L21-L22**
  (L22 : 1,39) — non appliqué au-delà de la concordance d'entrées, mais mesuré et documenté.
- Sorties appliquées : `layer_output`/`moe_output`/`attention_output` ≤ 4,2e-3 relL2 (prefill) et
  ≤ 5,7e-3 (continuation) — l'amplification est dans les **états causaux** (récurrence GDN,
  cache KV), pas dans les activations courantes.
- Effet terminal : sur le bloc preview 0 naturel, flip top-1 près de la frontière
  (amont 5566 → Claymore 48, recouvrement top-10 4/10) ; blocs 1-3 : top-1 conservé
  (recouvrements 9-10/10). En routage **injecté** (A3.4) : **zéro divergence de classement
  token** (assert), comme exigé.

### Verdict cause (C3)

Aucune cause structurelle (layout, permutation, ordre de fusion) émerge : les primitifs
non linéaires sont épinglés **bit-exacts** contre la transcription amont (fixtures
`clover_gdn_upstream_fixtures`, et désormais la chaîne MoE complète §M.1 ci-dessous), et
l'écart restant est du bruit d'accumulation d'un seul ULP (ordres de réduction BLAS/torch vs
boucles mul_add — non réductible sans épingler l'ordre de `gemm` torch, hors contrat) amplifié
causalement par la récurrence GDN et le cache KV. **Aucune modification de production
unilatérale** : le seul candidat restant (scores/ probs attention déjà en chaîne épinglée
`ATTN_OUTPUT`/`ATTN_GATED_OUTPUT`) est couvert par ses propres fixtures bit-exact ; basculer
`AttentionDType` serait sans effet mesurable et violerait la politique « mesurer avant ».

### M.1 — Différentiel bits de la chaîne MoE (C1, nouveau)

`tools/m11/gen_cpu_reference.py` génère désormais une transcription de
`CloverExperts.forward` (amont 515-531), `linear_fp32_output` CPU (466-479), `CloverMLP.forward`
(509-511) et la porte sigmoidée de l'expert partagé (567) : 12 constantes additives
(manifeste `m11.2-cpu-reference-manifest.json` mis à jour : 35 fixtures / 8 044 valeurs ; les
26 constantes préexistantes sont **byte-identiques**, vérifié par diff).
`tests/issue_57_moe_gate_differential.rs` : `execute_moe_cpu` est **bit-identique** à l'ordre
d'arrondi amont (sortie verte immédiate — l'ordre de production est conforme à la transcription ;
le test est une épingle, pas un correctif) et le fixture est **discriminant** :
`MOE_OUTPUT_ALT` (SiLU arrondi en BF16 avant la multiplication de porte — mauvais ordre) diffère
sur ≥1 élément, prouvé par le second test. La chaîne experte MoE **n'est pas** une cause de la
dérive par couche.

### C5 — Proposition de borne de fidélité GDN (NON APPROUVÉE)

Proposition pour la clause de dérogation de #52 (gate M11.5), fondée sur les tables mesurées
ci-dessus, **à faire approuver explicitement par l'architecte avant usage** ; elle ne modifie
aucune tolérance existante :

1. **Élémentaire (chemin preview/bidirectionnel)** : rtol relatif à `row_absmax` ≤ **1/16** à
   toutes les 40 couches (déjà la borne appliquée ; mesuré ≤ 6,25e-2 partout).
2. **Élémentaire (chemin causal)** : borne appliquée aux couches ≤ 1 uniquement (contrat actuel) ;
   mesuré ≤ 4,7e-3 max-rel et relL2 ≤ 8,0e-3 aux deux premières couches.
3. **relL2 par étape** : ≤ **1,0** appliqué partout où les entrées concordent et **partout sous
   routage injecté** ; maximums mesurés sous injecté : `attention_output` 7,16e-1,
   `gdn_ssm_state` 5,12e-1, `kv_key/value` 3,2e-1/5,9e-1 — marge connue.
4. **États causaux au-delà de la concordance d'entrées** : pas de borne élémentaire ; la
   fidélité est caractérisée par la **courbe de croissance** consignée (conv_state 7,4e-1→8,1e-1,
   ssm_state 1,15→1,39 à L22, KV 9,4e-1 à L39 en naturel) : toute dérogation M11.5 doit citer
   ces courbes, pas un seuil unique.
5. **Classement** : sous routage amont, égalité token exacte (déjà assertée) ; en naturel, flips
   top-k près des frontières admis à la couche ≥ 1 et **interdits en couche 0** (déjà asserté),
   avec recouvrement top-10 ≥ 8/10 mesuré sur les 4 lignes testées.
6. **Critère de dispatch (#57 item 7)** : `OpKind` (`contracts.rs`) ne couvre toujours aucune
   opération GDN/MoE et Clover contourne le dispatch ; tant que les kernels M11.5 ne sont pas
   écrits, aucune parité dispatch n'est applicable — consigné, non modifié.

### Limites du rejeu

- Scénario unique : prompt de 4 tokens / 2 blocs, jeu de formes du harnais ; les courbes de
  croissance dépendent de la profondeur de contexte et devront être rejouées à blocs plus longs
  avant toute revendication de serving.
- La dérogation « bruit d'accumulation » suppose que l'ordre de réduction CPU de torch n'est
  pas contractuel ; si l'architecte exige la parité bits complète en states, la voie est un
  re-tuning de la chaîne amont (hors périmètre) et non un élargissement de tolérance.

## N. Réponse à la revue Tech-Lead du 2026-11-29 sur la PR #60 (2026-11-30)

> **Note de datation** : voir la note en tête de §M — la mention « 2026-11-30 » de cet en-tête est
> le même artefact de nommage ; la revue et cette réponse sont du 2026-11-29.

Trois blocages étaient posés. Périmètre de cette section : CPU uniquement, **zéro VRAM**
(`torch.cuda.is_initialized() == False` consigné au journal ; le processus de calcul de
l'utilisateur occupait le GPU, non touché). Journal complet des commandes et sorties brutes :
`docs/audits/logs/issue-57-first-divergence-2026-11-30.txt`.

### N.1 Blocage « CI sur le commit de correctif »

- CI sur `01ff634` (HEAD de la PR au moment de la revue) : run **46271588344**, les deux jobs
  **SUCCESS** — « Format, test, and lint » et « Minimum supported Rust 1.86 » (terminé le
  2026-11-29T14:13Z). La revue demandait la preuve sur le commit du correctif, pas sur un HEAD
  antérieur : `01ff634` est le commit du correctif §E.
- Sonde vs comparateur : les deux lisent **la même tranche avec le même pas** —
  `m11_4_upstream_differential.rs` compare `&actual[row*hidden_size..(row+1)*hidden_size]` avec
  `hidden_stride` (comparateur) et la sonde de diagnostic imprime
  `sampled_prefix(&actual[row*hidden_size..], hidden_stride, 6)` sur la même tranche. Épinglé par
  `diagnostic_probe_uses_the_same_stride_as_the_numeric_comparison` (ligne 1312), qui fixe la
  fonction d'échantillonnage elle-même ; le décalage de la revue (99/10/20) est exactement le
  symptôme d'un pas ignoré, et il ne peut plus revenir.
- Sur le HEAD de cette section : `cargo fmt --all --check` propre, `cargo clippy --workspace
  --all-targets --locked -- -D warnings` sortie 0, `cargo test --workspace --all-targets --locked`
  sortie 0 — **34 suites, 505 passés, 0 échec, 18 ignorés** (les seuls ignorés sont les harnais
  gated sur checkpoint réel).

### N.2 Frontière de preuve nouvelle : rejeu authentique, couche par couche

`tools/m11/gen_issue57_stage_reference.py` exécute l'**authentique** `modeling_clover_moe.py`
épinglé (SHA-256 `2584bd55…`, révision `4b0402b`) sur le checkpoint réel, sur CPU :

- le modèle est construit sur l'appareil *meta* et chaque couche n'importe que ses tenseurs depuis
  les shards (pas de `from_pretrained` : 69 GiB → jamais atteint) ; pic RSS mesuré **16,8 GiB**
  (pages mmap touchées), 52,40 s ;
- la fidélité du rejeu est une **barre dure** : les valeurs de la chaîne sont comparées bit-à-bit
  au fixture M11.4 déjà audité, et le générateur sort 4 sans écrire à la moindre divergence ;
- les valeurs d'étage sont capturées par hooks sur les modules amont (pas de re-derivation) :
  hook *pre* sur `layer.mlp.experts` → ids et poids de route **tels qu'amont les a décidés**,
  sonde sur `causal_conv_silu`, proxy sur `einsum`/`where` (opérandes compris) ;
- la fixture `m114-issue57-first-divergence.json` (3 873 044 octets) porte par passe
  (`preview`/`prefill`/`continuation`) et par couche : logits du routeur **complets** (256 motifs
  de bits BF16), entrée du routeur, ids + poids amont, `in_proj_qkv/a/b/z`, `norm_in`, `out_proj`,
  `conv_mixed` complet pour la couche 0, les étapes par jeton (`decayed`, `remembered`, `y`,
  `state_after`), plus `stage_parameters` = `A_log`, `dt_bias`, `conv1d.weight` de la couche 0
  lus depuis les shards → **un test de stage n'a pas besoin du checkpoint**.

### N.3 Blocage « fidélité naturelle non démontrée » — ce qui est bit-exact, où diverge, pourquoi

**(a) Bit-exact sur opérandes réels.**

| Contrat | Preuve | Mesure |
| --- | --- | --- |
| Décision de routage (ids) sur logits identiques | `issue_57_natural_routing_parity::routing_on_pinned_logits_reproduces_pinned_ids_and_bounded_weights` | **0 divergence sur 360 décisions × 120 couches-passes**, ordre canonique (descendante, égalité par id croissant) épinglé par `recorded_rows_order_by_descending_value_then_ascending_expert_id` |
| Convolution causale + SiLU | `issue_57_gdn_causal_stage_isolation::conv_stage_is_bit_exact_on_pinned_operands` | **0/32 768 éléments** différents (bits BF16), opérandes `in_proj_qkv` réels + `conv1d.weight` épinglé |
| Chaîne d'experts MoE (SwiGLU, down FP32, somme de routes) | §M.1 (inchangé) | bits identiques sur le fixture épinglé |
| Arrondi unique de `silu(gate)*up` | `issue_57_bf16_silu_up_rounding` (5 tests) | 42 cas / 7 classes de valeur, **14 cas séparateurs** qui rejetteraient l'arrondi prématuré de la porte ; le noyau `silu_scalar` reproduit `F.silu` au bit près sur les 42 opérandes enregistrés |

**(b) Premiers éléments divergents, mesurés à la primitive (bornees inchangées).**

| Étage (couche 0, passe prefill) | Éléments différents | Pire relatif | Premier indice divergent |
| --- | --- | --- | --- |
| portes → `exp(g) * état` | 16 / 384 | 7,7e-6 | 311 296 |
| `recurrent_commit` — état | 295 / 512 | abs 2,3e-10 | 32 768 |
| `recurrent_commit` — lecture `y` | 233 / 256 | 8,8e-7 | 0 |
| poids de route FP32 | 1723 / 2880 | **≤ 4 ulp** | — |

Tous ces écarts restent **sous les bornes primitives déjà en vigueur** (relatif 2⁻⁷, absolu
2e-6 sur l'état) ; aucune n'est élargie. La borne de 4 ulp des poids de route est une **mesure**
(consignée comme clôture de régression dans le test), pas une tolérance choisie : la cause est
l'ordre de sommatation vectoriel de `torch.softmax` sur les 256 exponentielles, que trois
émulations (scalaire, 8 voies, pair-à-pair) ne reproduisent pas (3/360, 4/360, 6/360 lignes de 8
poids identiques) — elle dépend donc du dispatch SIMD de l'hôte et ne peut pas être rendue
bit-exact de façon portable. La décision de routage, elle, ne dépend pas de ce terme.

**(c) Pourquoi les inversions d'ensemble d'experts suivent.** Marges exactes de frontière top-8
(k=8 vs k=9) des logits épinglés, en ulp BF16, mini par couche :

| Passe | L00 | L01 | L02 | L03 | L06 | couche de l'inversion naturelle | marge à cette couche |
| --- | --- | --- | --- | --- | --- | --- | --- |
| preview | 1 | **0** | 1 | 1 | **0** | L06 | **0 ulp** |
| prefill | 1 | 1 | **0** | **0** | **0** | L01 | **1 ulp** |
| continuation | 2 | 1 | 7 | **0** | 1 | L03 | **0 ulp** |

Autrement dit : **les inversions ne tombent jamais là où la décision est large** — soit la
décision épinglée est déjà une égalité exacte entre le 8ᵉ et le 9ᵉ expert (0 ulp), soit elle se
joue à un ulp, ce que la dérive mesurée des logits (pire relatif 4,1e-3 en L00 montant à 1,0e-2
en L06 — table §3a du journal) suffit à faire basculer. Épinglé par
`natural_flip_layers_are_near_tie_boundaries` (marge de la couche d'inversion ≤ marge de L00, où
l'accord est exigé). Et avec les mêmes logits, la décision de production est identique (a).

**(d) Ce qui n'est pas en cause : le « bruit d'accumulation » de l'amont.** Le plancher de
reproduction amont a été mesuré : rejeu à 8 fils **vs** 1 fil, mêmes process — **0 bit de
différence** sur les logits du routeur, les sorties, les états de GDN et les étapes par jeton pour
les 8 premières couches. L'amont est déterministe ici ; toute divergence observée doit donc être
attribuée à une différence d'ordre d'arithmétique identifiée, pas à du bruit. Les différences
d'ordre connues entre les deux côtés (audit §B/§C et cartographie interne) : moyenne RMSNorm
séquentielle côté Rust contre vectorisée/tree côté torch, `1/sqrt` contre `rsqrt`, gemms
`sdpa`/oneDNN bloqués `dpbf16` contre `mul_add` séquentiels, et attention `F32` côté production
contre SDPA BF16 côté amont.

**(e) Verdict de cette section sur la question posée.** La fidélité naturelle **n'est pas**
bit-à-bit et ne l'est pas devenue ; elle est **localisée** : premier élément divergent par étage,
sur opérandes authentiques, avec les bornes primitives inchangées, et la chaîne de décision
routage/convolution/arrondi SwiGLU tenue au bit près. La dérive qui reste est portée par les
étages de réduction (RMSNorm, gemms, portes GDN, softmax du routeur) — la section précédente (§M,
C5) rappelle que les corriger relève d'une décision d'architecte sur les bornes, pas d'un
réglage de tolérance dans cette PR.

### N.4 Blocage « deferral du dispatch OpKind non auto-approuvable »

Inventaire vérifié (et non pas résumé) :

- `OpKind` (`crates/claymore-tensor/src/contracts.rs:19-56`, `ALL: [OpKind; 18]`) : `Add`,
  `MatMul`, `SoftmaxLastDim`, `RmsNorm`, `Linear`, `RotaryEmbed`, `Attention`, `SoftCap`, `Scale`,
  `ScaleScalar`, `Widen`, `RouterTopK`, `GeluMulUp`, `GatherRows`, `ScatterAdd`, `EmbedGather`,
  `RowMask`, `ScaleBias`. Table de capacités CUDA : `CUDA_OPS: [OpSupport; 34]`
  (`crates/claymore-memory/src/cuda_tensor.rs:358-403`).
- `grep "OpKind" crates --include='*.rs'` ne renvoie que `contracts.rs`, `lib.rs` (réexport),
  `cuda_tensor.rs` et un test matériel : **`claymore-model-clover` ne référence aucun `OpKind`** —
  le chemin Clover appelle les primitives directement (`moe.rs`, `clover_gdn.rs`, `cpu_backend.rs`).
  `RouterTopK` (choix stable + renormalisation, déjà normalisé) et `GeluMulUp` (`gelu_pytorch_tanh`)
  sont consommés par le chemin M8/Gemma ; `GeluMulUp` n'a **pas** d'équivalent Clover, dont
  l'activation est SiLU — variante à ne pas réutiliser telle quelle.
- Il n'existe **aucune** variante pour les primitives Clover : portes GDN, convolution causale
  SiLU, commit récurrent, preview de bloc, RMSNorm-gated SiLU, SwiGLU SiLU, corégion de coreset.

Proposition soumise à l'architecte (**non implantée ici, non auto-approuvée**) : ajouter
`GdnGates`, `CausalConvSilu`, `RecurrentCommit`, `BlockPreview`, `RmsNormSiluGate`, `SiluMulUp`,
avec pour chaque variante sa forme canonique et sa place dans `CUDA_OPS` (F32 + BF16), puis faire
passer le chemin Clover par le registre. Décisions attendues de l'architecte : (1) périmètre —
registre d'abord documentaire ou conversion effective des appels ; (2) phase — proposition M11.6,
après la livraison de l'hôte de génération, puisque le registre n'a pas encore d'appelant de
production pour Clover ; (3) sorts de `RouterTopK`/`GeluMulUp` (réutilisation ou spécialisation
Clover). Tant que ce n'est pas tranché, le critère 7 de l'issue #57 reste **non satisfait** et
n'est pas compté comme couvert par cette PR.

### N.5 Limites de cette section

- Aucun comportement GPU validé (aucune allocation VRAM ; politique AGENTS.md).
- La fidélité bit-à-bit des poids de route FP32 n'est pas atteignable de façon portable (§N.3 b) :
  la borne est une mesure, pas une promesse théorique.
- Le rejeu authentique est celui d'une seule exécution amont sur cette machine (déterminisme
  vérifié §N.3 d), pas d'un balayage de matérielles : un hôte CPU différent peut changer l'ordre
  SIMD de torch et donc les bits des poids de route, sans changer la décision de routage.
- Les étages d'attention (SDPA BF16 amont vs `AttentionDType::F32` production) sont mesurés mais
  non corrigés ; la correction demande une décision d'architecte (dtype + noyau) et un gain mesuré.

---

## O. Instrumentation des portes G2, G3, G5 (2026-11-29, CPU, zéro VRAM)

> **Datation.** Cette section a été rédigée le 2026-11-29 (≈ 23h55, Europe/Paris) et commitée
> après le passage à minuit ; l'horodatage exact des commits est dans `git log`. Contrairement
> aux en-têtes §M et §N (voir leur note de datation), aucune mesure décrite ici n'est antérieure
> à la date de son en-tête.

Cette section ajoute les **outils** des portes G2/G3/G5. Elle ne change **aucune
valeur de production** : `git status` de la passe ne touche que `tools/m11/`,
`docs/audits/` et deux fichiers de test d'intégration ; aucun `crates/*/src/`
n'est modifié, aucune tolérance n'est déplacée.

### O.1 Ce qui est ajouté

| Fichier | Rôle |
|---|---|
| `tools/m11/g2_dump.py` | contrat des étages G2 + écrivain de tenseurs bruts (dtype, forme, éléments, octets, SHA-256 par fichier) et manifeste de génération |
| `tools/m11/gen_issue57_stage_reference.py` | modes `--g2-out`, `--g2-tokens`, `--g2-plan-only`, `--g2-plan-config` ; nouvelle capture `attn_norm_in` (pre-hook sur le module d'attention) qui fournit l'opérande **post-`input_layernorm`** exactement telle qu'amont |
| `tools/m11/gen_issue57_g3_prompts.py` | génère le jeu de prompts fixes G3 (8 prompts, 4/8/16/31/32/33/64/128 jetons, tête = prompt M11.4 épinglé, corps = LCG documenté dans la plage BPE du fixture tokenizer épinglé) |
| `docs/audits/fixtures/issue57-g3-prompts.json` | jeu de prompts **commité**, régénérable, avec SHA-256 par prompt et empreintes des sources |
| `crates/claymore-model-clover/tests/issue_57_g2_real_dims.rs` | différentiel d'étages à dimensions réelles (ignoré, `CLAYMORE_M11_G2_DIR` + `CLAYMORE_M11_CHECKPOINT`) |
| `crates/claymore-model-clover/tests/issue_57_g3_noise_floor.rs` | campagne du plancher de bruit (ignorée, `CLAYMORE_M11_CHECKPOINT`) + les gardes CI de la machinerie |
| `tools/m11/g5_bounds.py` | **dérivation** des bornes candidates depuis le rapport G3 (relative seulement ; puissance de deux supérieure **seulement tant qu'elle reste strictement inférieure à 1,0**, sinon l'enveloppe mesurée elle-même, sans marge ; statut par métrique, cf. §Q.5 bis) |

Le dump G2 reste **hors git** (quelques MiB d'activations ; les poids ne sont pas
dumps, le harnais les relit dans les shards épinglés). Le manifeste lie le dump à
la librarie : `index_sha256` / `config_sha256` du manifeste sont comparés aux
constantes `INDEX_SHA256` / `CONFIG_SHA256` du crate, et chaque fichier est
vérifié par empreinte — un dump et un manifeste non cohérents font échouer le test.

**Correction de plan** : la couche GDN « profonde » est **L38**, pas L39 — avec
`full_attention_interval = 4`, L39 est une couche `full_attention`. Le harnais
dérive les trois couches de `layer_types` épinglé (`early_gdn=L00`,
`full_attention=L03`, `deep_gdn=L38`) au lieu de les coder en dur.

### O.2 Frontière de comparaison G2, et ce qu'elle localise

La comparaison se fait à la frontière publique `CloverGraphBackend`, chaque étage
recevant **l'opérande enregistrée en amont** (pas la sortie Claymore de l'étage
précédent), donc une divergence est attribuable à cet étage seul :

`input_layer_norm` (`rms_norm(Input, layer_input)` vs `attention_norm_in`) →
bloc d'attention/GDN (`forward_gdn` / `forward_full_attention` vs
`attention_output`) → projection du routeur (`router_logits(router_input)` vs
`router_logits`) → bloc MoE (`forward_moe(router_input, plan_enregistré)` vs
`moe_output`, avec le plan de routage **reconstruit depuis les ids et poids
d'experts enregistrés par amont**). Trois passes : `preview`, `prefill`,
`continuation`. Les sous-étages internes au GDN restent couverts par l'échelle
primitives du côté tensor (`issue_57_gdn_stage_harness`, couche 0) : la granularité
sous-étage n'est pas exposée publiquement, et l'exposer n'est pas G2.

`router_input` est la résiduelle normalisée telle qu'amont la donne au routeur,
capturée au module ; le harnais **affirme** qu'elle est bit à bit identique à la
capture `post_attention_norm` du même étage (`left.to_bits() == right.to_bits()`,
les neuf cases couche × passe vérifiées sur le dump authentique). Rien n'est
reconstruit ici : si les deux captures divergeaient, l'attribution par étage
serait déclarée nulle et le test le dirait, au lieu de comparer un étage contre
l'opérande d'un autre.

Bornées utilisées par le harnais : **les valeurs déjà épinglées**, sans
assouplissement — `REL_L2_BOUND = 1.0` (déjà épinglé au rejeu), espacement
primitif BF16 `2⁻⁷`, absolus FP32 `1e-6` (portes) et `2e-6` (état récurrent).
Le test G2 n'affirme que la finitude partout **et** `rel_l2 ≤ 1.0` sur les deux
couches mesurées saines (L00, L03) ; la couche GDN profonde est **reportée sans
assertion**, parce que le rejeu §C3 a déjà mesuré son `relL2` au-delà de 1.0 et
qu'en faire un échec serait une nouvelle tolérance décrétée par un test. Les
critères pass/fail viennent de G5 (`tools/m11/g5_bounds.py`), donc de G6
(approbation écrite de l'architecte) — pas de ce fichier.

### O.3 Ce qui tourne maintenant en CI (hors checkpoint)

`cargo test -p claymore-model-clover --test issue_57_g2_real_dims --test
issue_57_g3_noise_floor --locked` → **exit 0** : `g2_metric_machinery_localises_a_single_divergence`
(1 passed, 1 ignored), `g3_metric_helpers_are_vacuity_resistant`,
`g3_ulp_helper_is_one_bit_and_decision_relevant`,
`g3_prompt_fixture_is_fixed_and_in_vocabulary`,
`g3_sequential_order_reproduces_the_production_router_projection` (4 passed, 1 ignored).

Ces tests ne sont pas des formalités : ils vérifient que la machinerie **localise**
une divergence (un écart de huit espacements BF16 est compté et pointé à son index,
un écart d'un seul espacement ne l'est pas — la borne est inclusive), qu'un ordre
de réduction séquentiel **reproduit bit à bit** le noyau de production
(`project_router_logits_cpu`), que l'-helper ±1 ULP déplace **réellement** la
décision du routeur sur une ligne presque ex æquo, et que le fixture de prompts
n'a pas dérivé (empreintes recalculées).

### O.4 Mesure préliminaire : l'ordre de réduction n'est pas un bruit uniforme

`g3_sequential_order_reproduces_the_production_router_projection` (journal
`/tmp/g3-order-measure.txt`, même commande que ci-dessus avec `--nocapture`) :

| Jeu de données | ordre | logits modifiés | pire écart relatif |
|---|---|---|---|
| `well_conditioned` (3×1024×32, bornes ≤ 1) | `blocked_64` | 0/96 | 0,000e0 |
| `well_conditioned` | `blocked_256` | 0/96 | 0,000e0 |
| `well_conditioned` | `pairwise` | 0/96 | 0,000e0 |
| `well_conditioned` | `reverse` | 0/96 | 0,000e0 |
| `absorption_stress` (termes ±2048 dans des blocs distincts + 2⁻³⁰ absorbables) | `blocked_64` | 32/32 | 1,250e-1 |
| `absorption_stress` | `blocked_256` | 32/32 | 5,000e-1 |
| `absorption_stress` | `pairwise` | 32/32 | 1,000e0 |
| `absorption_stress` | `reverse` | 32/32 | 1,000e0 |

Lecture : sur des lignes **bien conditionnées**, changer l'ordre d'accumulation FP32
ne change **pas un seul** logit de routeur arrondi en BF16 — l'ordre n'y est pas un
source de bruit mesurable, et l'écart reste sous la borne primitive `2⁻⁷`. Sur des
lignes où les termes **s'absorbent** en FP32 (grande amplitude positive et
négative dans des blocs distincts, termes résiduels sous l'ULP de la somme), le
même changement d'ordre change **tous** les logits, avec un écart relatif jusqu'à
l'ordre de la référence elle-même. Le plancher de bruit de G3 dépend donc du
**conditionnement des lignes du routeur réel** : c'est une mesure à faire sur le
checkpoint (les lignes du routeur réel y sont soumises), pas une hypothèse à
posteriori. Le test ne borne **pas** le jeu `absorption_stress` — l'affirmer sous
`2⁻⁷` serait faux, et le dire est plus utile qu'un chiffre.

### O.5 Ce qui reste à exécuter (hors de cet environnement)

1. **G2** : ~~exécuter~~ **exécuté ici** (CPU, `cuda_used=False`) — dump
   authentique régénéré puis rejoué, 36 étages comparés : voir **§P**. Ce qui
   reste délégué est la reproduction sur une autre machine (empreintes du dump en
   §P.4), pas la mesure.
2. **G3** : campagne 8 prompts × 9 variantes (1 baseline, 4 perturbations ±1 ULP
   des logits du routeur, 4 ordres de réduction) → rapport JSON
   (`CLAYMORE_M11_G3_OUT`) contenant le plancher par métrique et l'enveloppe.
3. **G4** : confrontement de la divergence naturelle §C3/§N.3 **contre** cette
   enveloppe. Si un `ssm_state` dépasse l'enveloppe, la cause est à chercher,
   **jamais** à rattraper en remontant une borne.
4. **G5** : `g5_bounds.py --report <rapport G3>` (les propositions sont
   `proposed_unapproved` ; le tool sort en erreur si une métrique atteint 1,0).
5. **G6** : demande d'approbation écrite sur #57. Tant que G6 n'existe pas,
   aucune des bornes dérivées n'est consommable par un test, et #57 reste ouvert.

### O.6 Limites de cette section

- Le dump G2, le checkpoint et le rapport G3 ne sont pas comités : seuls le
  manifeste de contrat, les empreintes, les outils et le jeu de prompts le sont.
  La reproductibilité est assurée par les empreintes, pas par le stockage des
  artéfacts lourds.
- Les variantes G3 ne re-derivent **que** la décision de routage (logits puis
  `CloverMoeRouter::route`) et la redonnent au `forward_moe` de production : ni
  les normes, ni l'attention/GDN, ni l'arithmétique des experts, ni les caches ne
  sont réimplémentés. Une variante d'ordre appliquée aux réductions internes de
  l'attention ou de la convolution n'est **pas** couverte ici (aucune frontière
  publique ne les expose) et reste à ouvrir comme décision distincte.
- La métrique top-1/top-10 terminale est lue sur `lm_head(final_norm(hidden))`
  après la passe causale, ce qui la rend indépendante de la longueur du bloc ; la
  passe `preview` seule ne l'aurait pas couverte au-delà de 32 jetons.

## P. Exécution G2 à dimensions réelles (2026-11-30, CPU, zéro VRAM)

Note de datation : cette section est rédigée le 2026-11-30 ; l'instrumentation
qu'elle consomme (§O) a été commitée le 2026-11-29 (`742a61e`, `1ddca7e`).

### P.1 Ce qui a tourné, et sur quoi

```console
python3 tools/m11/gen_issue57_stage_reference.py \
  --checkpoint /home/sjteb/models/Clover-35B-A3B-Preview-4b0402b \
  --reference docs/audits/fixtures/m114-upstream-reference.json \
  --out /tmp/g2-reference.json \
  --g2-out /tmp/g2-dump --g2-tokens 32 --threads 8 --noise-threads 1     # 2 m 02 s
CLAYMORE_M11_CHECKPOINT=… CLAYMORE_M11_G2_DIR=/tmp/g2-dump \
  cargo test -p claymore-model-clover --release --locked \
    --test issue_57_g2_real_dims -- --ignored --nocapture --test-threads 1
```

**`G2_EXIT=0`**, `compared 36 stage(s)`, aucune assertion déclenchée, finitude
partout (`non_finite=0` sur les 36 lignes). Le harnais a vérifié avant de
comparer que le dump provenait bien de la release épinglée (`config_sha256`,
`index_sha256`, `source_sha256` du manifeste égaux aux valeurs épinglées) et que
les rôles du manifeste concordent avec `layer_types`. Provenance enregistrée par
le manifeste : `reference_kind=authentic_upstream_cpu_replay`,
`source_revision=4b0402b65e523d0183a14c431955438714cb16ff`,
`torch 2.12.0+cu130`, `python 3.12.3`, `cuda_used=False`, `main_threads=8`,
`g2_tokens=32`, `g2_layers={early_gdn: 0, full_attention: 3, deep_gdn: 38}`.
La validation du fixture M11.4 est **auto-sautée** (le prompt de rejeu de 32
jetons n'est pas le prompt épinglé) : c'est le comportement prévu, pas une
tolérance.

### P.2 Mesure (préfill ; `values=65536` activations, `8192` logits ; hors-borne sur la borne déjà épinglée)

| étage | couche | hors-borne | `max_abs` | `max_rel` | `rms_rel` | `rel_l2` |
|---|---|---|---|---|---|---|
| `input_layer_norm` | L00 / L03 / L38 | **0 / 0 / 0** | 1,953e-3 | 7,692e-3 / 5,464e-3 / 7,812e-3 | ≤ 1,240e-4 | 3,469e-5 / 1,032e-5 / 6,269e-5 |
| `attention_block_causal` | L00 / L03 / L38 | 247 / **16627** / 888 | 4,883e-4 / 3,906e-3 / 1,953e-3 | 9,856e-1 / **2,103e2** / 5,016e0 | 6,389e-3 / **1,127e0** / 2,759e-2 | 2,659e-4 / 3,354e-3 / 7,025e-4 |
| `router_logits` | L00 / L03 / L38 | **1** / 0 / 0 | 3,125e-2 (L00) | 6,369e-3 (L00) | ≤ 7,037e-5 | 6,107e-5 / 0 / 0 |
| `moe_block` (plan enregistré) | L00 / L03 / L38 | 22 / 62 / 58 | ≤ 1,221e-4 | ≤ 1,000e0 | ≤ 4,320e-3 | ≤ 1,680e-4 |

Passe `continuation` (1 jeton ; `values=2048` / `256`) : `input_layer_norm`,
`router_logits` et `moe_block` sont **exactement identiques** (`max_abs=0,000e0`,
0 hors-borne) dans les trois couches ; seul le bloc d'attention diverge
(L00 4 hors-borne `rel_l2` 3,127e-4 ; L03 488 hors-borne `rel_l2` 3,565e-3 ;
L38 21 hors-borne `rel_l2` 7,931e-4). Passe `preview` : même profil
(L38 `attention_block_preview` 1003 hors-borne, `rel_l2` 8,341e-4, `max_rel`
2,355e1 ; routeur 0 hors-borne).

`worst rel_l2` agrégé par étage, toutes passes : `attention_block_preview` L03
**4,209e-3** ; `attention_block_causal` L03 **3,565e-3** ; `moe_block` L00
2,796e-4 ; `input_layer_norm` L03 2,253e-4 ; `router_logits` L03 6,570e-5.
19 des 36 cases sont à zéro élément hors-borne.

### P.3 Ce que la mesure établit

1. **Le premier étage divergent est le bloc d'attention/GDN dans les neuf cases
   couche × passe.** Jamais la norme d'entrée (0 hors-borne partout), jamais la
   projection du routeur (0 hors-borne dans 8 des 9 cases), jamais le bloc MoE
   lorsqu'il reçoit le plan de routage *enregistré*.
2. **Le `relL2` ne dépasse nulle part 4,209e-3** (borne épinglée affirmée sur
   L00/L03 : `REL_L2_BOUND = 1,0`, largement respectée ; L38 reportée sans
   assertion). Donc la croissance `relL2 > 1,0` de l'état récurrent mesurée en
   §C3/§N.3 n'est **pas** un effet d'un étage pris isolément : elle est
   l'accumulation sur la profondeur, pas une sortie d'étage décorrélée. C'est le
   résultat qui déplace G4 : la confrontation doit porter sur la *propagation
   d'état*, pas sur un étage.
3. **La divergence du bloc d'attention est concentrée sur les petits amplitudes
   et non sur la direction** : à L03 préfill, 25,4 % des éléments dépassent
   l'espacement primitif BF16 `2⁻⁷` et le `rms_rel` vaut 1,127, mais le `relL2`
   reste 3,354e-3. Le `max_rel` de 2,103e2 est porté par des références de
   très petite amplitude. C'est le profil attendu quand l'amont calcule l'attention en
   BF16 (`sdpa_kernel` épinglé) là où Claymore calcule en F32 — décision de
   dtype, pas d'ordre de réduction. **Elle reste à trancher explicitement**
   (§J.1 de la section G : aucune des deux n'est « la bonne », c'est un choix
   d'implémentation à assumer et à borner), et elle n'est pas réglable par une
   tolérance.
4. **Le seul élément de logit hors borne absolue (`1e-6`) est à L00 en préfill**
   (`max_abs` 3,125e-2, `max_rel` 6,369e-3, premier divergent index 300) : le
   rejeu §C3 avait mesuré la première divergence du routeur à L00 avec
   `max_rel` ≈ 4,2e-3. À dimensions réelles et 32 jetons, le signe est reproduit.
   Comme les 8 autres cases sont à `0,000e0` (projection bit-à-bit identique), la
   divergence vient de l'**opérande** (résiduelle issue du bloc divergent), pas
   de l'arithmétique de projection.
5. **Le bloc MoE, isolé par son plan de routage enregistré, est bit-à-bit
   identique sur la passe continuation** (les trois couches à `0,000e0`) et ne
   dépasse `2⁻⁷` que sur 22 à 62 éléments de 65536 en passe longue. L'arithmétique
   des experts n'est donc pas une source de divergence au sens de cette borne.

### P.4 Artefacts et reproductibilité (non comités, par conception)

- `/tmp/g2-dump` : **140 fichiers**, 16 713 760 octets. Empreinte agrégée
  (SHA-256 de la liste triée `fichier empreinte` des 140 entrées du manifeste) :
  `a51d91c481c393d962774314547ca9c1989b2c3da237950679b4d49a3f51a076`.
- `/tmp/g2-dump/manifest.json` : `73418c1e86ad9a65b409d407dba50e728e62f1cc391a7cfb581c72f1cb1bb079`.
- `/tmp/g2-reference.json` (référence M11.4 régénérée dans le même run, hors
  fixture comité) : `b81c13bcc36e8220a096cbb9250458ab0cd581dacda7d2310f4ed02c23a7e876`.
- La reproduction sur une autre machine se juge sur l'empreinte agrégée du dump,
  pas sur le `relL2` (qui dépend du CPU) ; une divergence d'empreinte est une
  anomalie à signaler, pas à accommoder.

### P.5 Corrections du harnais apportées à l'exécution

Elles sont dans `742a61e`+le correctif de cette passe ; aucune ne touche une
production, une borne, ni une assertion de fond :

1. L'assertion de concordance rôle / type de couche comparait deux vocabulaires
   différents (`early_gdn` contre `linear_attention`) et échouait sur le dump
   authentique. Correction : `early_gdn`/`deep_gdn` → `linear_attention`,
   `full_attention` → `full_attention`, et refus explicite de tout autre rôle.
2. Contrat de noms entre le dump et le harnais : le manifeste porte
   `stage_names` (clé du captureur → nom de fichier, p. ex. `post_norm` →
   `post_attention_norm`). Le harnais demandait les clés du captureur. Il
   demanderait encore une clé absente, la case serait **silencieusement sautée** ;
   l'assertion `expected at least six compared stages, got 0` a joué ce rôle et a
   fait échouer le run au lieu de laisser croire à un résultat. Le nom enregistré
   `attention_norm_in` est en plus passé dans `G2_STAGES` (l'opérande exacte que
   l'amont donne au module d'attention/GDN, capturé par pré-hook).
3. Opérande du routeur et du MoE : d'abord reconstruite
   (`layer_input + attention_output → post_attention_norm`), puis abandonnée dès
   qu'il est apparu que le dump **enregistre deux fois le même tensor**
   (`router_input` et `post_attention_norm`, bit à bit identiques dans les neuf
   cases). L'opérande est donc l'opérande enregistrée, et l'égalité des deux
   captures est affirmée par le test (§O.2).

### P.6 Limites de cette section

- Une seule longueur de prompt (32 jetons = `block_size`) et trois couches ; la
  granularité sous-étage du GDN reste du côté tensor (`issue_57_gdn_stage_harness`,
  couche 0) et n'est pas couverte ici.
- La conclusion 3 (dtype du noyau d'attention) est une **inférence** à partir du
  profil de divergence (petites amplitudes, direction conservée) et du fait épinglé
  que l'amont tourne en `SDPBackend.BF16` ; elle n'est pas prouvée par ce run, qui
  ne peut pas distinguer dtype et autre cause à cette frontière. La distinguer
  demande une exécution amont avec le noyau d'attention forcé en F32 — à ordonner
  par l'architecte, pas à improviser.
- `router_input` et `post_attention_norm` étant identiques, la norme post-attention
  n'est **pas** mesurée comme étage autonome par ce harnais : elle n'a pas de
  frontière publique distincte. Son comportement est couvert en aval (routeur et
  MoE bit-à-bit identiques quand on lui donne l'opérande enregistrée).

### P.7 Épreuve du chemin G3 → G5 sur le checkpoint, et le défaut qu'elle a révélé

La chaîne a été exécutée sur un sous-ensemble (épreuve de chemin, **pas** la
campagne) :

```console
CLAYMORE_M11_CHECKPOINT=… CLAYMORE_M11_G3_MAX_PROMPTS=2 \
CLAYMORE_M11_G3_VARIANTS=baseline,router_order_pairwise \
CLAYMORE_M11_G3_OUT=/tmp/g3-smoke.json cargo test -p claymore-model-clover \
  --release --locked --test issue_57_g3_noise_floor -- --ignored --nocapture --test-threads 1
```

`G3_EXIT=0` (2 m 49 s, 2 prompts de 4 et 8 jetons × 2 variantes, donc 4 pré-remplades
complètes du checkpoint). Chaque case : `first_flip_layer=None`,
`order_only_flips=0`, `mean_jaccard=1.000000`, `min_jaccard=1.000000`,
`top1_agreement=1.000000`, `top10_overlap=10.0000`, `max_state_rel_l2=0.000e0` —
sur ces lignes courtes, changer l'ordre de réduction du routeur ne change **ni** la
décision de routage **ni** l'état, donc l'enveloppe est à zéro partout.

`g5_bounds.py` sur ce rapport produisait `2^-126` comme borne candidate pour chaque
métrique à envelope nulle. C'est un **défaut de l'outil**, pas une mesure : une
enveloppe exactement nulle n'est pas une tolérance, c'est une absence de mesure ;
l'arrondir vers le haut revient à proposer « identique bit à bit » comme borne, ce
que la campagne n'a jamais établi. L'outil escalade donc aussi l'enveloppe vide
(`candidate_bound: null`, `notation: "none"`, raison explicite), sort en **5** dans
ce cas — y compris sous `--check`, pour qu'un fichier qui n'escalade que ne puisse
pas passer pour une dérivation consommable.

Auto-validation de la correction (rapport **synthétique jetable**, hors
checkpoint, non comité, présenté comme tel) :

| cas | sortie | bornes candidates | escalades |
|---|---|---|---|
| campagne entièrement mesurée (0,0031 / 0,0019 / 0,062 / 0,0009) | **0** | `2^-8`, `2^-9`, `2^-9`, `2^-4`, `2^-10` | aucune |
| une métrique à envelope nulle | **5** | les quatre autres, inchangées | `terminal_top1_disagreement` |
| une métrique à 1,4 | **5** | les autres, inchangées | `max_state_rel_l2` (règle ≥ 1,0) |

Le rapport d'épreuve (`/tmp/g3-smoke.json`, sha256 `c134eba939e144193454f98800e3a1663490ae161a2c51747f4124f1596581e2`) n'est pas
comité : il prouve le chemin, il ne fonde aucune borne. La campagne complète
(8 prompts × 9 variantes) reste le livrable de G3, donc de G4 et G5.

## Q. Exécution G3 complète, G4, attribution de la cause (2026-11-30, CPU, zéro VRAM)

Cette section consigne ce qui manquait à §P.7 : la campagne G3 complète, sa
confrontation G4, le défaut d'outil que cette confrontation a révélé, et
l'expérience d'attribution que §P.6 avait demandée « à ordonner, pas à improviser ».
Le dossier de décision qui en découle est `docs/audits/issue57-g6-decision-dossier-2026-11-30.md`.

### Q.1 G3 : la campagne complète est exécutée, le plancher n'est pas nul

```console
CLAYMORE_M11_CHECKPOINT=/home/sjteb/models/Clover-35B-A3B-Preview-4b0402b \
CLAYMORE_M11_G3_OUT=docs/audits/fixtures/issue57-g3-noise-floor-2026-11-30.json \
  cargo test -p claymore-model-clover --release --locked \
    --test issue_57_g3_noise_floor -- --ignored --nocapture --test-threads 1
```

`G3_EXIT=0`, **8 prompts (P0…P7 = 4, 8, 16, 31, 32, 33, 64, 128 jetons) × 9
variantes**, soit 72 forward complets du chemin CPU de production plus 8 runs de
référence, chacun vérifiant `config_sha256`, `index_sha256` et
`prompt_fixture_sha256` épinglés avant de mesurer. Les longueurs couvrent 1 à
8 blocs de `block_size`, ce qui était le point d'accumulation signalé.

| quantité | enveloppe mesurée |
|---|---|
| `expert_set_divergence` | 0,3466128316128314 |
| `terminal_top1_disagreement` | 0,5161290322580645 |
| `terminal_top10_disagreement` | 0,4375 |
| `max_state_rel_l2` | 0,7033198623450125 |

Par famille, ce que la campagne réfute :

| | ±1 ULP sur les logits du routeur (32 var.) | 4 ordres de réduction (32 var.) |
|---|---|---|
| couches où le premier flip est observé | **L00**, L01–L04, L08, L09 | **L05**, L11, L12, L14, L19, L24 |
| Jaccard d'ensemble minimal moyen | 0,6534 | 0,9326 |
| accord top-1 terminal minimal | 0,4839 | 0,8203 |
| recouvrement top-10 minimal | 5,625 / 10 | 8,562 / 10 |
| `max_state_rel_l2` maximal | 0,7033 | 0,1251 |

1. L'hypothèse héritée de §N « zéro flip en couche 0 » ne vaut **que** pour le cas
   non perturbé : un seul ULP BF16 sur les logits du routeur flippe l'ensemble
   d'experts dès L00 et désaccorde jusqu'à 51,6 % du top-1 terminal.
2. L'hypothèse « changer l'ordre de réduction est exacte » est **réfutée** sur le
   checkpoint réel : flips dès L05 et `max_state_rel_l2` jusqu'à 0,1251. L'effet
   reste 5 à 6 fois plus faible que celui d'un ULP, donc l'ordre n'est pas la
   cause de la divergence naturelle, mais il n'est pas neutre.
3. L'enveloppe à zéro de §P.7 était donc un artefact d'échantillon court (2 prompts
   × 2 variantes), ce que la règle d'escalade de `g5_bounds.py` refusait déjà de
   transformer en borne.

Empreintes : rapport `docs/audits/fixtures/issue57-g3-noise-floor-2026-11-30.json`
(sha256 `f25fad819d2018340ad6ca456fba10a1c7bef06c440e92841f3bf789cb7c53ff`), journal
`docs/audits/logs/issue-57-g3-noise-floor-2026-11-30.txt`
(sha256 `f085511ee02aa11832bdb2013cf461ca9c477f118c5c6769366274dbff099174`), fixture
de prompts `docs/audits/fixtures/issue57-g3-prompts.json`
(sha256 `12f2865c4def8920d048bc58897ca200dca1e8066a2bfb8c2ae6b506012accd8`).

### Q.1 bis Le second point d'injection admis par l'arbitrage, mesuré

L'arbitrage autorisait le ±1 ULP « à un point déterministe choisi à l'avance
(les logits du routeur L00 **/** l'entrée de L00) ». Le second point est
instrumenté (`Variant::LayerZeroInput`, famille `layer0_input_ulp_{up,down}_{s1,s2}`,
commit `383b3e9`) et sa campagne est exécutée, mêmes prompts, mêmes vérifications
de provenance :

```console
CLAYMORE_M11_CHECKPOINT=… CLAYMORE_M11_G3_VARIANTS=baseline,layer0_input_ulp_up_s1,layer0_input_ulp_down_s1,layer0_input_ulp_up_s2,layer0_input_ulp_down_s2 \
CLAYMORE_M11_G3_OUT=/tmp/g3-layer0-input.json \
  cargo test -p claymore-model-clover --release --locked \
    --test issue_57_g3_noise_floor -- --ignored --nocapture --test-threads 1
# G3_EXIT=0, 7632,25 s, 8 prompts × 4 variantes = 32 observations
```

| quantité | famille entrée de L00 (32 var.) |
|---|---|
| premier flip d'ensemble d'experts | **L00 pour 22 des 32 observations** (puis L01 ×4, L03 ×4, L04, L06) ; les 32 observent un flip |
| Jaccard d'ensemble minimal moyen | 0,6659 (min. par couche jusqu'à 0,3045) |
| accord top-1 terminal minimal | **0,2500** |
| recouvrement top-10 terminal minimal | **3,500 / 10** |
| `max_state_rel_l2` maximal | 0,6608 |

La fusion des deux rapports est faite par `tools/m11/g3_combine_reports.py`, qui
**recalcule** l'enveloppe à partir de toutes les observations et refuse toute
incohérence d'identité (checkpoint, index, fixture de prompts, configuration,
`gate`, `issue`, doublon de label de variante sur un même prompt) :

```console
python3 tools/m11/g3_combine_reports.py \
  --report docs/audits/fixtures/issue57-g3-noise-floor-2026-11-30.json \
  --report docs/audits/fixtures/issue57-g3-noise-floor-layer0-input-2026-11-30.json \
  --out  docs/audits/fixtures/issue57-g3-noise-floor-combined-2026-11-30.json
# merged 2 reports: 8 prompts, 96 variant observations, 12 labels
```

| enveloppe (`envelope.worst_deviation`) | routeur seul (72 obs.) | entrée L00 (32 obs.) | **fusion (96 obs.)** |
|---|---|---|---|
| `expert_set_divergence` | 0,34661 | 0,33404 | **0,34661** |
| `terminal_top1_disagreement` | 0,51613 | 0,75000 | **0,75000** |
| `terminal_top10_disagreement` | 0,43750 | 0,65000 | **0,65000** |
| `max_state_rel_l2` | 0,70332 | 0,66082 | **0,70332** |

La fusion est **montante** : elle ne peut qu'élargir le plancher, jamais le
réduire, et chaque nombre de la colonne de droite correspond à une observation
présente dans l'un des deux rapports. L'enveloppe de la campagne G3 retenue pour
G4 et G5 est donc celle de `issue57-g3-noise-floor-combined-2026-11-30.json`
(sha256 `998fb468712aaa172de21b3342088365959cc3cba3c5c33257e7b332bc38d7b0`).

Empreintes : rapport entrée-L00 (sha256 `da79081de9581f26af4c89f190da292606a7a2b181ad721bd79d5e5d9ae03f60`),
journal (sha256 `0d0cd0b41ad14a3528c2d1a260654bb25847dcf2941ce019ee505e4606cfc161`).

### Q.2 G4 : la divergence naturelle est dans l'enveloppe pour le routage, hors de l'enveloppe pour les états

```console
python3 tools/m11/g4_compare.py \
  --report docs/audits/fixtures/issue57-g3-noise-floor-combined-2026-11-30.json \
  --natural-log docs/audits/logs/issue-57-checkpoint-differential-2026-11-30.txt \
  --out docs/audits/fixtures/issue57-g4-natural-comparison-2026-11-30.json
# G4_EXIT=5 (des cas sortent de l'enveloppe) ; status=measured_pending_architect_approval
```

| métrique | naturel | contrôle (enveloppe fusion) | verdict |
|---|---|---|---|
| premier flip d'ensemble d'experts | L01 | L00 | dans l'enveloppe |
| accord top-1 terminal | 0,875 | 0,2500 | dans l'enveloppe |
| recouvrement top-10 terminal | 8,125 / 10 | 3,500 / 10 | dans l'enveloppe |
| `relL2` d'état par couche | 160 cas | — | **95 hors enveloppe** |

Répartition des 95 ruptures : `gdn_ssm_state` 37 (20 continuation, 17 préfill),
`gdn_conv_state` 26 (14 + 12), `kv_key` 16 (8 + 8), `kv_value` 16 (8 + 8). Pires
rapports `naturel / max_contrôle` : `ssm_state` L22 3,55× (1,3899 contre 0,3911),
préfill L18 3,23× (0,8428 contre 0,2612), L33 2,86×, L21 2,52×, L24 2,44×.

**Effet mesuré de l'élargissement du plancher (97 → 95 ruptures, et 0 cas
non comparable contre 2 sur le rapport routeur seul).** Quatre cas changent de
verdict, tous en **couche 0** :

| cas | naturel | `control_max` routeur seul | `control_max` fusion |
|---|---|---|---|
| `prefill/gdn_conv_state#L00` | 2,097e-39 | 0 (non comparable) | 2,49985e-3 |
| `continuation/gdn_conv_state#L00` | 2,486e-39 | 0 (non comparable) | 2,49985e-3 |
| `prefill/gdn_ssm_state#L00` | 9,159e-5 | 0 (**rupture**) | 4,36995e-3 |
| `continuation/gdn_ssm_state#L00` | 9,725e-5 | 0 (**rupture**) | 4,36995e-3 |

C'est le résultat le plus net de la section : la divergence d'état **dès la couche
0**, que la famille routeur ne pouvait pas contrôler (son point d'injection est
aval du routeur, donc `control_max = 0` en L00), est absorbée par un contrôle qui
injecte au point choisi à l'avance par l'arbitrage — l'entrée de L00. Deux
ruptures sur la couche 0 étaient donc un artefact du **choix du point
d'injection**, pas une divergence non expliquée ; le rapport routeur seul les
 signalait à tort.

**Application de la règle pré-déclarée.** L'arbitrage posait : si le `ssm_state`
dépasse 1,0 vers L21–L22 en naturel, le contrôle doit montrer le même phénomène à
profondeur comparable ; sinon la récurrence amplifie plus vite que le bruit
n'explique. Aucune des deux familles de contrôle ne le montre : `ssm_state` reste
sous 1,0 partout (max 0,70332 fusion) alors que le naturel dépasse 1,0 à **sept**
cas — continuation L21 (1,0837), L22 (1,3899), L24 (1,2121), L30 (1,0547), L33
(1,3527) ; préfill L24 (1,1526), L33 (1,0549) — alors que le contrôle maximal à ces
couches vaut 0,39 à 0,57. La condition n'est donc pas remplie par les contrôles à
base de **décision de routage** ; Q.3 établit que c'est le signal que la sonde
était mauvaise pour cette divergence, pas la preuve d'un défaut de la récurrence.

### Q.3 Attribution : l'expérience dtype demandée par §P.6, exécutée en diagnostic

Contraintes tenues : aucun kernel touché, aucune tolérance modifiée, `AttentionDType`
non modifié, aucune VRAM, aucune confiance accordée à une release amont tierce —
c'est **le release épinglé lui-même** qui est rejoué avec un champ de config
différent.

```console
python3 tools/m11/gen_m114_attention_dtype_reference.py \
  --checkpoint /home/sjteb/models/Clover-35B-A3B-Preview-4b0402b \
  --out /tmp/m114-upstream-f32-attention.json
# 9,34 s ; attention_backend_pinned=sdpa -> attention_backend_effective=f32 ; cuda_used=False

python3 tools/m11/g4_dtype_attribution.py \
  --natural-log docs/audits/logs/issue-57-checkpoint-differential-2026-11-30.txt \
  --upstream-sdpa docs/audits/fixtures/m114-upstream-reference.json \
  --upstream-f32 /tmp/m114-upstream-f32-attention.json \
  --g3-report docs/audits/fixtures/issue57-g3-noise-floor-combined-2026-11-30.json \
  --out docs/audits/fixtures/issue57-g4-dtype-attribution-2026-11-30.json
# ATTRIB_EXIT=0
```

L'amont expose déjà les deux branches dans le code épinglé (`attention_backend ==
"sdpa"` → SDPA en BF16 ; sinon scores en F32). Forcer l'autre branche ne change
**que** le noyau d'attention : mêmes poids, même prompt, même routeur, même
convolution, même récurrence, même ordre d'exécution. `dtype_ratio` =
`naturel / dtype_only` ; `< 1` signifie que le seul axe dtype produit **au moins**
l'écart naturel à cette couche.

| état (passe continuation) | max `naturel` | max `dtype_only` | `dtype_ratio` médian | couches couvertes |
|---|---|---|---|---|
| `gdn_ssm_state` | 1,3899 | **2,6707** | 2,17 | 2 / 30 |
| `gdn_conv_state` | 0,8055 | 0,5839 | 1,66 | 2 / 30 |
| `kv_key` | 0,9638 | 0,7240 | 1,63 | 0 / 10 |
| `kv_value` | 0,9411 | 1,3710 | 0,90 | 7 / 10 |

Détail `gdn_ssm_state`, là où la règle pré-déclarée se joue (`naturel / dtype_only / ratio` ; le contrôle de routage, fusion des deux familles, est donné en regard) :

| couche | naturel | `dtype_only` | ratio | contrôle G3 max |
|---|---|---|---|---|
| L18 préfill | 0,8428 | 0,2753 | 3,06 | 0,2612 |
| L21 continuation | 1,0837 | 0,3449 | 3,14 | 0,4294 |
| **L22 continuation** | **1,3899** | **1,3413** | **1,04** | 0,3911 |
| L24 continuation | 1,2121 | 0,7526 | 1,61 | 0,4973 |
| L24 préfill | 1,1526 | 0,6661 | 1,73 | 0,4973 |
| L30 continuation | 1,0547 | 0,5833 | 1,81 | 0,5703 |
| **L33 continuation** | 1,3527 | **2,6707** | **0,51** | 0,4722 |
| L33 préfill | 1,0549 | 1,4417 | 0,73 | 0,4722 |
| L38 préfill | 0,5895 | 0,6682 | 0,88 | 0,4634 |

Les deux conclusions, toutes deux nécessaires :

1. **Le phénomène `> 1.0` n'est pas imputable à la récurrence GDN de Claymore.**
   Le seul changement de dtype du noyau d'attention amont, à poids, prompt,
   routeur, convolution et récurrence par ailleurs identiques, fait dépasser 1,0 au
   `ssm_state` **aux couches que la règle nommait** : L22 continuation à
   **1,3413** pour un naturel de 1,3899 (rapport 1,04 — le dtype seul rend compte
   de **96,5 %** de l'amplitude à cette couche) et L33 à 2,6707, soit **deux fois
   plus** que le naturel. Aucun contrôle à base de décision de routage n'atteint
   ces valeurs (0,39 à 0,57 aux mêmes couches). La condition pré-déclarée est donc
   remplie **par la bonne sonde** : la croissance `> 1.0` est une propagation
   descendante depuis l'attention, pas une instabilité de la récurrence. C'est le
   point qui autorise à reprendre la séquence M11.5 → M11.7 côté kernels de
   récurrence sans imputer aux kernels une amplification qui ne vient pas d'eux.
2. **Le dtype n'épuise pas l'écart, et ne l'explique pas partout.** Ratio médian
   2,17 (continuation) / 2,44 (préfill) ; 2 couches sur 30 couvertes en
   continuation, 3 sur 30 en préfill ; `kv_key` **jamais** couvert (0/10) et
   `gdn_conv_state` presque jamais (0/30 préfill). Surtout, en **L00–L02 les deux
   branches amont concordent bit à bit** (`dtype_only = 0,0000` exactement) alors
   que le naturel y vaut déjà 1e-4 (L00), 9e-4 à 5e-3 (L01) et 8e-3 à 1,15e-2
   (L02) : cette divergence-là ne peut **pas** venir de l'axe dtype. Verdict outillé
   `attributed_to_attention_dtype: false` (couverture des couches hors enveloppe
   non atteinte), `layers_reproduced_by_dtype_only: [33, 38]`. Le résiduel n'est
   **pas** attribué ; `max_dtype_ratio` atteint 20,93 (continuation) aux couches
   basses, signe que l'axe dtype est très inégalement utile selon la couche.

Réserves consignées : la branche FP32 de l'amont garde `probs @ v` en BF16, donc
`dtype_only` isole « SDPA BF16 fondu » contre « scores F32 en deux temps » et borne
l'axe dtype **par défaut** (direction conservative) ; les fixtures amont sont
échantillonnées à pas (`ssm_state` 1/16 384, `conv_state` 1/512, KV 1/64), d'où
30 couches comparées sur 40 pour les états ; le rapport compare deux paires
distinctes (Claymore↔amont-SDPA contre amont-FP32↔amont-SDPA), donc `dtype_ratio`
est un test de **couverture**, pas une décomposition additive ; et
`g4_dtype_attribution.py` n'est consommé par **aucun** test — c'est une
observation, pas une politique de comparaison, il ne peut donc pas élargir une
tolérance. La fixture amont F32 n'est volontairement **pas** commitée dans
`docs/audits/fixtures/` pour ne jamais pouvoir être confondue avec une référence
opposable ; son sha256 (`fc090ab54b880056cc1b5d0643674584ae8431d49fe9b16e38c8e273a31b727c`)
est consigné dans `inputs.upstream_f32.sha256` du rapport.

Empreintes : `docs/audits/fixtures/issue57-g4-natural-comparison-2026-11-30.json`
(sha256 `59fbc51074f9e56be98dbe9425d79056a6144444003fb246f5052033bf3357ee`),
`docs/audits/fixtures/issue57-g4-dtype-attribution-2026-11-30.json`
(sha256 `663a8c405823358f0682c739f1a4fc592ee9e4e1780889f8e62afb41f017be59`).

### Q.4 Défaut de `g4_compare.py`, trouvé par la campagne et corrigé (TDD)

**Le défaut.** La confrontation a classé `outside_envelope` un cas dont le `relL2`
naturel valait `2,096744e-39` contre une enveloppe de contrôle nulle. Un `relL2`
inférieur au plus petit normal positif F32 (`1,1754943508222875e-38`) ne peut pas
être produit par deux vecteurs d'état qui diffèrent sur un élément représentable :
c'est le résidu dénormal de quelques éléments échantillonnés d'une paire par
ailleurs bit à bit identique. Le rendre comme une rupture structurelle est
précisément l'erreur « bruit présenté comme défaut » que le contrat de #57 interdit.
Le même chemin classait `inside_envelope` la paire `0,0` contre `0,0`, ce qui
affirmait une conformité que le cas n'établissait pas.

**Épreuve rouge** (branche de décision retirée d'une copie de l'outil, tests
inchangés) :

```console
FAILED tools/m11/test_g4_compare.py::test_bit_identical_pair_at_underflow_is_not_a_structural_breach
  assert 'outside_envelope' == 'not_comparable'
FAILED tools/m11/test_g4_compare.py::test_zero_versus_zero_is_not_comparable
  assert 'inside_envelope' == 'not_comparable'
2 failed, 5 passed
```

**Vert** : `7 passed in 0,01s`, puis `18 passed` pour l'ensemble
`test_g4_compare.py + test_g5_bounds.py + test_g4_dtype_attribution.py`, et
`28 passed` avec `test_g3_combine_reports.py`.

**Le correctif.** `verdict_per_layer_state` renvoie `not_comparable` quand les deux
termes sont sous le normal F32, et **aucune** autre règle n'est relâchée : un écart
réel contre une enveloppe nulle reste une rupture
(`test_zero_control_with_a_real_gap_still_is_a_breach`), et le nombre de cas exclus
est **affiché** (`not_comparable=2`) pour que l'exclusion reste lisible. Le seuil
est une constante de format, ~31 ordres sous toute mesure réelle — il ne peut pas
absorber une divergence. Effet là où le défaut s'était manifesté (rapport famille
routeur, où `control_max` vaut exactement 0 en couche 0) : **99 → 97** ruptures,
les deux cas retirés étant ceux signalés `max_abs=0` par le journal amont, tous
deux rendus comme `not_comparable=2` dans le résumé. Sur le rapport fusionné
(Q.1 bis), `control_max` n'est plus nul en aucun point et **aucun** cas n'est
non comparable : le verdict `not_comparable` est le chemin qui protégeait la
lecture tant que le plancher était incomplet, et les deux cas en cause sont
devenus `inside_envelope` contre un contrôle mesuré (Q.2).

### Q.5 Ce que G4/Q.3 imposent à G5, et ce qui reste ouvert

```console
python3 tools/m11/g5_bounds.py \
  --report docs/audits/fixtures/issue57-g3-noise-floor-combined-2026-11-30.json \
  --out docs/audits/fixtures/issue57-g5-bounds-combined-2026-11-30.json          # exit 0
python3 tools/m11/g5_bounds.py --report … --out … --check                          # exit 0
```

`status: proposed_unapproved`, `escalations: {}` :

| métrique | enveloppe (fusion) | borne candidate |
|---|---|---|
| `expert_set_divergence` | 0,346613 | **2⁻¹** |
| `terminal_top1_disagreement` | 0,750000 | **2⁻⁰** |
| `terminal_top10_disagreement` | 0,650000 | **2⁻⁰** |
| `max_state_rel_l2` | 0,703320 | **2⁻⁰** |
| `per_layer_state_rel_l2` | 0,703320 (P0, `router_logits_ulp_up_s2`, L26, `ssm`) | **2⁻⁰** |
| `routing_layer_disagreement` | 0,695482 (P0, `layer0_input_ulp_down_s1`) | **2⁻⁰** |

Dérivées de la seule campagne G3, arrondies vers la puissance de deux supérieure,
aucune enveloppe nulle, aucune métrique à 1,0 (donc aucune escalade), primitives
`2⁻⁷`, `1e-6`, `2e-6`, `relL2 ≤ 1.0` **inchangées**. Le fait que cinq bornes
vaillent 1,0 vient de l'arrondi d'une enveloppe mesurée, pas d'une mesure à 1,0.
La dérivée antérieure sur le rapport routeur seul
(`issue57-g5-bounds-2026-11-30.json`, sha256 `166ced43…`) est conservée pour
traçabilité mais **n'est pas la demande d'approbation** : sa version fusionnée
l'encadre partout, et c'est `issue57-g5-bounds-combined-2026-11-30.json`
(sha256 `dbbbd5f7776ae33c4e31053e44281cca7cc8978f65f59a57f3b5f6304aead445`) qui
fonde le dossier G6.

### Q.5 bis — décision G6 du 2026-11-30 : règle d'arrondi corrigée et statuts

L'architecte a statué ([`#57` commentaire `7278141224`](https://github.com/zenhit777/Claymore/issues/57#issuecomment-7278141224)) :
la règle « arrondir à la puissance de deux supérieure » est **défectueuse** sur des
métriques qui sont des proportions bornées par 1 — elle transforme 0,75, 0,65 et
0,70 en 1,0, et une borne à 1,0 est vide. Les cinq bornes à **2⁻⁰** du tableau
ci-dessus venaient de là, pas de la mesure. Le tableau de §Q.5 reste le témoignage
de la dérivation telle qu'elle a été soumise à l'époque ; il n'est plus la règle.

Nouvelle règle, implémentée dans `tools/m11/g5_bounds.py` avec son test
(`test_g5_bounds.py`, cas du plafond à 1,0) : **arrondir à la puissance de deux
supérieure uniquement si le résultat reste strictement inférieur à 1,0, sinon
conserver l'enveloppe mesurée, sans marge.**

La dérivée régénérée sous cette règle (déterministe, `--check` à 0) donne :

| métrique | enveloppe (fusion) | borne | statut |
|---|---|---|---|
| `expert_set_divergence` | 0,346613 | **0,5** (2⁻¹) | `approved_architect_2026-11-30` |
| `terminal_top1_disagreement` | 0,750000 | **0,75** (enveloppe) | `approved_architect_2026-11-30` |
| `terminal_top10_disagreement` | 0,650000 | **0,65** (enveloppe) | `approved_architect_2026-11-30` |
| `routing_layer_disagreement` | 0,695482 | **0,6954822954822955** (enveloppe) | `approved_architect_2026-11-30` |
| `max_state_rel_l2` | 0,703320 | 0,703320 (enveloppe) | `proposed_unapproved` |
| `per_layer_state_rel_l2` | 0,703320 | 0,703320 (enveloppe) | `proposed_unapproved` |

Le fichier porte désormais `status: partially_approved_architect_2026-11-30`, un
bloc `architect_decision` (date, référence, portée) et un `status` par métrique.
**Empreinte du fichier courant : `e7af92801f72ba1edb1d55fdc86db483722b72aba56c27f021df61fdac9e228a`**
(lignée : `dbbbd5f7…`, dérivation sous la règle abrogée ; `f6943a3a…`, enregistrement
sous la règle corrigée avant l'erratum ; `e7af9280…`, après l'erratum ci-dessous).

**Point signalé, tranché par l'architecte (erratum du 2026-11-30,
[`#57` commentaire `7284920880`](https://github.com/zenhit777/Claymore/issues/57#issuecomment-7284920880))** :
le tableau de la décision écrivait `routing_layer_disagreement` comme l'enveloppe
mesurée tronquée à six décimales (valeur machine complète
`0.6954822954822955`). La troncature était une **troncature d'affichage**, sans
valeur normative ; la valeur normative est **la valeur machine exacte de
l'enveloppe dans le rapport G3 fusionné commité, comparée en double précision
avec `≤`**. Le champ `approved_bound_as_written`, qui conservait le littéral en
attente, a donc été retiré de l'outil et du JSON régénéré ; l'`approval_note` du
fichier porte la référence de l'erratum. Les affichages décimaux des tableaux de
ce dossier et du dossier G6 restent indicatifs.

Règle de précédence désormais permanente, rappelée ici car c'est elle qui régit
ce fichier : la valeur machine du rapport commité l'emporte sur tout nombre écrit
dans un commentaire ou un dossier ; un arrondi d'affichage ne peut jamais abaisser
une borne ; **une borne `< enveloppe` est une erreur de dérivation** —
`g5_bounds.py` (écriture comme `--check`) la refuse désormais (code de sortie 6),
et `test_g5_bounds.py` le reproduit sur le cas exact
`0.695482 < 0.6954822954822955`, identiques à six décimales d'affichage près.

Les primitives `2⁻⁷`, `1e-6`, `2e-6` et `relL2 ≤ 1.0` restent inchangées, et
**aucun test ne consomme une borne** : vérifié, aucun code Rust ne lit le fichier de
bornes (seuls des commentaires de tests le mentionnent en prose). La ligne L3
« zéro flip en couche 0 » est retirée du contrat par la décision, elle n'est donc
pas réintroduite ici.

La réserve à ne pas perdre dans l'approbation : `max_state_rel_l2` et
`per_layer_state_rel_l2` dérivent du plancher de bruit, et Q.2 montre que la
divergence naturelle des états les franchit au-delà de la couche 18 (`ssm_state`
jusqu'à 1,3899 contre un contrôle à 0,3911). Elles sont valides pour la
sensibilité du décideur de routage, **insuffisantes** pour les états récurrents
profonds. Les quatre points ouverts (résiduel non attribué après retranchement de
l'axe dtype, absence de borne au-delà de la concordance d'entrée, couches ≥ 18 sans
borne opposable en naturel, et la décision `AttentionDType` qui seule permettrait de
mesurer le résiduel sans hypothèse) sont détaillés au §6 du dossier G6, qui est la
demande d'approbation écrite visée par G6.

## Q.6 G7.3 : localisation par sous-étages sur L01 et L02, opérandes authentiques (2026-11-30, CPU, zéro VRAM)

Q.2 et §Q.5 posaient la question sans la trancher : la divergence portée par
`gdn_ssm_state` à L01 (`5,098647e-3`) et L02 (`1,152942e-2`) est-elle **produite**
par les primitives GDN de Clover, ou **reçue** par elles ? Le fixture M11.4 ne
répondait pas : sa sérialisation ne déroulait `conv_mixed` et `per_token_stages`
que pour la couche 0 (`PER_TOKEN_FULL_LAYERS = (0,)`), donc L01/L02 n'avaient
aucune référence de sortie intermédiaire.

Le générateur épinglé a reçu une option additive `--per-token-layers` (aucune
valeur par défaut modifiée) pour dérouler ces deux références sur les couches
demandées, et le rejeu a été rejoué sur le prompt épinglé :

```console
/usr/bin/time -v env CUDA_VISIBLE_DEVICES="" python3 tools/m11/gen_issue57_stage_reference.py \
  --checkpoint /home/sjteb/models/Clover-35B-A3B-Preview-4b0402b \
  --reference docs/audits/fixtures/m114-upstream-reference.json \
  --out docs/audits/fixtures/issue57-g73-substage-reference-2026-11-30.json \
  --per-token-layers 1,2 --threads 8 --noise-threads 1                             # exit 0
```

1 min 37 s, `Maximum resident set size 17 638 940 KiB` = **16,86 GiB de RAM**,
`cuda_used=False` : la VRAM n'est jamais allouée, contrairement aux quatre tentatives
précédentes, toutes tuées par `SIGKILL` sous pression RAM (18 Go disponibles pour
16,8 Go de pic) et non par une limite de harnais.

`docs/audits/fixtures/issue57-g73-substage-reference-2026-11-30.json`
(4 866 760 o, sha256 `cf3b5944dbe31bf4f1246a85ed16498710eabca04fa1520f3732201daf65b6e8`)
porte pour L01 et L02 `in_proj_qkv`, `conv_mixed` (8192×4, motifs BF16), `in_proj_a`,
`in_proj_b`, quatre `per_token_stages` et les poids `conv1d.weight` / `A_log` /
`dt_bias` : chaque primitive reçoit exactement les opérandes que l'amont a consommées
et est comparée à la sortie que l'amont a produite.

`cargo test -p claymore-model-clover --test issue_57_gdn_causal_stage_isolation g73_substage_localization -- --nocapture` :

| sous-étage | couche | relL2 | écart maximal | critère épinglé | verdict |
|---|---|---|---|---|---|
| `causal_conv_silu` | L01 | 0,000e0 | 0 élément divergent / 32 768 | identique bit à bit | OK |
| portes → `exp(g)·état` | L01 | 8,415e-9 | `abs 2,328e-10`, `rel 5,189e-7` | `rel ≤ 2⁻⁷` | OK |
| `recurrent_commit` état | L01 | 8,712e-8 | `abs 3,725e-9` | `abs ≤ 2e-6` | OK |
| `recurrent_commit` lecture `y` | L01 | 2,649e-7 | `rel 1,063e-4` | `rel ≤ 2⁻⁷` | OK |
| `causal_conv_silu` | L02 | 0,000e0 | 0 élément divergent / 32 768 | identique bit à bit | OK |
| portes → `exp(g)·état` | L02 | 2,621e-8 | `abs 2,328e-10`, `rel 3,097e-7` | `rel ≤ 2⁻⁷` | OK |
| `recurrent_commit` état | L02 | 9,942e-8 | `abs 9,313e-10` | `abs ≤ 2e-6` | OK |
| `recurrent_commit` lecture `y` | L02 | 1,323e-7 | `rel 3,271e-5` | `rel ≤ 2⁻⁷` | OK |

**Conclusion.** Aucun sous-étage du bloc GDN de L01 ou L02 ne produit la divergence :
tous reproduisent l'amont dans les bornes épinglées, la convolution à l'identique bit
près. La divergence observée sur `gdn_ssm_state` est donc **reçue par le bloc GDN depuis
l'entrée de couche**, ce qui recoupe `dtype_only_rel_l2 = 0,0` exact sur L00–L02 (Q.2) et
le fait que la première couche divergente soit L00 : le GDN est mis en cause comme
amplificateur, pas comme source.

**Résultat négatif consigné.** Une première version de la mesure comparait la sortie de
`causal_conv_silu` à sa propre entrée `conv_mixed` et affichait `relL2 ≈ 9,04e-1` : ce
nombre ne comparait rien d'amont à du Clover et ne mesurait aucune divergence. Il a été
supprimé avant tout commit, et le test réécrit pour envoyer `in_proj_qkv` en entrée et
`conv_mixed` en référence. Aucun `relL2` de 0,9 ne doit donc être lu comme un écart.

**Complément — les cinq sous-étages de §4.3 (30 novembre 2026).** La condition de
l'architecte nomme cinq sous-étages : « norme d'entrée, projections, convolution, portes,
récurrence ». Le tableau ci-dessus ne couvrait que les trois derniers ; la norme d'entrée
et les projections sont le côté *entrée de bloc*, précisément là où la conclusion ci-dessus
place la divergence. Elles ont donc été mesurées à leur tour.

Le générateur a été étendu de deux clés (`layer_input`, `attention_norm_in`, en motifs
BF16 complets pour les couches de `--per-token-layers`), et le rejeu relancé avec la même
commande et le même point de sortie :

```console
1 min 05 s 54, Maximum resident set size 17 643 188 KiB = 16,83 GiB, exit 0, cuda_used=False
docs/audits/fixtures/issue57-g73-substage-reference-2026-11-30.json
  → 5 112 976 o, sha256 aaa11a7d0326953ea90e5ab3d07e955b116981590a89751ada36205bb31fa232
```

L'échelle de la norme (2048 valeurs) tient dans le JSON, mais pas les matrices de
projection (2048 et 8192 × 2048 : ~100 Mo d'hexadécimal, hors sujet dans un dépôt). Ces
deux sous-étages sont donc mesurés par le **code de production sur le dépôt épinglé** —
les appels `rms_norm_zero_centered` et `linear` exacts que `CloverCpuBackend` émet
(`crates/claymore-model-clover/src/weights.rs:176` et `:249`), alimentés par
l'opérande enregistré, comparés à la sortie enregistrée — dans un test `#[ignore]`, comme
G2 et G3 :

```console
CLAYMORE_M11_CHECKPOINT=/home/sjteb/models/Clover-35B-A3B-Preview-4b0402b \
  cargo test -p claymore-model-clover --test issue_57_gdn_causal_stage_isolation \
  g73_input_side_substages -- --nocapture --ignored                             # exit 0, 4,20 s
```

| sous-étage | couche | relL2 | divergents / éléments | écart maximal | critère épinglé | verdict |
|---|---|---|---|---|---|---|
| norme d'entrée | L01 | 4,105e-5 | 1 / 8 192 | `abs 3,906e-3`, `rel 5,917e-3` | `relL2 ≤ 1,0` | OK |
| projections `in_proj_qkv` | L01 | 3,384e-5 | 483 / 32 768 | `abs 7,812e-3`, `rel 3,000e0` | `relL2 ≤ 1,0` | OK |
| projections `in_proj_z` | L01 | 5,023e-6 | 5 / 16 384 | `abs 9,766e-4`, `rel 8,000e-3` | `relL2 ≤ 1,0` | OK |
| norme d'entrée | L02 | 1,021e-4 | 4 / 8 192 | `abs 7,812e-3`, `rel 6,098e-3` | `relL2 ≤ 1,0` | OK |
| projections `in_proj_qkv` | L02 | 8,487e-6 | 257 / 32 768 | `abs 1,953e-3`, `rel 2,038e-1` | `relL2 ≤ 1,0` | OK |
| projections `in_proj_z` | L02 | 5,338e-6 | 3 / 16 384 | `abs 9,766e-4`, `rel 6,024e-3` | `relL2 ≤ 1,0` | OK |

Le critère de ces deux lignes est `relL2 ≤ 1,0`, la borne **déjà épinglée** par le
différentiel d'étages à dimensions réelles de G2 (`issue_57_g2_real_dims.rs::REL_L2_BOUND`) :
aucun nombre nouveau. Le `rel ≤ 2⁻⁷` par élément des trois premiers sous-étages est le
contrat de primitives bit à bit dont les entrées sont les mêmes motifs de bits ; une
projection de production légitime n'accumule pas dans le même ordre que `F.linear` de
l'amont. C'est ce que disent les diagnostics : les dénominateurs des éléments divergents
de `in_proj_qkv` s'étendent sur `[0,0 ; 1,719]` à L01 et `[6,612e-38 ; 2,734e-1]` à L02 —
un `max_rel` de 3,0 sur un dénominateur dénormal, avec `relL2` à `3,4e-5` et un
`max_abs` de 7,8e-3, est un effet d'annulation sur sortie quasi nulle, pas un écart
d'amplitude. La norme d'entrée, elle, reste sous `2⁻⁷` **au sens par élément**
(`5,917e-3` et `6,098e-3` contre `7,813e-3`).

**Conclusion, cinq sous-étages.** Sur L01 et L02, à opérandes authentiques, **aucun** des
cinq sous-étages nommés par §4.3 — norme d'entrée, projections, convolution, portes,
récurrence — ne produit la divergence : la convolution est identique bit près, la norme
d'entrée ne diffère que d'un à quatre éléments par couche, et reste sous `2⁻⁷` par élément ;
les projections sont sous `relL2 = 3,4e-5` (leur plus haut observé), portes et récurrence
sous leurs bornes propres. La divergence portée par `gdn_ssm_state` est donc intégralement
**reçue en amont du bloc GDN** — résidu d'entrée, pas calcul du bloc. Le bloc GDN est
amplificateur, jamais source.

## R. G7.5 exécuté : union physique, décision commitée, rejeu SdpaBf16 (2026-12-01, CPU, zéro VRAM)

**Décision appliquée :** celle de l'architecte du 2026-12-01 (`#issuecomment-7297401994`),
option A, intégrale et sans réinterprétation. Aucune borne n'est modifiée, aucune métrique
requalifiée, aucune tolérance primitive touchée, aucun GPU utilisé.

**Constat de gate : G7.5 non satisfait — 16 cas hors borne en `SdpaBf16` et 12 en `F32`.**
Ces nombres sont des constats de comparaison ; ils n'entraînent ni relèvement de borne,
ni requalification de métrique, ni changement de statut.

### R.1 Union régénérée sur les seules paires physiquement pertinentes

`tools/m11/g7_union_envelope.py` gagne `physical_union(artifact, layer_types)` et un argument
CLI `--config` obligatoire : les couches conservées viennent de `layer_types` de
`docs/audits/fixtures/clover-config.json`, jamais d'indices écrits en dur. La restriction
supprime les 80 paires fantômes (`upstream_fp32: null`), ne modifie aucune valeur conservée,
refuse une paire physique sans mesure amont, et consigne la provenance
(`provenance.superseded_union.sha256 = 95b507e7a705664362999c44b277b1de9bcb035af968118e31d9ef0ac8b90e98`,
vérifiée : l'union 40×4 continue de se re-dériver octet pour octet des entrées commitées).

| invariant | contenu | verdict |
|---|---|---|
| I1 | 30 `linear_attention` pour `gdn_conv_state`/`gdn_ssm_state`, 10 `full_attention` pour `kv_key`/`kv_value`, depuis `clover-config.json` | acquis |
| I2 | `envelope_union`/`g3`/`upstream_fp32`/`source` identiques à l'union `95b507e7…` pour toute paire conservée | acquis |
| I3 | aucune paire conservée avec `upstream_fp32: null` | acquis |
| I4 | candidats 0.5839099185610239 (L28) / 0.7240191247557651 (L35) ; escalades 2.6707336646182718 (L33) / 1.3709930183681083 (L35) | inchangés |
| I5 | `coverage` 30/30/10/10 ; empreinte d'origine consignée | acquis |

Nouvelle empreinte de la fixture régénérée :
`b84e13626ff7d13db2e3ab32e41c06919443a292f21c8658faf6d7c4062848cd`
(`g7_union_envelope.py --check` : re-dérivation conforme, sortie 6 pour les deux escalades).

### R.2 Fichier de décision G7.5

`docs/audits/fixtures/issue57-g7-5-architect-decision-2026-12-01.json`, reprisant verbatim
les quatre décisions du commentaire architectural, avec `source_union_sha256` neuf.
`validate_approval` passe sur l'union régénérée ; il refuse l'ancienne empreinte
(`95b507e7…`) et refuse `gdn_conv_state`/`kv_key` abaissés d'un cheveu sous l'enveloppe.

### R.3 Rejeu naturel `SdpaBf16` — mesure de gate

Test ignoré `natural_routing_matches_upstream_with_attention_sdpa_bf16`
(`crates/claymore-model-clover/tests/m11_4_upstream_differential.rs`) : même checkpoint
authentique, même prompt épinglé, routage naturel (aucun routage injecté), le dtype
d'attention est sélectionné **dans le test uniquement** via
`CloverCpuBackendOptions.attention_dtype` (`CloverAttentionDtype`, défaut `F32` ; aucun
chemin de production ne le modifie). Journal commité
`docs/audits/logs/issue-57-checkpoint-differential-sdpa-bf16-2026-12-01.txt`,
sha256 `6ee5a1c33ed6995e583f62fe79dd93987a6ddc44e1d5f92e363489613c1545ea`, couverture
30/30/10/10 sur les deux passes, ligne de provenance `attention_dtype=sdpa_bf16`.

**Résultat de la comparaison (`g7_state_compare.py`, fixture
`issue57-g7-5-natural-comparison-sdpa-bf16-2026-12-01.json`) : 16 cas
`outside_approved_bound`** — 4 de plus que le F32.

| métrique | passe | couches hors borne (valeur) | borne | max |
|---|---|---|---|---|
| `gdn_conv_state` | prefill | L24 (0,8526389) · L26 (0,6801857) · L30 (0,8033311) · L33 (0,6379364) | 0,5839099 | 0,8526389 |
| `gdn_conv_state` | continuation | L25 (0,5942056) · L28 (0,6130836) · L30 (0,6679836) · L33 (0,5985949) | 0,5839099 | 0,6679836 |
| `kv_key` | prefill | L27 (0,9475811) · L31 (0,8002063) · L35 (0,8377646) · L39 (0,8347500) | 0,7240191 | 0,9475811 |
| `kv_key` | continuation | L27 (0,9475811) · L31 (0,8002063) · L35 (0,8377646) · L39 (0,8347500) | 0,7240191 | 0,9475811 |

Métriques escaladées, informatif : `gdn_ssm_state` max 5,154995 (continuation L22) —
au-dessus de l'enveloppe union 2,6707, ce qui est une observation diagnostique, jamais
un gate ; `kv_value` max 1,150179 (continuation L23), sous son enveloppe 1,3710.
Profondeur des flips d'ensemble identique au F32 (preview L06, prefill L01,
continuation L03). Ces mesures ne permettent pas d'attribuer les déplacements de couches
hors borne à la sensibilité du dtype. Le plancher G3 n'est pas considéré comme adapté à
l'évaluation des états profonds. Leur interprétation et leur traitement relèvent des
constats et dispositions de la décision G7.5b, puis du protocole G8 ; aucune conclusion
causale supplémentaire n'est tirée ici.

### R.3 bis Comparaison informative de chaque valeur naturelle à l'**enveloppe par couche** de l'union (jamais un gate)

Exigence du §2 de la décision G7.5 : colonne `g4_compare`, informative, non gating. Valeurs du journal SdpaBf16 ; enveloppe = `envelope_union` de la paire de couche dans la fixture régénérée ; les dépassements de la borne approuvée sont en gras (ils sont aussi dans la fixture de comparaison, qui n'affiche que l'enveloppe-max par métrique).

### gdn_conv_state — borne approuvée 0.5839099185610239

| couche | enveloppe union | SdpaBf16 prefill | SdpaBf16 continuation |
|---:|---:|---:|---:|
| L00 | 0.0024998 | 0.0000000 | 0.0000000 |
| L01 | 0.0331324 | 0.0018195 | 0.0025078 |
| L02 | 0.0447044 | 0.0044276 | 0.0044469 |
| L04 | 0.0753102 | 0.0172725 | 0.0251189 |
| L05 | 0.0939196 | 0.0189335 | 0.0243745 |
| L06 | 0.0915279 | 0.0288832 | 0.0384108 |
| L08 | 0.1294560 | 0.0727018 | 0.0723146 |
| L09 | 0.1327290 | 0.0385030 | 0.0457270 |
| L10 | 0.1527113 | 0.0390018 | 0.0386960 |
| L12 | 0.1665651 | 0.1084177 | 0.1647740 |
| L13 | 0.1807061 | 0.1693965 | 0.1942534 |
| L14 | 0.2062584 | 0.2490018 | 0.2221543 |
| L16 | 0.2430328 | 0.4914926 | 0.3927332 |
| L17 | 0.2232086 | 0.2294066 | 0.3046570 |
| L18 | 0.2650270 | 0.4116056 | 0.3956615 |
| L20 | 0.2551389 | 0.2577616 | 0.3855060 |
| L21 | 0.2638045 | 0.2075512 | 0.2311218 |
| L22 | 0.2699247 | 0.1977621 | 0.1658916 |
| L24 | 0.4169592 | **0.8526389** | 0.5015520 |
| L25 | 0.4005293 | 0.5635190 | **0.5942056** |
| L26 | 0.3776845 | **0.6801857** | 0.5729100 |
| L28 | 0.5839099 | 0.5602193 | **0.6130836** |
| L29 | 0.3853767 | 0.4073538 | 0.4320259 |
| L30 | 0.4830244 | **0.8033311** | **0.6679836** |
| L32 | 0.4169706 | 0.2873399 | 0.3488928 |
| L33 | 0.4211742 | **0.6379364** | **0.5985949** |
| L34 | 0.4179109 | 0.4850099 | 0.2832765 |
| L36 | 0.3841913 | 0.4726785 | 0.3623780 |
| L37 | 0.3165652 | 0.4149876 | 0.2652187 |
| L38 | 0.2698710 | 0.2084138 | 0.2060896 |

### kv_key — borne approuvée 0.7240191247557651

| couche | enveloppe union | SdpaBf16 prefill | SdpaBf16 continuation |
|---:|---:|---:|---:|
| L03 | 0.0425835 | 0.0259495 | 0.0259495 |
| L07 | 0.1119638 | 0.0803330 | 0.0803330 |
| L11 | 0.1843235 | 0.2704739 | 0.2704739 |
| L15 | 0.2850366 | 0.5353549 | 0.5353549 |
| L19 | 0.5315807 | 0.7124636 | 0.7124636 |
| L23 | 0.3723308 | 0.5143323 | 0.5316771 |
| L27 | 0.5838920 | **0.9475811** | **0.9475811** |
| L31 | 0.6993816 | **0.8002063** | **0.8002063** |
| L35 | 0.7240191 | **0.8377646** | **0.8377646** |
| L39 | 0.4525094 | **0.8347500** | **0.8347500** |

### gdn_ssm_state — diagnostic_only (enveloppe union, jamais un gate)

| couche | enveloppe union | SdpaBf16 prefill | SdpaBf16 continuation |
|---:|---:|---:|---:|
| L00 | 0.0043700 | 0.0000916 | 0.0000973 |
| L01 | 0.0270858 | 0.0050986 | 0.0009240 |
| L02 | 0.0427529 | 0.0115294 | 0.0077701 |
| L04 | 0.0640774 | 0.0476357 | 0.0519530 |
| L05 | 0.0737004 | 0.0471704 | 0.0822301 |
| L06 | 0.0827130 | 0.1616198 | 0.1649631 |
| L08 | 0.1401946 | 0.1564111 | 0.1549370 |
| L09 | 0.1756728 | 0.1378288 | 0.0906541 |
| L10 | 0.2213923 | 0.1226941 | 0.2197328 |
| L12 | 0.1596573 | 0.3705314 | 0.3458831 |
| L13 | 0.2076208 | 0.1170515 | 0.1413914 |
| L14 | 0.2380218 | 0.1773859 | 0.2112755 |
| L16 | 0.2284102 | 0.3984037 | 0.3982367 |
| L17 | 0.3103513 | 0.5077632 | 0.3781017 |
| L18 | 0.3122469 | 0.8815609 | 0.7102172 |
| L20 | 0.3564328 | 0.4141723 | 0.4924834 |
| L21 | 0.4294251 | 0.7000264 | 0.9227898 |
| L22 | 1.3413308 | 1.4172650 | 5.1549950 |
| L24 | 0.7526098 | 0.9285713 | 0.9391485 |
| L25 | 0.5511492 | 2.4302710 | 0.7960483 |
| L26 | 0.7033199 | 0.9920055 | 0.8931514 |
| L28 | 0.4867238 | 0.8881224 | 0.9415035 |
| L29 | 0.4960304 | 0.3711794 | 0.3701128 |
| L30 | 0.6362106 | 0.6921304 | 0.6547867 |
| L32 | 0.6608224 | 0.8769787 | 0.3951329 |
| L33 | 2.6707337 | 1.6922720 | 0.8573318 |
| L34 | 0.5369884 | 0.8682091 | 0.9317237 |
| L36 | 0.4792009 | 0.4936133 | 0.4496157 |
| L37 | 0.5051467 | 0.3640873 | 0.2257129 |
| L38 | 0.6681658 | 1.1211400 | 0.6669765 |

### kv_value — diagnostic_only (enveloppe union, jamais un gate)

| couche | enveloppe union | SdpaBf16 prefill | SdpaBf16 continuation |
|---:|---:|---:|---:|
| L03 | 0.0560527 | 0.0328256 | 0.0328256 |
| L07 | 0.1376096 | 0.0347399 | 0.0463932 |
| L11 | 0.2687295 | 0.2451401 | 0.2451401 |
| L15 | 0.4759455 | 0.4081299 | 0.4081299 |
| L19 | 0.3555775 | 0.4160025 | 0.5841571 |
| L23 | 0.8627813 | 0.6832709 | 1.1501790 |
| L27 | 0.9770892 | 0.8181578 | 0.8181578 |
| L31 | 0.9107808 | 0.7059600 | 0.7059600 |
| L35 | 1.3709930 | 1.0814560 | 1.0814560 |
| L39 | 0.2289033 | 0.4867267 | 0.4867267 |


**Aucune borne n'est touchée, aucune métrique requalifiée.** Conformément à §3 de la
décision, les dépassements sont publiés et soumis à un arbitrage écrit distinct. Le code
retour 1 de la comparaison n'est branché sur **aucune** CI.

### R.4 Rejeu informatif F32 et reproduçibilité

Le journal F32 existant (`0e157570…`) rejoué avec la même union et la même approbation :
12 cas hors borne (conv : prefill L24/L30, continuation L28/L33 ; `kv_key` : L27/L31/L35/L39
aux deux passes), fixture `issue57-g7-5-natural-comparison-f32-informative-2026-12-01.json`.
Il **ne gate rien** et n'est branché sur aucune CI.

Le rejeu naturel F32 sur le code courant reproduit **octet pour octet** les 530 lignes
`diff,natural.*` / `routing natural/*` du journal commité (les sondes du journal
d'origine portaient l'artefact d'index corrigé depuis par `01ff634`). Le défaut `F32`
n'a donc changé aucun comportement de production : le nouveau champ d'options est épinglé
à `F32` sur les douze sites de construction existants, et `grep` confirme qu'un seul test
au monde référence `SdpaBf16` dans le chemin naturel.

### R.5 Validation

`python3 -m unittest discover tools/m11` : **79 passés** (dont 25 `test_g7_union_envelope`,
18 `test_g7_state_compare` — I1–I5, validation/rejet d'empreinte, rejet de borne sous
enveloppe, couverture 30/30/10/10 sur les deux journaux commités, refus de mesure fictive
hors union, re-dérivation des deux fixtures de comparaison). `cargo fmt --all -- --check`,
`cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace
--all-targets --locked` : verts. `issue_57_gdn_causal_stage_isolation` : 5 passés, 1 ignoré.
Rejeu `pinned_upstream_routing_matches_the_full_numeric_chain` revérifié sur le chemin
défaut pendant la même session (sortie inchangée).


## S. Décision architecturale après G8 — contrat C1–C6 (2026-12-02)

Cette section complète les constats historiques ; elle ne remplace ni les tableaux de mesures, ni les journaux, ni leurs empreintes. La section R décrit l'état de la décision G7.5 au 2026-12-01 et doit désormais être lue avec la décision architecturale du 2026-12-02 sur [l'issue #57](https://github.com/zenhit777/Claymore/issues/57#issuecomment-7341180136), après fusion de la PR #70.

Le constat expérimental G7.5 reste inchangé : **16 cas hors borne en `SdpaBf16` et 12 cas hors borne en `F32`**. Les valeurs, couches, journaux et empreintes expérimentales restent strictement inchangés. C2 requalifie les quatre métriques (`gdn_conv_state`, `gdn_ssm_state`, `kv_key`, `kv_value`) en `diagnostic_only`. Les dépassements ne sont plus bloquants automatiquement, mais ne sont pas déclarés conformes ; il n'y a ni amélioration numérique ni satisfaction rétroactive de G7.5.

Le fichier de décision courant `docs/audits/fixtures/issue57-g7-5-architect-decision-2026-12-01.json` est amendé au 2026-12-02 conformément à C2. L'original du 2026-12-01 est préservé séparément dans `docs/audits/fixtures/issue57-g7-5-architect-decision-original-2026-12-01.json`. Les comparaisons JSON dérivées sont régénérées pour refléter les quatre métriques diagnostiques ; elles ne modifient aucune mesure source. Le contrat courant est consigné dans `docs/audits/m11-architect-decisions.md`.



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

Le développement CUDA de Clover peut commencer sous C1–C4. G8.4 reste obligatoire et aucune tolérance ne peut être élargie après mesure. Toute opération consommant de la VRAM exige une autorisation explicite et ponctuelle du propriétaire. Cette PR documentaire n'autorise aucune campagne GPU ni RTX 5090. Les validations matérielles de #52 restent soumises à leurs propres conditions, notamment gel SHA/PTX, CI stable + Rust 1.86, vérification checkpoint/driver, préflight, budget VRAM et autorisation de session.


### Résultats G8.5 conservés et interprétation

Le rejeu corrigé full-graph rapporte, en `SdpaBf16`, les pires `relL2` naturel/injecté : `prefill` 0,773327 / 0,242454 (ratio 3,190), `g3_p8` 0,616229 / 0,192354 (3,204), `g3_p16` 0,506977 / 0,167706 (3,023), `g3_p31` 0,435895 / 0,121088 (3,600). En F32 informatif, les ratios sont 2,498, 2,303, 2,332 et 2,633. Ces ratios portent sur les maxima agrégés par bras et non sur le même tenseur/couche ; le bras injecté conserve un écart non nul à l'amont. Les premières mesures G8.5 invalidées par la capture post-`final_norm` et la double normalisation restent identifiées comme historiques non probantes.

L'architecte retient l'interprétation d'une sensibilité du modèle BF16 : accumulation d'écarts par couche, amplifiée par les bascules discrètes de routage. Cette interprétation est **explicitement non démontrée** ; le plancher G3 naturel ne couvre qu'un point d'injection L00 alors que les arrondis interviennent à chaque couche, et les ratios comparent des maxima de bras. Aucun seuil d'acceptation G8.5 n'est introduit.

### C6 — Préfixe long et portée des revendications

Les tests d'étage CPU↔CUDA de #52 devront inclure une continuation après un préfixe long d'au moins 128 tokens, dont la longueur sera fixée avant la campagne. Aucune revendication de serving n'est permise sans extension CPU de G8 à ce même préfixe.
