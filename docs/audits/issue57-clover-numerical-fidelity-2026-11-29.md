# Issue #57 — Fidélité numérique Clover vs l'amont épinglé : audit, isolation, correctif, harness (2026-11-29)

Branche : `fix/issue-57-clover-numerical-fidelity` (base `main` `a8c8d82`).
Périmètre : critères 1–6 et 8 de l'issue #57, sans GPU, sans checkpoint réel
(seuls les harnais A3.x exigent le checkpoint ; commandes §H). Critère 7 :
décision explicite §I.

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

## I. Critère 7 (enregistrement dispatch primitive) — décision explicite

`OpKind` (`claymore-tensor/src/contracts.rs`) ne contient pas d'op GDN/MoE :
le chemin Clover consomme les primitives directement, sans passer par le
registre de dispatch (seul `RouterTopK` existe, utilisé Gemma/M10). Créer des
variantes GDN/MoE sans appelant de production serait du remplissage ;
décision : **hors périmètre de cette PR**, à trancher avec l'architecte avant
M11.5 (consigné ici et dans le corps de PR, comme l'issue l'exige).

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
