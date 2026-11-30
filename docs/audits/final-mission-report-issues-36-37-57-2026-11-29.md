# Rapport de mission final — issues #36, #37, #57 (2026-11-29)

Dépôt `https://github.com/zenhit777/Claymore`, base `main` = `a8c8d82`.
Mandat : TDD rouge→vert, un rapport d'audit par issue, une PR ouverte par
issue sur `main`, aucune fusion, aucune clôture d'issue, pas de M11.5.

## 1. Tableau de synthèse

| issue | branche (tip) | commits | tests ajoutés | CI GitHub | critères | état |
|---|---|---|---|---|---|---|
| #36 réclamation sessions diffusion | `fix/issue-36-diffusion-session-retention` `a52d65d` | `3022a91` (rouge, 46 err. compilation) → `7c404d6` (impl) → `1390560` (charge 512 sessions) → `a52d65d` (corrections documentaires) | `tests/issue_36_diffusion_retention.rs` 10/10 (cas A–H, `ScheduledRuntime`) | PR #58 : **SUCCESS** (test + MSRV), mergeState CLEAN | tous couverts (rapport §H) | PR ouverte, non mergée, issue ouverte |
| #37 graphe unifié | `fix/issue-37-unified-scheduler-graph` `887ba55` | `27daf49` (rouge, 13 err.) → `4b0fcba` (impl) → `02edbb9` (encapsulation) → `887ba55` (aperçu de rebase) | `tests/issue_37_unified_graph.rs` 11/11 + contrat P7 actualisé (renforcé) | PR #59 : **SUCCESS** (test + MSRV), mergeState CLEAN | tous couverts (rapport §H, non-but §G) | PR ouverte, non mergée, issue ouverte |
| #57 fidélité numérique Clover | `fix/issue-57-clover-numerical-fidelity` `0c1fcca` | `b52cd15` (rouge + fixtures + harness) → `6904665` (fix renorm MoE) → `0c1fcca` (nettoyages clippy) | `tests/issue_57_gdn_stage_harness.rs` 1/1 (8 étages métriques), `tests/issue_57_moe_natural_routing.rs` 4/4, `tests/issue_57_gdn_lifecycle.rs` 6/6, 2 pins unitaires softplus (dont sonde ignorée), 1 pin unitaire renorm (rouge→vert) | PR #60 : (CI en cours de surveillance — voir §6) | critères 1–6 et 8 couverts ; critère 7 hors périmètre avec décision écrite (rapport §I) | PR ouverte, non mergée, issue ouverte |

Fusion recommandée : **#58 avant #59** (conflit textuel confirmé
`diffusion.rs`/`scheduled.rs`, additif de part et d'autre ; rebase #37
documenté dans les deux corps de PR). #57 indépendant des deux (fichiers
disjoints).

## 2. Fichiers touchés (merge-base → tip de branche)

- **#36** (8 fichiers, 4 code) : `claymore-runtime/{src/{diffusion,scheduled,lib}.rs, tests/issue_36_diffusion_retention.rs}`, `docs/audits/issue36-*`, 2 logs (rouge/vert).
- **#37** (8 fichiers, 3 code) : `claymore-runtime/{src/{diffusion,scheduled,lib}.rs, tests/issue_37_unified_graph.rs}`, `docs/audits/issue37-*`, 2 logs.
- **#57** (11 fichiers, 7 code) : `claymore-tensor/{src/clover_gdn.rs, src/clover_gdn_upstream_fixtures.rs (régénéré), tests/issue_57_gdn_stage_harness.rs}` ; `claymore-model-clover/{src/moe.rs, tests/issue_57_{gdn_lifecycle,moe_natural_routing}.rs}` ; `tools/m11/gen_cpu_reference.py` ; `docs/audits/{issue57-*, m11.2-cpu-reference-manifest.json, logs/issue-57-{red-renorm,green}-2026-11-29.txt}`.

## 3. Récapitulatif des correctifs de production

1. **#36** : `DiffusionOrchestrator::reclaim_session`, `ScheduledRuntime::retire_diffusion_session` (snapshot clone-avant-purge), `cancel_diffusion_with_executor`, `retained_diffusion_sessions()/tasks()`, ordre de cycle de vie documenté (critère 2). Boundary hôte = `ScheduledRuntime` (aucun binaire de service dans le dépôt — décision documentée).
2. **#37** : **un seul** `Rc<RefCell<Scheduler>>` partagé runtime↔diffusion (`from_shared_scheduler`), dépendances inter-domaines par `DiffusionTaskId::as_raw()`, `diffusion_session_tasks`, refus typé des ids de pas côté requêtes (`DiffusionStepOnRequestApi`), filtres FIFO des deux pilotes, bounding du graphe après reclaim.
3. **#57** : poids de route MoE = séquence amont épinglée (récolte probabilités pleine ligne → somme sélectionnée clampée `1e-12` → une division ; experts masqués = probabilité 0.0 ; `EmptyTokenRoute` inatteignable supprimé). GDN : aucune modification de production — candidats audités avec mesure à l'appui (échelle requête : gain nul mesuré ; `1/sqrt` vs `rsqrt` : 2 878/20 000 à 1 ULP, plancher non atteignable sans internes glibc ; softplus : noyau fusionné torch, 1 671 vs 1 528 divergents selon la forme, tous ≤ 1 ULP).

## 4. Commandes de validation exécutées et sorties

| commande | exit |
|---|---|
| `cargo fmt --all -- --check` (×3 branches) | 0 |
| `cargo test --workspace --all-targets --locked` (×3 branches) | 0 (#57 : 489 tests passed 0 failed sur MSRV) |
| `cargo clippy --workspace --all-targets --locked -- -D warnings` (#57 stable + `rustup run 1.86.0`) | 0 / 0 |
| `cc -shared -fPIC ci/cuda-driver-stub.c …` + `RUSTFLAGS=-L native=… LD_LIBRARY_PATH=… cargo test -p claymore-memory --features cuda-driver --lib --locked` / `-p claymore-cuda` (#57) | 0 (52 et 8 tests passed) |
| `cargo check` features `cuda-driver` × 3 crates + `cuda-streaming` gemma (#57, stable + 1.86) | 0 |
| `rustup run 1.86.0 cargo test --workspace --all-targets --locked` (#57) | 0 |
| `cargo test -p claymore-model-clover --locked --test issue_57_moe_natural_routing` etc. | verts (§journaux) |
| régénération fixtures : `CUDA_VISIBLE_DEVICES="" python3 tools/m11/gen_cpu_reference.py --out … --upstream-file …/modeling_clover_moe.py` | 0, `cuda_used:false`, sha `9986098c…05ce`, 17 constantes antérieures byte-identiques, `upstream_verification.verified=true` |
| torch probes (softplus/rsqrt/softmax/fold) — scripts jetables, CPU seul | données §D/§E/B/C du rapport #57 |

#36/#37 : suites exécutées en session (runtime 92/92 pour #37, workspace 0)
+ **CI GitHub complète SUCCESS** sur #58/#59 (fmt, workspace, stubs CUDA,
clippy -D, MSRV 1.86) — miroir local redondant non rejoué.

## 5. Résultats du harness #57 (extraits)

- Échelle GDN (8 étages) vs micro-fixtures torch : `max_abs=0` partout,
  `first divergent stage: None` → aucune divergence primitive sur le domaine
  échantillonnable ; la dérive causale checkpoint (5,2e-2 L39) est cantonnée
  à l'accumulation grand-tenseur/BLAS (donnée 27/11 §6.3) et localisable
  étage par étage par A3.x.
- Routing naturel : ids exacts 4/4 ; poids **bit-à-bit torch 8/8** après
  correctif (avant : déviation relative max 3,0e-7 sur 400 tirages).
- Softplus : 181/3213 domaine fixture divergents (1 ULP), borne primitive
  vérifiée sur tout le domaine ; sonde reproductible
  `gdn_gate_softplus_bitwise_divergence_metric` (ignoré, `--ignored
  --nocapture`).
- Cycle de vie : preview immutable bit-à-bit, commit exactement une fois,
  incrémental == groupé bit-à-bit, invalides transparents, frontière de bloc
  neutre, reset == backend neuf (6/6).

## 6. Statut CI PR #60

**SUCCESS** sur les deux jobs GitHub (`Format, test, and lint` et `Minimum
supported Rust 1.86`), `gh pr checks 60` le 2026-11-29. Les trois PRs sont
donc CI-vertes complètes : #58 SUCCESS, #59 SUCCESS, #60 SUCCESS.

## 7. Validations non couvertes / limites

- **Checkpoint réel et harnais A3.x** (A3.1–A3.4, naturel `A3.3` vs injecté
  `A3.4`, différentiel par couche et par étape, premier étage divergent) :
  `#[ignore]` sur `CLAYMORE_M11_CHECKPOINT=/home/sjteb/models/Clover-35B-A3B-Preview-4b0402b`,
  **non exécutés** — exécution lourde sur checkpoint soumise à autorisation
  explicite. Commandes exactes et ressources attendues (~90 s/test, CPU
  release, zéro VRAM) : rapport #57 §H.
- **GPU/VRAM** : aucune allocation sur toute la mission (AGENTS.md respecté).
- **Tolérances** : `DEFAULT_RTOL=2⁻⁴`, `REL_L2_BOUND=1.0`, borne primitive
  2⁻⁷ **inchangées** sur les trois branches (politique 27/11 §8).
- **M11.5** : non démarré ; #37 pose le prérequis graphe unique exigé par
  M11.5 sans entamer son périmètre.
- **Issues** : #36/#37/#57 laissées ouvertes ; PRs référencées « Refs »,
  jamais « Closes » ; aucune fusion.
- **Conflit connu #58×#59** : additif sur `scheduled.rs`/`diffusion.rs` ;
  fusionner #58 d'abord, rebase #37 ensuite (déjà écrit dans les deux corps
  de PR).

## 8. Mission complémentaire (2026-11-29) — réserves d'audit, rejeu checkpoint

> **Datation.** Cette section portait un en-tête « 2026-11-30 » ; erreur de datation corrigée ici.
> Tous les commits cités (`1390560`, `7239d39`, `ac1d2cb`, `da3bb0b`, `6017888`, `2a70e19`,
> `c29f63f`, `004e10d`, `b337c09`, `073cab2`, `cf3f24e`) et toutes les exécutions consignées sont du
> **2026-11-29** (dates `git log`, fuseau +0100). Les deux journaux de rejeu checkpoint gardent leur
> nom de fichier `…-2026-11-30.txt` : ils sont **déjà commités** sur la branche
> `fix/issue-57-clover-numerical-fidelity` (PR #60, approuvée pour G1) et référencés par le rapport
> §M de cette branche ; renommer un artefact approuvé casserait les références croisées. Le suffixe
> est donc un reste de l'erreur de datation, **expliqué** ici, pas une campagne du 30/11.

Périmètre : réserver sans refaire le travail livré — audit de la frontière hôte #36, identité
d'instance et non-blocage #37, primitif MoE bits et rejeu A3.x #57. Trois branches mises à jour,
fusionnée aucune, PRs toujours « Refs ».

| issue | nouveaux commits | fichiers touchés | tests ajoutés | rouge→vert |
|---|---|---|---|---|
| #36 | `1390560` `7239d39` `ac1d2cb` | `tests/issue_36_diffusion_retention.rs`, rapport §I | `h_prolonged_mixed_load_keeps_retention_bounded_and_metadata_drains_to_zero` (512 sessions × 4 formes, paire concurrente) — 10/10 | **vert direct** (épingle de non-régression : la charge ne révèle aucune fuite ; le rouge de la frontière reste `3022a91`) |
| #37 | `6017888` `2a70e19` | `src/diffusion.rs` (+`shared_scheduler`), `src/scheduled.rs` (+`diffusion_shares_graph`), `tests/issue_37_unified_graph.rs`, rapport §G | `a_scheduler_instance_is_shared_by_identity_and_survives_churn`, `h_blocked_tasks_never_trap_the_planes_and_release_on_cancel` — 11/11 | vert direct (invariants d'identité et d'absence de piège ; le rouge initial du graphe reste `27daf49`) |
| #57 | `c29f63f` `004e10d` `b337c09` `073cab2` `cf3f24e` | `tools/m11/gen_cpu_reference.py`, `clover_gdn_upstream_fixtures.rs` (régénéré additif, 26 constantes préexistantes byte-identiques), `tests/issue_57_moe_gate_differential.rs`, manifeste m11.2, rapport §M, 2 logs checkpoint | 2 tests chaîne MoE (bits amont + discriminant `MOE_OUTPUT_ALT`) — 2/2 ; A3.1-A3.4 **exécutés** (exit 0 ×2, 4 passés) | vert direct (bits amont conformes ; fixture discriminant prouvé) |

### Décisions nouvelles
- **#36** : aucun appelant applicatif de sessions diffusion n'existe dans le dépôt (audit grep
  consigné rapport §I/§J) ; `ScheduledRuntime` confirmé frontière minimale correcte et **acceptée
  comme surface prête pour l'hôte par l'arbitrage architecte du 2026-11-29 (option A)** ; le contrat
  hôte est **normatif** (rapport §J.5) et l'intégration réelle est reportée à
  [#61](https://github.com/zenhit777/Claymore/issues/61) ; aucun faux hôte inventé.
- **#37** : l'unicité d'instance du graphe devient un invariant pub vérifiable
  (`diffusion_shares_graph`, `Rc::ptr_eq`) ; le sens inverse (amont externe → pas de diffusion)
  n'est exigé **ni par #37 ni par #52**, n'a aucune surface d'admission, et est documenté avec
  ses conséquences (réconciliation d'état de session requise avant activation) — scheduler non
  complexifié.
- **#57** : première divergence localisée (élément >2⁻⁶ dès `router_logits` L00 à 4,2e-3, flip
  d'ensemble d'experts dès L01, zéro en couche 0 ; KV L03, conv L04, ssm L13) ; verdict
  **bruit d'accumulation amplifié causalement**, aucune cause structurelle, **aucune
  modification de production** ; bornes GDN **proposées NON APPROUVÉES** (rapport §M-C5) ;
  chaîne experte MoE épinglée bit-exacte et hors cause.

### Commandes exécutées (sorties réelles consignées)
- `nvidia-smi` (lecture seule) avant chaque run checkpoint : 31 513/32 607 MiB occupés,
  98 % — **jamais alloué** ; runs CPU uniquement (65 GiB RAM).
- `CLAYMORE_M11_CHECKPOINT=/home/sjteb/models/Clover-35B-A3B-Preview-4b0402b cargo test
  --release --locked -p claymore-model-clover --test m11_4_pinned_checkpoint -- --ignored
  --nocapture --test-threads=1` → exit 0 (2 passés, 108 s).
- idem `--test m11_4_upstream_differential` → exit 0 (2 passés, 95,6 s) ; logs bruts versionnés
  `docs/audits/logs/issue-57-checkpoint-{pinned,differential}-2026-11-30.txt`.
- `CUDA_VISIBLE_DEVICES="" python3 tools/m11/gen_cpu_reference.py --out … --upstream-file
  <checkpoint>/modeling_clover_moe.py` → sha amont vérifié `2584bd55…`, 84 tensors.
- `cargo fmt --all -- --check` exit 0 sur les trois branches ; `cargo clippy --locked --workspace
  --all-targets --all-features -- -D warnings` (avec stub cuda-driver) exit 0 sur les trois
  branches ; `cargo test --locked --workspace --all-targets` exit 0 (#36 : 486 tests passed
  relevés au dernier run ; runs par crate verts aussi sur #37 et #57).

### Reste ouvert — décisions/ressources hors mandat
1. **Approbation architecte** des bornes GDN proposées (§M-C5) avant usage comme clause de
   dérogation #52 (M11.5 gate).
2. **Activation du sens inverse** transfert/prefetch → pas de diffusion si un besoin M11.5 réel
   émerge : exige d'abord la réconciliation d'état de session sous annulation cascade (décision
   d'architecture, §G #37).
3. **Campagne M11.5** (kernels CUDA, différentiels GPU, RTX 5090) : hors périmètre ; exige le
   gate #57 clos/dérogation approuvée + autorisation matérielle dédiée (AGENTS.md).
4. **Hôte de serving diffusion réel** : appliquer la proposition §I #36 quand le binaire existera.
5. Rejeu A3.x **à contexte plus long** (courbes de croissance dépendent de la profondeur) avant
   toute revendication serving ; et parité bits complète des états si l'architecte la juge
   contractuelle (impliquerait l'ordre de réduction torch, hors contrat actuel).
