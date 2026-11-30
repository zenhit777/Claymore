# Issue #37 — Graphe d'ordonnancement unifié (diffusion, requêtes, transfert/prefetch) — 2026-11-29

Rapport de validation dédié à l'issue [#37](https://github.com/zenhit777/Claymore/issues/37).
Validation strictement CPU. TDD : rouge capturé avant correctif ; toutes les suites existantes
(P1–P10 inclus) rejouées sans modification d'assertion en dehors du test de contrat explicité en §E.

## A. Identification

| Champ | Valeur |
| --- | --- |
| Dépôt / branche / PR | `zenhit777/Claymore` · `fix/issue-37-unified-scheduler-graph` (depuis `main` `a8c8d82`) · PR dédiée vers `main`, ouverte, non mergée |
| Base | `main` `a8c8d82` (M11.3 `a12ad0f`, M11.4 `a8c8d82` mergés) — vérifiée |
| Environnement | WSL2, Ryzen 9 7950X3D, stable ; aucun GPU/VRAM |
| Ordonnancement dans la mission | #36 d'abord, conformément au mandat. La branche #37 est **indépendante** de #36 (aucune dépendance aux API de la PR #58). Les deux branches touchent les mêmes fichiers ; ordre de merge recommandé : #58 puis #37, résolution triviale (blocs de méthodes et exports additifs). |

## B. État initial — défaut reproduit

Sur `main`, `ScheduledRuntime::new` construisait **deux** `Scheduler` distincts :
`Scheduler::new(scheduler_config)` pour requêtes/transfert/prefetch et `DiffusionOrchestrator::new(scheduler_config)`
pour les pas de diffusion. Conséquences structurelles vérifiées par lecture et par test :

1. Deux espaces d'identifiants opaques qui se chevauchent par construction (chaque compteur démarre à 1) ;
   le test de contrat P7 de `scheduled.rs` épinglait ce chevauchement comme une fatalité.
2. **La flèche de dépendance `diffusion → transfert` est inexprimable** : un `TaskSpec` du graphe
   requêtes qui dépend d'un pas de diffusion renvoie `UnknownDependency` (l'id appartient à l'autre
   graphe). Le prérequis M11.5 (« device transfer/prefetch and compute must share one graph ») n'est
   pas satisfait.
3. L'inspection d'un pas de diffusion côté hôte est impossible (`UnknownTask`).

Rouge TDD : `crates/claymore-runtime/tests/issue_37_unified_graph.rs` — 13 erreurs de compilation
(`DiffusionTaskId::as_raw`, `ScheduledRuntime::diffusion_session_tasks`,
`ScheduledRuntimeError::DiffusionStepOnRequestApi` inexistants) —
`docs/audits/logs/issue-37-red-2026-11-29.txt`. La cause comportementale (deux graphes) est la
conséquence structurelle des deux appels `Scheduler::new` distincts.

## C. Correctif — un seul graphe, typage préservé

1. **Instance unique partagée** (`crates/claymore-runtime/src/scheduled.rs`) :
   `ScheduledRuntime` construit un `Rc<RefCell<Scheduler>>` unique et passe une clone du handle à
   `DiffusionOrchestrator::from_shared_scheduler`. Un `DiffusionOrchestrator::new(config)` autonome
   conserve son graphe privé (adapteurs mono-locataires, tests existants intacts). Le scheduler
   reste confined-thread (`Rc`/`RefCell`, jamais `Send`) : la discipline sémantique du contrat
   existant est inchangée, seul le stockage change.
2. **Identités** : un seul compteur → plus aucune collision possible dans un runtime
   (`assert_ne!(task_id.as_raw(), request)` épinglé). `DiffusionTaskId` reste un newtype opaque ;
   `as_raw()` expose nommément l'identité partagée pour déclarer des dépendances inter-domaines.
3. **Chaînage inter-domaines** : `TaskSpec::depends_on(task.as_raw())` — transferts, prefetch et
   requêtes peuvent dépendre d'un pas de diffusion ; `diffusion_session_tasks(session)` donne les
   identifiants ordonnés des pas dès l'admission (la chaîne complète est soumise à l'admission),
   donc le câblage est possible **avant** l'exécution. La chaîne complète
   `diffusion → transfert → prefetch → requête calcul` est testée de bout en bout (test B).
4. **Séparation typée conservée (contrat P7)** :
   - `ScheduledRuntime::cancel_queued` refuse tout id possédé par une session de diffusion vivante
     (`DiffusionStepOnRequestApi`) — annuler un pas par l'API requête laisserait la session
     non-terminale avec un plan inexécutable.
   - Le filtre de sélection diffusion (`start_next_where`) rejette les tâches étrangères au lieu de
     les consommer : position FIFO préservée, déterminisme conservé (`None => false`).
   - Le pilote requêtes (`run_one`) ne démarre que les tâches présentes dans la carte `pending`
     (filtre ad hoc, carte déplacée hors/vers le borrow — aucun coût d'allocation).
5. **Propagation** : annulation d'une session → ses pas passent `Cancelled` → les tâches liées
   (transfert/préfetch/requête) sont annulées par propagation du graphe ; échec d'un pas → idem
   (tests D/E). L'inverse (une dépendance externe bloquant un pas de diffusion) n'est **pas**
   introduit — hors périmètre de la chaîne demandée, cf. §G.
6. **Contrats mémoire/in-flight préservés** : la fenêtre de prefetch (`max_prefetches + lookahead`)
   borne désormais l'ensemble du graphe partagé, y compris les prefetch déclarés via la façade
   (test G) ; les tâches ne portent toujours aucun payload (le scheduler ne stocke que
   `TaskRecord` : ids, kind, priorité, état, dépendances — vérifié par lecture) ; les résultats
   requête restent la propriété du host (`pending`) jusqu'à consommation.
7. **Rétention du graphe partagé** : `reclaim_session`/`reclaim_closed_sessions` appellent
   `forget_terminal_tasks` sur le graphe partagé — après réclamation, les ids des pas sont effacés
   du graphe commun (`UnknownTask`) et toute nouvelle dépendance sur cet historique effacable
   échoue explicitement en `UnknownDependency` (test E/G, comportement déterministe et voulu).

## D. Ce qui a été prouvé par test (vert)

`cargo test -p claymore-runtime --locked` — `docs/audits/logs/issue-37-green-2026-11-29.txt`, exit 0.

| Suite | Résultat |
| --- | --- |
| `tests/issue_37_unified_graph.rs` (9 tests, nouveau) | 9 passed |
| `tests/m11_4_review_regressions.rs` (P1–P10, assertions inchangées) | 18 passed |
| `tests/diffusion_orchestration.rs` | 5 passed |
| unitaires runtime | 60 passed |

Couverture :

| Cas du mandat | Test | Contenu prouvé |
| --- | --- | --- |
| A identité/graphe partagé | `a_diffusion_and_requests_share_one_identity_and_one_inspectable_graph` | un compteur, inspection croisée `task(step.as_raw())` = `Completed`, la driving diffusion ne consomme pas la requête prête |
| A typage | `a_cancel_queued_refuses_a_diffusion_step_id` | refus typé sans effet de bord |
| B dépendances inter-domaines | `b_diffusion_to_transfer_to_prefetch_to_compute_is_one_executable_chain` | chaque maillon `Blocked` puis `Ready` au bon moment ; chaque tâche de file exécutée exactement une fois, dans l'ordre |
| C priorités/équité | `c_no_domain_starvation_and_shared_queue_priority` | requêtes et diffusion progressent toutes deux sous des pilotes alternés ; file partagée : High servi avant Low |
| D annulation | `d_cancelling_a_diffusion_session_cancels_dependents_across_domains`, `d_cancelling_a_transfer_cancels_dependents_not_diffusion` | propagation bilatère via liens uniquement ; travail sans lien intact |
| E échec amont | `e_a_failed_diffusion_step_cancels_dependents_and_frees_state` | pas en échec → chaîne et transfert dépendant `Cancelled` → session `Failed` ; historique réclamé → `UnknownDependency`/`UnknownTask` explicites |
| F cycles | `f_cycles_are_impossible_and_impossible_edges_are_typed_errors` | dépendance doit préexister → cycle impossible par construction ; doublon et id effacé/étranger → erreurs typées |
| G mémoire/in-flight | `g_prefetch_window_and_graph_bounding_survive_unification` | fenêtre prefetch bornée sur le graphe partagé ; reclaim purge le graphe partagé ; payloads requête host-ownership inchangés |

Test de contrat modifié (assouplissement refusé — contrat explicitement déplacé par l'issue) :
`scheduled::tests::diffusion_and_request_task_identifier_spaces_cannot_be_confused` — le commentaire
« les deux compteurs se chevauchent par construction » décrivait le défaut corrigé ; le test est
renforcé : ids nécessairement distincts + refus runtime de `cancel_queued` sur un id de pas.
L'assertion P7 d'origine (aucune confusion compilable) est conservée intégralement.

## E. Validation

| Commande | Exit |
| --- | --- |
| `cargo test -p claymore-runtime --locked` | 0 (60+5+9+18) |
| `cargo test --workspace --all-targets --locked` | 0 (28 lignes `test result: ok`, zéro FAILED, ignorés inchangés = gated checkpoint/GPU uniquement) |
| `cargo fmt --all -- --check` | 0 |
| `cargo clippy --workspace --all-targets --locked` | 0 warning nouveau (les 3 warnings `unused dependency` des manifests préexistent sur `main`, vérifié par `git stash`) |

## F. Analyse de code (complément, pas preuve)

- Aucun `payload` dans le graphe : `TaskRecord`/`TaskSnapshot` ne contiennent que des champs
  `Copy`/`Vec<TaskId>` ; le chemin diffusion ne clone que des ids (vérifié par lecture de
  `crates/claymore-scheduler/src/lib.rs` et des sites `Rc`/`clone` ajoutés — seul `Rc<RefCell<Scheduler>>`
  est partagé, aucun clone de données modèle).
- `borrow_mut` du graphe ne chevauche jamais `execute_step` de l'adaptateur (le bloc de sélection se
  termine avant l'appel à l'exécuteur) — pas de ré-entrance possible depuis un adaptateur.

## G. Limites et risques restants

- **Non implémenté (hors périmètre de la chaîne demandée)** : dépendance *amont* d'un pas de
  diffusion sur une tâche externe (ex. prefetch préconditionnant un Denoise). La chaîne exigée
  (#37/M11.5 : « device transfer/prefetch and compute must share one graph ») est
  `diffusion → transfert → prefetch → calcul`, donc les pas de diffusion y sont producteurs.
  Injecter une dépendance externe dans une chaîne de session exigerait de réconcilier l'état de
  session quand le scheduler annule des pas en cascade (risque de session coincée non terminale) ;
  décision d'architecture à prendre avec le besoin réel M11.5, documentée ici.
### Décision de contrat — sens inverse (amont externe → pas de diffusion), mission complémentaire 2026-11-29

> *(Datation : cet en-tête portait « 2026-11-30 » ; erreur de datation corrigée — les commits `6017888`
> et `2a70e19` et toutes les exécutions consignées sont du 2026-11-29, fuseau +0100.)*

Le sens inverse (une tâche de transfert/prefetch en **amont** d'un pas de diffusion) **n'est exigé ni par le contrat courant ni par M11.5** :

- Corps de #37 : « device transfer/prefetch and compute must share one graph to express
  dependencies and overlap safely » — l'exigence est le **graphe partagé** (désormais une seule
  instance, vérifiée par `ScheduledRuntime::diffusion_shares_graph`) et la chaîne dépendante ;
  la chaîne nommée place la diffusion en producteur (`diffusion → transfert → prefetch → calcul`).
- Corps de #52 (M11.5, travaux) : kernels GDN/attention/RoPE/SiLU/MoE, différentiels CPU/CUDA,
  streaming d'experts, gardes mémoire, campagne 5090 — **aucune** exigence de pas de diffusion
  conditionné par une tâche externe. Un préchargement latent/poids relèverait de la résidence,
  pas d'une arête du scheduler.
- Mécanisme en place : les dépendances d'un pas sont figées à l'admission (`DiffusionPlan` n'a
  aucune surface de dépendance externe ; `TaskSpec::depends_on` côté requêtes exige une
  dépendance **déjà existante**), donc un cycle externe ↔ pas est structurellement inexprimable —
  pinné par le test H (`h_blocked_tasks_never_trap_the_planes_and_release_on_cancel`).

**Conséquences documentées** : (1) l'équité/priorité partagées et l'absence de blocage indéfini
sont prouvées dans le sens exigé ; (2) si un besoin M11.5 réel émergeait, il faudrait d'abord
réconcilier l'état de session quand le scheduler annule des pas en cascade (risque de session
coincée non terminale) — décision d'architecture à prendre avec le besoin, hors périmètre #37 ;
(3) la complexification du scheduler sans besoin contractuel est écartée par le mandat.

### Encapsulation du graphe partagé — correction de la revue Tech-Lead (2026-11-29)

La revue a refusé la surface suivante, qui donnait à tout consommateur externe un accès mutable
indirect au graphe partagé :

```rust
pub fn shared_scheduler(&self) -> &Rc<RefCell<Scheduler>> { &self.scheduler }   // RETIRÉ du public
```

**Correction appliquée** — l'identité reste vérifiable, plus aucun handle ne sort du crate :

| Surface | Publicité | Rôle |
| --- | --- | --- |
| `DiffusionOrchestrator::shared_scheduler()` | `pub(crate)` | handle interne ; `Rc::ptr_eq` de `ScheduledRuntime::diffusion_shares_graph()` reste possible |
| `ScheduledRuntime::diffusion_shares_graph()` | `pub` (booléen) | identité d'instance vérifiée par l'hôte, sans aucun accès au graphe |
| `crate::SharedGraphId` | `pub` (token opaque `Copy + Eq + Hash`) | identité non mutable ; ne peut être retourné en `Scheduler` |
| `ScheduledRuntime::graph_identity()` / `ScheduledRuntime::diffusion_graph_identity()` | `pub` | comparaison d'identité par l'hôte entre les deux plans |
| `DiffusionOrchestrator::graph_identity()` | `pub` | identité d'un graphe privé (orchestrateur autonome) |

**Le contrat « pas de `BorrowMutError` sur appel ré-entrant » (condition 3 de l'arbitrage) est
satisfait par impossibilité, et cette impossibilité est documentée + pinnée** :

- aucun chemin public ne remet le `Rc<RefCell<Scheduler>>` ;
- le seul emprunt mutable qui chevauche du code utilisateur est celui de `run_queue_one`, qui ne
  passe au `QueueRunner` qu'un `&mut Scheduler` (jamais le runtime ni le handle) — doc sur
  `ScheduledRuntime::run_queue_one` ;
- dans le plan diffusion, l'emprunt de sélection est **libéré avant** `execute_step` : épinglé par le
  test unitaire `shared_graph_borrow_is_released_before_execute_step`, qui fait un `try_borrow_mut`
  **depuis l'intérieur** de chaque pas (un emprunt résiduel serait mesuré, pas panic) ;
- garde d'API exécutable : doctest `compile_fail` sur `SharedGraphId` (`src/lib.rs`) qui **choue dès
  qu'une méthode publique redonne accès au handle**. Vérification de non-vacuité faite sur ce HEAD :
  avec `pub fn shared_scheduler`, le doctest échoue (`Test compiled successfully, but it's marked
  compile_fail`) ; avec `shared_scheduler` rétabli en `pub(crate)`, il passe, et l'erreur observée
  quand on force la compilation de l'extrais est bien `error[E0624]: method
  \`shared_scheduler\` is private` (et non une erreur de résolution de dépendance).

Tests d'identité **sans handle public** (niveau intégration, donc depuis un crate externe, ce qui
prouve que l'identité est vérifiable par l'hôte sans ouverture du graphe) :
`a_scheduler_instance_is_shared_by_identity_and_survives_churn` compare désormais
`runtime.graph_identity() == runtime.diffusion_graph_identity()` à chaque étape (admission,
exécution, cascade d'annulation, réclamation) et vérifie qu'un `DiffusionOrchestrator::new` autonome
(graphe privé) porte une identité **distincte** — l'égalité n'est donc pas triviale. Le test unitaire
`graph_identity_token_matches_the_pointer_identity` établit, côté crate, l'accord entre le token
opaque et le `Rc::ptr_eq` interne.

### Invariants ajoutés par la mission complémentaire

- `ScheduledRuntime::diffusion_shares_graph()` (booléen public) + `SharedGraphId` : l'unicité
  d'instance du graphe est une identité vérifiable par l'hôte, plus seulement une inférence depuis
  les tests comportementaux (tests a/b/d/e inchangés). L'ancienne surface
  `DiffusionOrchestrator::shared_scheduler()` est passée en `pub(crate)` (volet encapsulation
  ci-dessus).
- Test `a_scheduler_instance_is_shared_by_identity_and_survives_churn` : identité stable à travers
  admission, exécution, cascade d'annulation (la victime transfert dépendante d'un pas est bien
  libérée par l'annulation de session — même instance) et réclamation.
- Test H : ensemble bloqué sans exécution amont — les deux plans restent réactifs, `cancel_queued`
  sur l'amont libère toute la chaîne ; pas de deadlock possible (DAG par construction).

- `ready_count(Compute)` inclut désormais les pas de diffusion prôts — sémantique documentée sur
  la méthode ; aucun appelant interne ne dépendait de la valeur ancienne.
- **Non vérifié** : comportement CUDA réel des executors de transfert sur le graphe partagé
  (aucun GPU autorisé/utile ici) ; la sémantique prouvée est celle du graphe déterministe et de ses
  pilotes CPU. À rejouer dans la campagne M11.5 sous autorisation.
- Chevauchement de fichiers avec la PR #58 (#36) : conflits de merge textuels attendus, résolution
  triviale (ajouts de part et d'autre). Recommandation : merger #58 d'abord, puis rebase de #37.

## H. Critères d'acceptation de l'issue #37

| Critère | Statut |
| --- | --- |
| diffusion et transferts partagent réellement un graphe | **couvert** — une instance `Scheduler`, instance unique construite dans `ScheduledRuntime::new` (test A : compteur unique + inspection croisée) |
| dépendances inter-domaines représentables et exécutables | **couvert** — test B (chaîne complète exécutée), tests D/E (propagation) |
| priorités, équité, annulation, propagation d'échec déterministes | **couvert** — tests C/D/E |
| cycles et situations impossibles détectés | **couvert** — acyclique par construction ; doublons/historique effacé → erreurs typées (test F) |
| pas de régression mémoire ni de confusion d'identifiants | **couvert** — fenêtre prefetch bornée, payloads hors graphe, réclamation purge le graphe partagé (test G) ; typage P7 renforcé (test A + unitaires) |

Issue #37 laissée ouverte, PR non mergée : acceptation par revue Tech-Lead/architecte.

## Section H — rebase réel sur `main` (2026-11-30)

La preview `scratch/m11-37-on-58-preview-v2` (`3ffc6e5`, base = head de #58 `11f790b`)
n'était qu'une **référence de résolution**. #58 et #60 étant fusionnés, le rebase réel
est effectué sur `main` `a4ab45e` :

```
pré-rebase   887ba55   (merge-base avec main = a8c8d82)
commande     git rebase --onto origin/main a8c8d82 fix/issue-37-unified-scheduler-graph
post-rebase  0f9e018   (7 commits rejoués)
```

Un seul commit conflit, `4b0fcba` (l'unification), sur deux fichiers, et la résolution
est exactement celle pré-validée :

| fichier | résolution |
|---|---|
| `crates/claymore-runtime/src/diffusion.rs` | la purge factorisée de #58 est **conservée** (`self.purge_session(id, executor, &tasks)`), et l'accès au scheduler partagé est adapté **dans `purge_session`** : `self.scheduler.borrow_mut().forget_terminal_tasks(tasks)` (ligne 1250) |
| `crates/claymore-runtime/src/scheduled.rs` | imports en **union** : `DiffusionSessionReclaim`/`DiffusionSessionState` (apportés par #58) **et** `DiffusionTaskId` (apporté par #37) |

Contrôle de conformité de la résolution : `diffusion.rs`, `scheduled.rs`, `lib.rs` et
`tests/issue_37_unified_graph.rs` sont **identiques à l'arbre de la preview validée**,
à l'exception du test `i_` ajouté ci-dessous. Aucun autre commit n'a conflité.

Le commit méta qui documentait la preview a été **retiré** de la série (son contenu
décrirait désormais une base obsolète) et remplacé par la présente section plus
`docs/audits/logs/issue-37-rebase-main-2026-11-30.txt`.

## Section I — test ajouté sur le chemin de retraite, à travers le graphe partagé

Après unification, le chemin de retraite de #58 purge les tâches terminales d'une
session dans un scheduler **partagé** avec les plans request/transfer/prefetch. Le
périmètre de cette purge devient donc un concernement inter-plans : une retraite qui
dépasserait les identifiants de la session retirée détruirait du travail en file d'un
autre plan, et un hôte purement diffusion ne le verrait jamais.

`i_retirement_purges_only_the_session_tasks_from_the_shared_graph`
(`crates/claymore-runtime/tests/issue_37_unified_graph.rs`) met une tâche `Transfer`
indépendante en file, mène une session diffusion à son terme puis la retire, et exige
que : les identifiants d'étapes de la session soient `UnknownTask` dans le graphe,
qu'aucun enregistrement ne traîne (`retained_diffusion_sessions() == 0`,
`retained_diffusion_tasks() == 0`), que la tâche étrangère soit toujours `Ready` et
toujours comptée, et que les deux plans continuent de partager une même instance.

**Épreuve de discrimination** (la preuve que le test porte bien sur la résolution) : en
retirant l'appel `forget_terminal_tasks` de `purge_session`, le test devient
**rouge** (`panicked at issue_37_unified_graph.rs:818:9`, `1 failed`) ; la résolution
rétablie, il est **vert**. Aucune ligne de production n'est modifiée par ce commit.

Suite `issue_37_unified_graph` : **12 tests verts**. Les invariants de rétention de #58
sont re-vérifiés sur le graphe unifié par la suite `issue_36_diffusion_retention`
(**10 tests verts**, dont `e_retention_stays_bounded_across_many_host_sessions` et
`h_prolonged_mixed_load_keeps_retention_bounded_and_metadata_drains_to_zero`, campagne
de 512 sessions), **sans qu'aucun de ces tests ait été modifié**.
