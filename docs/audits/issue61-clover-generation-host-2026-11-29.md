# Issue #61 — Hôte de génération Clover et cycle de vie borné des sessions — 2026-11-29

> **Statut** : livraison de l'intégration hôte réelle différée depuis #36 (§J.5, #36).
> Contrat appliqué sans le modifier : `docs/audits/issue36-diffusion-session-retention-2026-11-29.md` §J.5 (C1 à C6).
> Cette branche est basée sur le head de la PR #58 (`11f790b`) et intègre le graphe unifié
> de la PR #59 (#37) ; **elle devra être rebasée sur `main` dès que #58 et #59 fusionnent**.
> Hors scope : GPU/VRAM/CUDA, checkpoint réel 69 GiB, serving,
> fonctionnement longue durée, rétention validée en production (C6).

## A. Ce que l'hôte est — et ce qu'il n'est pas

`crates/claymore-host-clover` est un **hôte applicatif CPU** qui compose réellement :

- la stratégie de génération Clover réelle (`CloverDiffusionExecutor` du crate
  `claymore-model-clover`, backend `CloverCpuBackend` sur checkpoint synthétique déterministe
  via `synth_checkpoint::SynthCloverCheckpoint`, config réduite
  `synth_checkpoint::tiny_clover_config()`),
- le `ScheduledRuntime` de `claymore-runtime` (plans de diffusion, files, requêtes Compute),
- un adaptateur explicite ordonnanceur↔exécuteur (`CloverSessionAdapter`) — une instance
  d'exécuteur par session (M11.4 P1 c),
- la boucle de génération (`submit → advance/drain → consume → retire`) et le cycle de vie
  borné #36,
- la résidence réelle : admission des experts déclarés dans un `CloverExpertCache<CpuDevice>`
  partagé (`Rc<RefCell<…>>`), en tâches-octets réelles issues du vrai `CloverLoadPlan`
  (`CloverCheckpointInventory::load_plan`) du checkpoint synthétique.

Il **n'est pas** : une pile de serving (aucune file réseau, aucun multi-processus) ; validé
longue durée ; « production-validated » (C6). Aucun test CI n'exige de GPU ; `cuda-driver`
n'est jamais activé.

## B. Contrat §J.5 → code (file:line)

Tous les chemins ci-dessous sont dans `crates/claymore-host-clover/`.

### C1 — chemin de réclamation unique

- `src/host.rs:312` — `retire(session)` délègue à l'adaptateur, qui n'appelle **que**
  `ScheduledRuntime::retire_diffusion_session` (`src/adapter.rs:341`).
- Le batch `reclaim_diffusion_sessions()` n'apparaît **jamais** dans `src/` (vérification :
  `grep -rn reclaim_diffusion_sessions src/` → uniquement le document de contrat des
  commentaires). Il n'apparaît dans les tests qu'à un seul endroit, pour affirmer qu'il ne
  reste **rien** à purger : `tests/m11_6_host_lifecycle.rs:274`.

### C2 — ordre du cycle de vie

- terminaison : pilotage propriétaire `advance_session` (`src/host.rs:220`) →
  `CloverSessionAdapter::advance` (`src/adapter.rs:242`) ;
- notification terminale : délivrée sur l'instance propriétaire pendant ce pilotage ;
- résultat récupéré/consommé : `consume` (`src/host.rs:302`, `src/adapter.rs:301`) —
  refus typé `NotTerminal` (`src/lib.rs:90`) tant que la session n'est pas terminale ;
- réclamation : `retire` exige `consumed` (`src/adapter.rs:336`→`ResultNotConsumed`,
  `src/lib.rs:100`) et le résultat terminal (clone pré-purge du runtime) est porté par
  `RetireOutcome.result` (`src/adapter.rs:53`).
- Preuve test : `consume_before_terminal_and_retire_before_consume_are_typed`
  (`tests/m11_6_host_lifecycle.rs:917`) — les deux inversions d'ordre sont des erreurs typées.

### C3 — borne vivante

- `sessions_en_attente` : `src/host.rs:142` (sessions que l'adaptateur détient encore :
  résultats terminaux non consommés/notification due + sessions vivantes).
- Borne assertée : `assert_bounded` (`src/host.rs:157`) — appelée à chaque `submit`,
  `advance_session`, chaque tour de `drain_ready` et chaque `retire` ; le test grand format
  la re-vérifie après **chaque** pas (`tests/…:421` et suivants) avec les inégalités
  explicites `retained ≤ en_attente` et `retained_tasks ≤ en_attente × plan_steps`.
- Compteurs retombés à zéro : affirmés à la fin de chaque wave et en fin de test
  (`tests/…:571-574`, `tests/…:608-610`).

### C4 — traitement de `reclaimed == false`

- Boucle : `CloverSessionAdapter::retire` (`src/adapter.rs:331`) — après une tentative à
  `reclaimed: false`, le résultat rendu est **conservé** (`last_result`, `src/adapter.rs:350`,
  revérifié identique en session et état à `src/adapter.rs:388`), l'exécuteur **propriétaire**
  est conduit (`run_diffusion_one` : `src/adapter.rs:379` ; le flush `Idle` délivre la
  notification différée), puis la réclamation est retentée, jusqu'à `reclaimed: true`
  (garde `MAX_RETIRE_ATTEMPTS`, `src/adapter.rs:93`). Aucun batch-purge dans la boucle.
- Résultats typés exposés : `RetireOutcome { reclaimed_attempts, result_state, deferred,
  deferred_flushes }` (`src/adapter.rs:53`) ; compteurs hôte `deferred_retires`,
  `reclaim_retries`, `deferred_flushes` (`src/host.rs:39`).
- Preuves : `cancel_without_executor_defers_then_owner_flush_reclaims` (`tests/…:638`),
  `forced_cleanup_failure_keeps_result_and_retries` (`tests/…:702`, wrapper
  `FailingResetBackend` dont `reset_session` échoue N fois, `tests/…:94`), et 20 sessions
  mélangées dans `mixed_load_200_sessions`.

### C5 — chemins d'annulation

- Préféré, emportant l'adaptateur : `cancel` (`src/host.rs:279`) →
  `cancel_with_executor` (`src/adapter.rs:271`) → notification synchrone → retire immédiat
  (essayé 1 fois) ; prouvé par `cancel_with_executor_reclaims_on_first_attempt`
  (`tests/…:676`) et les sessions `CancelWithExecutor*` du grand test.
- Différé : `cancel_without_executor` (`src/host.rs:290`, `src/adapter.rs:287`) → retire
  `reclaimed: false` → flush propriétaire → reprise ; prouvé par les sessions
  `CancelDeferredQueued` du grand test (`attempts ≥ 2`, différé) et par
  `cancel_without_executor_defers_then_owner_flush_reclaims`.
  Cas annulation **en cours d'exécution** : le pas propriétaire qui observe le token délivre
  la notification (C5), donc le retire réclame dès la première tentative — assertion
  explicite `CancelDeferredMidRun` (`tests/…:500`).
- Le chemin préféré est celui utilisé par le host dès que l'adaptateur est joignable
  (`cancel` est l'API primaire ; `cancel_without_executor` est explicitement documenté comme
  n'étant exposé que pour prouver la reprise différée).

### C6 — interdits persistants

- Le doc de crate (`src/lib.rs:1-50`) nomme explicitement ce que l'hôte n'est pas
  (pas de serving, pas de long-running, pas de rétention validée production) ;
  aucun nom, doc ou test du crate ne revendique l'un de ces qualificatifs.

## C. Arêtes ordonnanceur↔exécuteur côté résidence

- File **Transfer** sur le graphe partagé du `ScheduledRuntime` :
  `stage_transfer` (`src/host.rs:370`) soumet le `TaskSpec` Transfer et enregistre les
  chunks d'octets réels (`CloverExpertCache::load_tasks`) comme payload de l'adaptateur ;
  `run_transfer_queue` (`src/host.rs:392`) la pilote avec `TaskExecutor` de
  l'adaptateur (`src/adapter.rs:497`, `&mut` : `src/adapter.rs:510`) — exécution des
  chunks via le cache partagé (`src/adapter.rs:451`), id inconnu = erreur typée
  (`QueueFailure::UnknownTask`, `src/adapter.rs:46`), `discard` libère le payload.
- File **Prefetch** + arête de dépendance : `stage_prefetch_block` (`src/host.rs:412`)
  soumet via le vrai `CloverExpertLoadSchedule::submit_block` (graph de résidence du host) ;
  `stage_block_compute` (`src/host.rs:436`) soumet la tâche Compute consommatrice avec
  `TaskSpec::depends_on` **sur le `TaskId` rendu par `submit_block`**. Observations
  d'ordonnancement dans `prefetch_task_is_dependency_of_consuming_compute_task`
  (`tests/…:752`) : `dependencies == [load_task]`, état `Blocked`, refus de
  `start_next(Compute)` (`src/host.rs:462`) tant que le prefetch n'est pas `Completed`,
  puis `Ready` et démarrage autorisé.
- Arête **inter-planes** (un pas de *diffusion* comme dépendance d'une tâche prefetch) :
  **livrée**. Le graphe unifié #37 est integrated dans cette branche
  (`crates/claymore-runtime/src/scheduled.rs`, `src/diffusion.rs`) ; la dépendance
  `TaskSpec::depends_on` porte le `TaskId` du graphe partagé, et la preuve est
  `diffusion_to_transfer_to_prefetch_to_compute_is_one_executable_chain`
  (`tests/m11_6_host_lifecycle.rs:786`) : un pas de diffusion, puis transfer,
  puis prefetch, puis compute s'exécutent **dans cet ordre** sur le graphe unique,
  la tâche compute restant `Blocked` tant que le prefetch n'est pas `Completed`,
  puis `Ready` et exécutée. Aucun shim, aucune conversion d'identifiant : un seul
  `TaskId` pour les deux plans.

## D. Plan de la stratégie requête (request plane)

`CloverRequestStrategy` (`src/strategy.rs:126`, `impl GenerationStrategy` :
`src/strategy.rs:178`) exécute la vraie admission de résidence Clover : décode les experts
déclarés (`encode_admission_request`, `src/strategy.rs:47`), construit les **vraies** tâches
d'octets (`CloverExpertCache::load_tasks` sur le `CloverLoadPlan` réel, `src/strategy.rs:139`)
et les réside avec le cache partagé (`ensure_resident`, `src/strategy.rs:157`) ; rend le
résumé typé `CloverAdmissionSummary` (comptes + octets, `src/strategy.rs:26`). L'emprunt du
`RefCell` du cache est strictement confiné à `admit` — jamais tenu à travers un appel
d'ordonnanceur.

## E. Matrice de tests et compteurs observés

`cargo test -p claymore-host-clover --locked` (debug) — **9 tests, 0 échec, exit 0** ; le
fichier complet s'exécute en **1,52 s** (bien sous 60 s).

| Test | Coverage | Résultat |
|---|---|---|
| `diffusion_to_transfer_to_prefetch_to_compute_is_one_executable_chain` (`tests/…:786`) | arête inter-planes sur le graphe unifié #37 : diffusion → transfer → prefetch → compute, dépendance `depends_on` satisfaite, `Blocked`→`Ready`, ordre d'exécution vérifié | ok |
| `mixed_load_200_sessions` (`tests/…:317`) | 200 sessions + 8 re-run : complétions propres, annulations `cancel_diffusion_with_executor` (file + mid-run), annulations `cancel_diffusion` (file → `reclaimed == false` → flush propriétaire → reprise ; mid-run), échecs de cleanup forcés (10 sessions, `fails = 1 + index % 3`) avec retry, une arête prefetch→compute entrelacée, requêtes d'admission ; bornes C3 après **chaque** pas ; batch-reclaim vide à chaque wave ; second retire = `Err(Diffusion(UnknownSession))` typé au bord runtime **et** `UnknownSession` au bord host ; déterminisme octet-à-octet par combinaison, avant et après la charge | ok |
| `cancel_without_executor_defers_then_owner_flush_reclaims` | C5 différé + C4 (résultat conservé, `deferred`, `attempts ≥ 2`) | ok |
| `cancel_with_executor_reclaims_on_first_attempt` | C5 préféré : retire immédiat (`attempts == 1`) | ok |
| `forced_cleanup_failure_keeps_result_and_retries` | cleanup échoue 2× : `attempts == 3`, `deferred_flushes == 2`, erreur de erreur de cleanup purgée du snapshot final (`result.error == None`) | ok |
| `prefetch_task_is_dependency_of_consuming_compute_task` | arête `depends_on(submit_block TaskId)`, `Blocked`→`Ready`, refus de `start_next(Compute)` avant `Completed`, experts résidents dans le cache partagé | ok |
| `transfer_queue_executes_chunks_and_types_unknown_tasks` | chunks exécutés via le cache, `UnknownQueueTask` typé remonté en `ExecutionOutcome::Failed`, `discard` libère le payload | ok |
| `admission_requests_run_real_residency_on_the_request_plane` | vraie admission (miss puis hits, octets transférés = planifiés), payload invalide = échec typé de requête | ok |
| `consume_before_terminal_and_retire_before_consume_are_typed` | ordre C2 imposé par le type | ok |

Compteurs du run `mixed_load_200_sessions` (debug, observés via instrumentation temporaire
retirée) :

```text
sessions_submitted = 208   sessions_completed = 176   sessions_cancelled = 32   sessions_failed = 0
retires = 208   deferred_retires = 20   reclaim_retries = 30   deferred_flushes = 30
max_retained_sessions = 10  (≤ 10 sessions_en_attente par wave)
max_retained_tasks = 75     (≤ 10 × 10 étapes de plan)
queue_tasks_completed = 1   plan_steps = 10
compteurs finaux : retained_diffusion_sessions = 0, retained_diffusion_tasks = 0, sessions_en_attente = 0
```

## F. Commandes exécutées et codes de sortie

| Commande | Exit |
|---|---|
| `cargo fmt --all -- --check` | 0 |
| `cargo test -p claymore-host-clover --locked` | 0 (9 tests passés) |
| `cargo test -p claymore-runtime --locked` | 0 (18 tests + 1 doctest passés) |
| `cargo test --workspace --all-targets --locked` | 0 (31 suites, 508 tests passés, 0 échec, 17 ignorés — harnais gated sur checkpoint réel) |
| `mkdir -p /tmp/claymore-cuda-stub && cc -shared -fPIC ci/cuda-driver-stub.c -o /tmp/claymore-cuda-stub/libcuda.so` | 0 |
| `RUSTFLAGS="-L native=/tmp/claymore-cuda-stub" cargo clippy --locked --workspace --all-targets --all-features -- -D warnings` | 0 |

Aucune exécution nécessitant un vrai `libcuda` ; le feature `cuda-driver` n'est jamais activé.

## G. Ce qui reste à faire

- **L'arête inter-planes est livrée** (§C) : la branche intègre le graphe unifié
  #37 et la chaîne diffusion → transfer → prefetch → compute est prouvée par
  `diffusion_to_transfer_to_prefetch_to_compute_is_one_executable_chain`.
- **Rebase sur `main` après fusion de #58 et #59 par le propriétaire.** Cette
  branche est actuellement basée sur le head de #58 (`11f790b`) et intègre le
  graphe unifié #37 ; le rebase sur `main` ne peut être exécuté qu'après la
  fusion effective de #58 puis #59, conformément à la mission.
- Le contrat C1–C6 reste **normatif et non validé en production** (C6) :
  serving, longue durée et rétention validée en production restent hors scope.
- L'hôte utilise le checkpoint **synthétique** déterministe (`tiny_clover_config`) ;
  aucune campagne sur le checkpoint réel 69 GiB n'est faite ici (hors mission,
  CPU uniquement et sans VRAM).
