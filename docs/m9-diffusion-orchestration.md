# M9 — Orchestration de diffusion modulaire commune

## Objectif

M9 introduit un cycle d'orchestration commun pour les générations de diffusion par blocs. Le runtime pilote le séquencement et la durée de vie des étapes ; les adaptateurs de modèles exécutent le calcul. Ce jalon ne charge pas de poids, ne construit pas de canvas Gemma et n'implémente pas les opérations propres à Clover.

## API livrée

Le module `claymore_runtime::diffusion` expose :

- `DiffusionPlan` : plan immuable et validé, ordonné par blocs.
- `DiffusionStep` : `PrepareBlock`, `Denoise`, `ValidateBlock`, `CommitBlock`.
- `DiffusionExecutor` : frontière d'exécution implémentée par l'adaptateur de modèle. `execute_step`
  retourne un `DiffusionStepOutcome` (`Executed` ou `Skipped`) et une erreur typée `DiffusionStepError`
  (issue #34) : `Retryable` (aucun effet durable, rejouable sous politique), `BlockRejected`
  (rejet explicite du bloc, `ValidateBlock` uniquement — le bloc ne sera jamais committé), `Fatal`
  (sans reprise). La séparation préparation → débruitage → validation → finalisation est le contrat
  de phases : le rejeu n'est jamais autorisé sur `CommitBlock` (frontière non idempotente) et un
  rejet hors validation est reclassé `Fatal`. `on_session_end` retourne un
  `Result` : un échec de libération est une information, pas un détail local. L'adaptateur expose
  aussi son identité d'instance (`adapter_instance_id`, émise une fois à la construction via
  `AdapterInstanceId::new()`) et son contrat de cycle de vie (`accepts_new_session`) : un adaptateur
  qui se ferme à `on_session_end` (Clover, Gemma) y répond `false`, et l'orchestrateur refuse alors
  tout ré-enregistrement (`ExecutorInstanceSealed`).
- `AdapterInstanceId` : identité process-unique d'une instance d'adaptateur, émise une fois à la
  construction et stockée dans l'instance. Elle survit au déplacement de l'instance ; une instance
  neuve allouée à l'adresse d'une instance détruite reçoit une identité neuve. Ce n'est jamais une
  adresse mémoire.
- `DiffusionExecutorKey` : clé émise par `DiffusionOrchestrator::register_executor(&adapter)` pour
  une **instance** d'adaptateur précise (appariée par `AdapterInstanceId`, pas par adresse),
  namespaceée par orchestrateur, valable pour une seule session, retirée à la réclamation de cette
  session. Une instance fermée ne peut pas être réenregistrée pour une nouvelle génération.
- `DiffusionTaskId` : identité typée des tâches d'étape du scheduler de diffusion ; elle n'est pas
  interchangeable avec `claymore_scheduler::TaskId` de la file requêtes.
- `DiffusionOrchestrator` : admission, dépendances, progression, annulation, notifications terminales
  et propagation des erreurs.
- `DiffusionSessionSnapshot`, `DiffusionMetrics`, `DiffusionReclaimReport` : état observable sans
  exposer de tenseurs ni de buffers. Les métriques comptent les sessions, étapes
  (commencées/terminées/sautées/échouées/annulées), blocs soumis/committés/en attente, échecs de
  nettoyage et annulations ; elles mesurent également le temps passé dans l'exécuteur par phase
  (préparation, débruitage, validation, commit). `retained_sessions()` et `retained_tasks()` exposent
  l'état d'orchestration retenu, borné par `reclaim_closed_sessions()`.

## Invariants

1. Chaque bloc suit strictement préparation → une ou plusieurs itérations de débruitage → validation → commit.
2. Les blocs d'un plan sont traités dans l'ordre croissant de leur identifiant.
3. Les étapes d'une session forment une chaîne de dépendances dans le graphe de tâches du `Scheduler` (graphe partagé avec les requêtes et les files transfert/prefetch depuis l'issue #37). `ScheduledRuntime` expose une façade pour soumettre, exécuter et annuler ces sessions avec la même configuration validée que le scheduler des requêtes/transferts. À priorité égale, la rotation inter-sessions est équitable (issue #33) : les premières étapes suivent l'ordre d'admission, puis chaque étape effectivement terminée renvoie son successeur en fin de file prête ; les sessions admissibles s'entrelacent donc étape par étape et aucune ne monopolise la file jusqu'à sa terminaison. L'ordre du scheduler reste priorité décroissante puis FIFO par arrivée dans la file prête ; une session terminée, échouée ou annulée quitte immédiatement la rotation.
4. Le scheduler dédié ne transporte que des identifiants et des dépendances. Les tenseurs, buffers, événements CUDA et poids restent possédés par les couches d'exécution et de mémoire.
5. L'annulation est coopérative et observée aux frontières d'étapes. Une étape en cours n'est pas déclarée annulée avant le retour de l'exécuteur.
6. Une erreur d'étape échoue la session et le scheduler annule les étapes dépendantes restantes.
7. Le module ne suppose ni moteur autoregressif token-par-token, ni graphe identique entre Gemma et Clover.
8. **Liaison session↔exécuteur** : une clé est émise pour une instance d'adaptateur (identité
   `AdapterInstanceId` émise à la construction, pas une adresse) et pour l'orchestrateur qui l'a
   émise. `run_one` et `cancel_with_executor` revalident à chaque appel que la clé est connue ici et
   qu'elle est associée à l'instance passée en paramètre ; une étape ou une notification terminale
   d'une session ne peut donc jamais atteindre un adaptateur étranger (`AdapterBindingMismatch`,
   `UnknownExecutor`). L'appariement est robuste aux pièges de l'adresse : une instance déplacée
   garde sa clé ; une instance neuve allouée à l'adresse d'une instance détruite n'hérite jamais de
   la clé de la détruite. Une instance ne peut détenir qu'une seule clé vivante
   (`ExecutorAlreadyBound`).
9. **Une clé = une session ; une instance = une génération selon son contrat** : la clé est retirée
   quand l'état de sa session est réclamé et ne peut plus rien exécuter ni recevoir. Ensuite, selon
   `accepts_new_session` : une instance au cycle de vie refermé à `on_session_end` (Clover, Gemma)
   est refusée définitivement au ré-enregistrement (`ExecutorInstanceSealed`) — une nouvelle
   génération exige une instance neuve, qui reçoit une clé neuve ; une instance dont l'état de
   requête est réellement réutilisable peut être réenregistrée sous une clé fraiche.
10. **Notification terminale** : livrée à l'adaptateur propriétaire, jamais à un autre ; conservée
    tant qu'elle échoue et `reclaim_closed_sessions` refuse alors de réclamer la session (le nettoyage
    d'un adaptateur doit donc être idempotent et retentable) ; vidée en ordre croissant d'identifiant
    de session.
11. **Frontière d'identifiants** : l'API publique de la diffusion ne retourne et n'accepte que
    `DiffusionSessionId`, `DiffusionTaskId` et `DiffusionExecutorKey`. Aucun `TaskId` brut du scheduler
    de diffusion ne sort du runtime — l'accès au `Scheduler` dédié n'existe qu'en test interne — donc
    un identifiant de tâche de diffusion ne peut pas être présenté à `ScheduledRuntime::cancel_queued`.
    Les deux compteurs internes restent numériquement confondus (chacun démarre à 1) : les rendre
    disjoints fait partie du graphe unifié (issue #37), pas de ce contrat.

## Exécution

Créer un `DiffusionPlan`, soit construire `DiffusionOrchestrator` avec la configuration du scheduler, soit utiliser `ScheduledRuntime::submit_diffusion` / `run_diffusion_one` / `cancel_diffusion` comme façade. L'adaptateur implémente `DiffusionExecutor::execute_step` et `on_session_end`.

Chaque instance d'adaptateur est d'abord déclarée par `register_executor(&adapter)`, qui retourne la `DiffusionExecutorKey` à utiliser ensuite. `submit` exige cette clé, et chaque appel à `run_one(key, adapter)` lui rend la **même instance** adaptateur : l'orchestrateur vérifie la liaison par `AdapterInstanceId` — l'instance peut avoir été déplacée, elle garde sa clé ; une instance différente, y compris allouée à l'adresse d'une instance détruite, est refusée (`AdapterBindingMismatch`), comme une clé émise par un autre orchestrateur (`UnknownExecutor`). Chaque appel exécute au plus une étape prête de la session liée à cette clé ; l'appelant peut ainsi rendre la main entre étapes, inspecter `session`/ `metrics`, ou demander une annulation via `cancel`/ `cancel_diffusion`/ `cancel_with_executor`/ `CancellationToken`. Quand aucune session liée à la clé n'est prête, `run_one` retourne `Idle` : une session en attente n'est jamais exécutée par l'adaptateur d'une autre.

`execute_step` retourne `DiffusionStepOutcome::Executed` ou `Skipped`. Un pas réellement exécuté est compté et le bloc avance ; un pas sauté clôture la tâche sans exécuter de travail effectif, ne fait progresser aucun bloc et n'émet pas de notification terminale.

L'orchestrateur est synchrone et reste confiné au thread propriétaire du scheduler. Il n'enqueue pas de kernels et ne prétend pas que le retour d'une mise en file CUDA constitue une fin de calcul : l'adaptateur doit retourner uniquement lorsque la frontière d'étape est sûre.

## Décision d'architecture — graphe de tâches unifié

Depuis l'issue #37, la diffusion partage **exactement un** graphe de tâches `Scheduler` avec les requêtes opaques et les files transfert/prefetch : un espace d'identifiants, une relation de dépendance, un dispatch. La façade `ScheduledRuntime` (`submit_diffusion` / `run_diffusion_one` / `cancel_diffusion`) valide cette unicité (`graph_identity`) ; une session soumise hors de ce graphe est refusée. Une étape de diffusion n'est jamais interprétée comme une requête sans payload : le domaine se distingue par le type de tâche, pas par la file.

Conséquences explicites : l'ordonnancement est global entre requêtes et diffusion (priorité décroissante puis FIFO par arrivée dans la file prête) ; la fenêtre de prefetch est partagée ; les dépendances croisées sont exprimables dans le sens documenté — une tâche de transfert ou de requête peut dépendre d'une étape de session, dont `session_tasks()` fournit les identifiants dès l'admission (avant toute exécution). Le contrôle d'une tâche de diffusion via l'API requête reste refusé (`DiffusionStepOnRequestApi`) et la liaison session↔exécuteur (invariant 8) n'est pas affaiblie par le partage du graphe.

Historique : cette section documentait la seconde instance de `Scheduler` provisoire introduite à M9 avant #37 ; elle n'existe plus. La séparation des identifiants à la frontière API, elle, subsiste : le domaine diffusion ne manipule et n'expose que des `DiffusionTaskId`, et aucun `TaskId` brut ne sort de `ScheduledRuntime`.

À priorité égale, la rotation inter-sessions est équitable (issue #33) : la chaîne complète est pré-admise, mais chaque étape terminée renvoie son successeur en fin de file prête (`Scheduler::requeue_ready_last`). Un hôte qui pilote la rotation à l'équité (`DiffusionOrchestrator::ready_steps`, puis la session propriétaire de la tête) obtient un entrelacement déterministe A,B,C,A,B,C… ; la priorité relative reste strictement antérieure au FIFO. Les tests `tests/issue_33_fair_round_robin.rs` épinglent alternance à deux sessions, absence de starvation à trois sessions, priorité conservée, retrait propre après échec/annulation, liaison adaptateur/session préservée sous entrelacement, et déterminisme de la séquence de résultats.



## Cycle de vie et reprise

Une session suit les états `Queued → Running → Completed | Failed | Cancelled`. Les étapes d'un plan sont pré-admises comme une chaîne de dépendances ; une seule étape prête est exécutée par appel à `run_one`. Un bloc n'est compté comme terminé (`blocks_completed`) que si son `CommitBlock` a retourné `Executed` : les pas annulés, échoués ou sautés ne produisent jamais de bloc fantôme, même lorsque l'adaptateur a déjà écrit un cache auxiliaire.

La terminaison suit un ordre strict : `on_session_end(session_id, outcome)` est appelée sur l'adaptateur **propriétaire** de la session, puis la session devient récupérable. L'adaptateur doit être capable d'exécuter cette terminaison après un `execute_step` en échec comme après une annulation, et doit détruire l'état de la session même si son appel retourne `Err` — il ne peut pas compter sur un second appel pour libérer ses ressources.

Une notification qui échoue n'est pas perdue : `cleanups_failed` est incrémenté et le résultat partiel (`outcome`, `failure`) reste lisible. La session reste alors **rétenue** et `reclaim_closed_sessions` la signale à chaque passage dans `deferred_terminal_notification` jusqu'à ce qu'une nouvelle livraison réussisse. Ce report est borné par l'hôte : l'ordonnanceur ne relance aucune livraison de lui-même, et la session est libérée dès que la clé et l'adaptateur propriétaires sont présentés à nouveau (`run_one` rejoue la notification), puis récupérée. Les sessions fermées dont la notification est livrée sortent de la rétention au premier `reclaim_closed_sessions()`.

L'annulation est coopérative : avant une étape, elle empêche son exécution ; si elle est demandée pendant l'appel de l'exécuteur, l'étape réussie est comptabilisée puis l'annulation est observée à la frontière suivante. Une session annulée avant son premier pas ne déclenche aucun pas effectif. Une erreur marque la session `Failed` et empêche l'exécution des étapes dépendantes, qui sont comptées comme annulées. Les sessions indépendantes restent exécutables, sur leurs propres clés.

**Reprise :** M9 ne fournit pas de reprise d'une session terminale ni de rollback des effets déjà réalisés par un adaptateur. Après échec ou annulation, le client peut soumettre une nouvelle session avec un nouveau plan ; la stratégie de reprise, la reconstruction de l'état du modèle et l'idempotence des étapes sont à la charge de l'adaptateur et ne sont pas garanties par le cœur commun.

**Rejeu d'étape (`DiffusionRetryPolicy`, issue #34) :** c'est le seul mode de reprise du cœur, et il reste dans le processus, la session et l'adaptateur d'origine. Une étape qui échoue avec `DiffusionStepError::Retryable` peut être rejouée sur le même `DiffusionTaskId` tant que le budget (`max_retries_per_step`, capturé à `submit`, 0 = comportement d'origine) n'est pas épuisé. Le rejeu est refusé : après une extinction de session (le successeur est déjà `Cancelled`), sur `CommitBlock` (frontière non idempotente), sur `BlockRejected` (décision de validation, pas une panne), et sur `Fatal`. La reprise est déterministe : `run_one(key, adapter)` rejoue l'étape en attente avant toute nouvelle sélection, sans empiéter sur le reste du graphe ; l'annulation est vérifiée avant le rejeu. En cas de rejet explicite (`BlockRejected` à `ValidateBlock`), la session termine `Failed` immédiatement, le bloc n'est jamais committé, et la métrique `blocks_rejected` le distingue des pannes (`steps_failed`).

## Télémétrie CPU

Les compteurs sont déterministes pour une séquence donnée : sessions soumises/terminées/échouées/annulées, sessions fermées encore retenues (`retained_sessions()`, `retained_tasks()`), étapes commencées/terminées/échouées/annulées/sautées, notifications terminales échouées (`cleanups_failed`), blocs soumis, commités et toujours dus, rejeux accordés (`steps_retried`) et rejets de bloc explicites (`blocks_rejected`, issue #34). Un rejeu n'incrémente pas `steps_started` (le scheduler ne redémarre pas la tâche) et ne compte jamais deux fois dans `steps_failed` (l'épuisement du budget est l'échec définitif de l'étape) ; les durées `*_duration_ns` cumulent en revanche chaque tentative, qui est du temps d'exécuteur réel. Une étape en attente annulée par l'annulation d'une session est comptée dans `steps_cancelled` ; les étapes dépendantes annulées à la suite d'un échec sont également comptées. Une étape qui a réussi avant l'observation de l'annulation reste comptée comme terminée. `steps_skipped` ne se confond jamais avec `steps_completed` : un pas sauté n'est du travail effectif ni pour les étapes, ni pour les blocs. `cleanups_failed` cumule les échecs d'`on_session_end`, y compris ceux des adaptateurs sans état, et n'est jamais remis à zéro implicitement. `blocks_completed` ne compte que les `CommitBlock` réellement exécutés : une session annulée ou échouée n'y ajoute jamais de bloc. `blocks_pending` est une jauge calculée à la lecture : blocs non committés appartenant aux sessions non terminales ; les blocs d'une session échouée ou annulée ne restent pas « en attente ».

Les durées `*_duration_ns` sont des mesures monotones du seul appel `DiffusionExecutor::execute_step`, classées par phase. `execution_duration_ns` est leur somme. Elles excluent l'attente dans le scheduler et le temps de préparation du scheduler ; elles sont diagnostiques, non déterministes entre exécutions et ne pilotent ni l'ordre des tâches ni les transitions. Aucun compteur VRAM, CUDA ou GPU n'est synthétisé par ce module.

## Diagramme de séquence

```mermaid
sequenceDiagram
    participant Client
    participant Orchestrator
    participant Scheduler
    participant Adapter as DiffusionExecutor
    Client->>Orchestrator: register_executor(&adapter)
    Orchestrator-->>Client: DiffusionExecutorKey
    Client->>Orchestrator: submit(plan, cancellation, priority, key)
    Orchestrator->>Scheduler: submit chained step tasks (DiffusionTaskId)
    Orchestrator-->>Client: session_id
    loop Une étape prête à la fois, pour cette clé
        Client->>Orchestrator: run_one(key, &mut adapter)
        Orchestrator->>Orchestrator: vérifier clé + instance (AdapterInstanceId, pas une adresse)
        Orchestrator->>Scheduler: start_next(Compute) de la session liée
        Scheduler-->>Orchestrator: task_id
        Orchestrator->>Adapter: execute_step(step)
        Adapter-->>Orchestrator: Executed / Skipped / DiffusionStepError
        alt étape exécutée
            Orchestrator->>Scheduler: complete(task_id)
            Orchestrator->>Orchestrator: actualise progression et métriques
            Orchestrator->>Scheduler: requeue_ready_last(successeur) (fairness #33)
        else étape sautée
            Orchestrator->>Scheduler: complete(task_id)
            Orchestrator->>Orchestrator: steps_skipped, aucun bloc avancé
        else Retryable et budget disponible (hors Commit)
            Orchestrator->>Orchestrator: pending_retry ; steps_retried += 1 ; tâche reste Running
            Orchestrator-->>Client: StepRetryScheduled (le prochain run_one rejoue la même étape)
        else BlockRejected à ValidateBlock
            Orchestrator->>Scheduler: fail(task_id) ; annule les dépendants
            Orchestrator->>Orchestrator: blocks_rejected += 1 ; le bloc ne sera jamais committé
        else erreur définitive (Fatal / budget épuisé)
            Orchestrator->>Scheduler: fail(task_id)
            Orchestrator->>Scheduler: annule les dépendants
        end
        Orchestrator-->>Client: outcome + snapshot consultable
    end
    Orchestrator->>Adapter: on_session_end(session_id, outcome)
    Adapter-->>Orchestrator: Ok ou erreur (rétention + retry si erreur)
    Client->>Orchestrator: reclaim_closed_sessions()
    Orchestrator-->>Client: reclaimed + deferred_terminal_notification, clé retirée
```

## Propriété et synchronisation

- L'orchestrateur possède les snapshots, plans, index de tâches, jetons d'annulation et la table des clés d'exécution ; le scheduler dédié possède l'état des tâches et leurs dépendances.
- Une clé est un droit d'exécution, pas un état : elle n'est ni copiable ni fabriqué hors de `register_executor`, elle n'ouvre qu'une session à la fois, et elle est retirée par `reclaim_closed_sessions()`. Une session en cours ne peut pas être transvasée sur une autre clé. Après réclamation, le ré-enregistrement d'une instance est gouverné par son contrat (`accepts_new_session`) : une instance fermée à `on_session_end` (Clover, Gemma) est refusée pour toujours (`ExecutorInstanceSealed`) et la génération suivante doit créer une instance neuve ; seule une instance dont l'état de requête est réutilisable reçoit une clé fraiche.
- La rétention est bornée : sessions et index de tâches ne survivent à la terminaison que le temps de livrer `on_session_end` puis d'un `reclaim_closed_sessions()`. Une notification en échec est la seule raison de retenir au-delà, et elle reste visible (`retained_sessions()`, `deferred_terminal_notification`) tant que l'hôte ne la résout pas. Aucun délai ni borne interne n'est inventé par le cœur ; la politique de purge des sessions fermées non récupérées est suivie à l'issue #36.
- Les poids, tenseurs, buffers, événements CUDA et états spécifiques du modèle restent possédés par l'adaptateur et les services mémoire/exécution.
- Le scheduler et l'orchestrateur restent synchrones et confinés au thread propriétaire ; aucun contrat `Send`/`Sync` ou exécution parallèle n'est promis.
- L'adaptateur ne doit retourner `Executed` qu'après que l'étape bornée est sûre à considérer comme terminée, y compris après synchronisation du travail device éventuel. `on_session_end` est idempotente du point de vue de l'appelant : elle peut être rejouée après un échec, et doit être sans effet si l'état de la session est déjà détruit.
- Le cœur M9 ne réalise aucune allocation GPU, copie, kernel ou chargement de checkpoint.

## Validation

Les tests unitaires et d'intégration CPU couvrent la validation du plan, l'ordre multi-blocs, le FIFO inter-sessions, l'isolation des échecs, la propagation d'échec, l'annulation avant admission et à une frontière sûre, la progression des blocs après commit, l'absence de bloc compté pour un pas sauté ou annulé, la liaison session↔exécuteur (refus d'adaptateur étranger, de clé étrangère, de clé retirée et de double clé vivante ; instance déplacée acceptée, instance neuve à adresse recyclée refusée), le refus de ré-enregistrer une instance fermée (`ExecutorInstanceSealed`, testé avec l'adaptateur Clover réel et avec un adaptateur de test à cycle refermé), le routage de la notification terminale à l'adaptateur propriétaire seul, le report et la relance d'une notification en échec avec libération unique, le retrait de la clé à la récupération, la séparation des espaces d'identifiants de tâches, la rotation équitable inter-sessions (issue #33 : alternance A/B/C déterministe, absence de starvation, priorité conservée, retrait propre après échec/annulation — `tests/issue_33_fair_round_robin.rs`), le contrat d'erreur typée et le rejeu borné (issue #34 : `Retryable` rejoué sur la même tâche et la même instance, `BlockRejected` accepté seulement à `ValidateBlock` et jamais committé, rejeu refusé après extinction de session ou hors phase de préparation, épuisement du budget, absence de double comptage — `tests/issue_34_strategy_contract.rs`), le durcissement des invariants d'index et de rétention (issue #38 : rollback d'admission partielle purgé du graphe partagé — ni traces `Cancelled` ni fuites dans les curseurs d'événements d'annulation, identités retirées après récupération refusées, cohérence index/graphe sous charge longue déterministe, bornitude de la rétention sous churn — `tests/issue_38_orchestration_hardening.rs`), et les compteurs et durées par phase. Les tests CPU sont indépendants de CUDA. La validation matérielle RTX 5090 n'est pas un gate M9, car cette phase ajoute uniquement le contrôle de flux et des contrats CPU.
