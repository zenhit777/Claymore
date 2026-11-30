# Issue #36 — Rétention bornée et réclamation des sessions de diffusion : intégration hôte — 2026-11-29

Rapport de validation dédié à l'issue [#36](https://github.com/zenhit777/Claymore/issues/36).
Périmètre strictement CPU, aucun GPU/VRAM, aucun checkpoint réel. Mission TDD : rouge capturé
avant correctif, vert rejoué après, aucune tolérance ni test modifié hors périmètre.

> **Arbitrage architecte retenu — 2026-11-29 (option A).** La frontière publique
> `ScheduledRuntime` est acceptée comme surface **prête pour l'hôte** ; l'absence d'un hôte
> applicatif de sessions de diffusion en production n'est plus un motif de blocage de #36, et
> l'obligation d'intégration est reportée sur
> [#61 — hôte de génération Clover et cycle de vie borné](https://github.com/zenhit777/Claymore/issues/61).
> Voir §H (critères), §J.4 (décision) et §J.5 (**contrat hôte normatif**).
>
> **Ce que ce rapport ne revendique pas**, tant que #61 n'est pas livré et validé : du *serving*,
> du *long-running*, une *rétention validée en production*, ou la présence d'un appelant applicatif
> de `retire_diffusion_session`. Ce qui y est revendiqué, et rien d'autre : une frontière publique
> livrée, testée en intégration, prête à être appelée par l'hôte de #61.

## A. Identification

| Champ | Valeur |
| --- | --- |
| Dépôt / branche / PR | `zenhit777/Claymore` · `fix/issue-36-diffusion-session-retention` · PR dédiée (cible `main`, ouverte, non mergée) |
| SHA de départ | `a8c8d82a57f7b63c1eefcfc025b0818b0e2eeb05` (`main`, merges PR #55 `a12ad0f` et PR #56 `a8c8d82`) |
| Base vérifiée | M11.3 (#50) et M11.4 (#51) mergés dans `main` ; PRs #55/#56 `MERGED`, commits de merge conformes aux références |
| Environnement | WSL2, Ryzen 9 7950X3D, toolchain stable ; aucune allocation GPU |

## B. État initial — défaut reproduit

Le contrat de réclamation existe (`DiffusionOrchestrator::reclaim_closed_sessions`,
`ScheduledRuntime::reclaim_diffusion_sessions`, différé de purge sur notification pending — PR #56),
mais à `a8c8d82` :

1. **Aucun appelant de production** : `grep` sur l'ensemble du workspace ne trouve des appelants que
   dans des tests (`crates/claymore-model-clover/src/executor.rs` §tests,
   `crates/claymore-runtime/tests/*`). Le dépôt ne contient pas encore de binaire de serving ; la
   frontière hôte du dépôt est la façade `ScheduledRuntime` (c'est aussi le niveau où l'issue #36
   exige le test d'intégration).
2. **Aucune garantie rattachant récupération du résultat et purge** : `reclaim_diffusion_sessions()`
   est un batch qui purge *toutes* les sessions fermées notifiées — un hôte qui réclame pour une
   session consommée détruit aussi les résultats des autres sessions fermées non encore lues.
3. **Chemin d'annulation hôte incomplet** : la façade n'exposait pas `cancel_with_executor`, seule
   voie de purge après annulation sans attendre un pas propriétaire.
4. **Compteurs de rétention inobservables** par la façade hôte.

Le défaut exact pointé par la revue Tech-Lead du 2026-11-28 est donc confirmé sur `main` :
« l'API seule ne borne pas la rétention ; sans appelant de production consommant le résultat puis
réclamant, l'accumulation reste possible ».

## C. Tests rouges (TDD, écrits avant le correctif)

Fichier : `crates/claymore-runtime/tests/issue_36_diffusion_retention.rs` — 10 tests d'intégration
`ScheduledRuntime` couvrant les cas A-H du mandat.

Rouge capturé : `docs/audits/logs/issue-36-red-2026-11-29.txt` — 46 erreurs de compilation
E0599/E0432 : `retire_diffusion_session`, `cancel_diffusion_with_executor`,
`retained_diffusion_sessions`, `retained_diffusion_tasks`, `DiffusionRetiredSession` n'existent pas
sur `a8c8d82`. Ce rouge **est** le défaut : la frontière hôte qui appelle effectivement la
réclamation après récupération du résultat n'existe pas dans le code de production.

## D. Correctif

Cycle de vie épinglé (documentation portée dans le code) :

```text
terminaison → notification terminale délivrée → résultat récupéré → réclamation
```

1. `DiffusionOrchestrator::reclaim_session(id) -> Result<DiffusionSessionReclaim, DiffusionError>`
   (`crates/claymore-runtime/src/diffusion.rs`) : réclamation **sélective** par session —
   `Reclaimed` / `DeferredTerminalNotification` / `NotTerminal`, `UnknownSession` typé en erreur.
   Le corps de purge est factorisé (`purge_session`) et strictement identique à celui du batch :
   record de session, plan, entrées de `task_index`, enregistrements terminaux du scheduler
   (`forget_terminal_tasks`), clé d'exécuteur. Aucune sémantique nouvelle : le batch
   `reclaim_closed_sessions` est préservé et re-testé inchangé.
2. `ScheduledRuntime::retire_diffusion_session(session)` (`crates/claymore-runtime/src/scheduled.rs`)
   : **frontière publique prête pour l'hôte** (et seul chemin hôte autorisé de réclamation, §J.5) —
   récupère le snapshot terminal *avant* toute tentative de purge,
   appelle `reclaim_session`, et rend `DiffusionRetiredSession { session, result, reclaimed }`.
   L'ordre récupération-avant-purge est garanti par construction (le snapshot est cloné avant
   l'appel de réclamation et retourné dans tous les résultats).
   - `Ok(None)` : session non terminale — jamais purgée (B).
   - `Ok(Some { reclaimed: true })` : résultat récupéré, tout l'état retiré (A).
   - `Ok(Some { reclaimed: false })` : notification terminale non délivrée (cleanup en échec, ou
     annulation sans exécuteur) — résultat rendu, session conservée, retry possible (D, G).
   - `Err(UnknownSession)` : id inconnu, y compris réclamation répétée (C).
3. `ScheduledRuntime::cancel_diffusion_with_executor(id, executor, adapter)` : façade sur
   `DiffusionOrchestrator::cancel_with_executor` — chemin d'annulation qui délivre la notification
   et purifie le cleanup côté propriétaire, rendant la retraite immédiate (F).
4. `ScheduledRuntime::retained_diffusion_sessions()` / `retained_diffusion_tasks()` : observabilité
   de la rétention au niveau hôte (E).
5. Critère d'acceptation 2 de l'issue — ordre du cycle de vie documenté : doc de
   `cancel_diffusion` (l'annulation sans exécuteur diffère notification donc réclamation jusqu'à un
   `run_diffusion_one` propriétaire ultérieur ou `cancel_diffusion_with_executor`), doc de
   `retire_diffusion_session`, et en-tête du fichier de tests.

**Aucun faux appelant inventé** : `retire_diffusion_session` est une **frontière publique prête pour
l'hôte**, pas un appelant de production. Le dépôt ne contient toujours aucun hôte applicatif de
sessions de diffusion (`claymore-cli` ne fait que `profile`/`device` ; audit §I/§J) ; le cycle de vie
ci-dessus est le chemin que l'hôte de [#61](https://github.com/zenhit777/Claymore/issues/61) devra
suivre, et c'est là qu'il sera prouvé en intégration réelle. Cette limite est rappelée en §H et le
contrat hôte est normalisé en §J.5.

## E. Tests verts

Commande : `cargo test -p claymore-runtime --locked` — journal
`docs/audits/logs/issue-36-green-2026-11-29.txt`, exit 0.

| Suite | Résultats |
| --- | --- |
| `tests/issue_36_diffusion_retention.rs` (10 tests, nouveau) | 10 passed, 0 failed, 0 ignored |
| `tests/m11_4_review_regressions.rs` (P1-P10, inchangés) | 18 passed |
| `tests/diffusion_orchestration.rs` | 5 passed |
| `src/scheduled.rs` + `src/diffusion.rs` (unitaires) | 60 passed |

Couverture par critère (prouvé par test, pas par analyse) :

| Cas du mandat | Test | Résultat |
| --- | --- | --- |
| A récupération avant réclamation | `a_result_is_retrieved_before_reclaim_and_never_lost` | vert |
| B absence de résultat / session vivante / id inconnu | `b_retire_never_purges_a_live_or_unknown_session` | vert |
| C réclamation répétée idempotente | `c_repeated_retirement_is_idempotent_and_keeps_indexes_consistent` | vert |
| D notification en échec : mesurée, pending, deferred, reprise par le bon propriétaire | `d_failed_terminal_notification_defers_retirement_until_owner_retry` + `d_only_the_owning_adapter_can_flush_a_pending_notification` | vert |
| E sessions successives, compteurs bornés | `e_retention_stays_bounded_across_many_host_sessions` (20 sessions ; pic `retained_sessions` = 1, pic `retained_tasks` = 4 = un plan, identique entre rounds précoces et tardifs ; 0 après la dernière retraite) | vert |
| F annulation sans exécuteur, puis avec exécuteur | `f_cancel_without_executor_defers_retirement_until_owner_driven_flush`, `f_cancel_with_executor_delivers_then_retirement_reclaims` | vert |
| G cleanup partiellement en échec, retry exactement une délivrance | `g_partially_failed_cleanup_retries_then_retires_exactly_once` | vert |

Non-régression : `cargo test --workspace --all-targets --locked` exit 0 (toutes suites vertes,
mêmes ignorés qu'avant — uniquement les tests de checkpoint/CGPU épinglés par variable
d'environnement) ; `cargo fmt --all -- --check` exit 0 ; `cargo clippy --workspace --all-targets
--locked` sans nouveau warning (les trois warnings `unused dependency` du manifeste préexistent sur
`main`, vérifié par `git stash`).

## F. Analyse de code (complément, pas preuve)

- `reclaim_session` appelle exactement le même `purge_session` que le batch : pas de dérive
  possible entre les deux voies sur ce qui est nettoyé (sessions, plans, index de tâches,
  snapshots terminaux du scheduler, clé d'exécuteur).
- La purge retire aussi l'entrée `executors` : une clé servie ne survit pas à sa session ; pas de
  fuite de clé dans le flux `register → submit → run → retire` testé en E.

## G. Limites et risques restants

- **Non vérifié** : le comportement d'un hôte applicatif de sessions réel (n'existe pas dans le
  dépôt). Ce qui est prouvé : la frontière publique `ScheduledRuntime` applique la réclamation après
  récupération du résultat, et borne la rétention sur 20 sessions successives (§E) et sur 512
  sessions en charge mélangée (§J.3). L'intégration réelle est **reportée à
  [#61](https://github.com/zenhit777/Claymore/issues/61)**, qui livre l'hôte de génération Clover
  avant M11.6 ; elle doit reprendre le contrat §J.5 sans le modifier.
- **Propriété documentaire, non testée comme fuite** : une clé enregistrée (`register_executor`)
  puis abandonnée sans `submit` reste dans `executors` (aucune session à réclamer). Le flux de
  production documenté ne le fait pas ; un durcissement futur pourrait exposer une libération
  explicite de clé sans session.
- Les tests E bornent `retained_sessions`/`retained_tasks` côté orchestrateur ; la croissance du
  graphe du scheduler de requêtes est gérée par le `prune_cancelled_requests` existant (inchangé).
- Aucune interaction GPU/VRAM/checkpoint dans cette validation.

## H. Critères d'acceptation de l'issue #36 — après l'arbitrage architecte du 2026-11-29

L'arbitrage architecte (**option A retenue**) reformule le critère 1 : la frontière publique
`ScheduledRuntime`, vérifiée par tests d'intégration, est acceptée comme livraison « prête pour
l'hôte » ; l'appelant applicatif est livré par [#61](https://github.com/zenhit777/Claymore/issues/61)
avant M11.6. Aucun critère n'est clos par auto-validation dans ce rapport.

| Critère (#36, version arbitrage) | Statut sur ce HEAD | Preuve |
| --- | --- | --- |
| 1. frontière publique livrée, appliquant récupération → réclamation, prête pour l'hôte | **couvert** — `retire_diffusion_session` est le seul chemin hôte autorisé de réclamation ; **aucun appelant applicatif n'existe dans le dépôt**, et ce n'est pas un motif de blocage depuis l'arbitrage | §C, §D, §E, §I, §J.1, §J.2 |
| 2. ordre du cycle de vie documenté (cancel sans exécuteur diffère notification → réclamation) | **couvert** — docs `cancel_diffusion` / `cancel_diffusion_with_executor` / `retire_diffusion_session`, contrat §J.5 | §D.2, §D.3, §D.5, test F |
| 3. test d'intégration `ScheduledRuntime` multi-sessions avec compteurs bornés | **couvert** — 20 sessions (pics 1/4, indépendants du nombre traité) **et** 512 sessions en charge mélangée | §E test E, §J.3 |
| 4. échec de cleanup garde la notification pending et bloque la réclamation jusqu'au retry du propriétaire | **couvert** | tests D/G (P4/P1c inchangés) |
| 5. contrat de borne hôte documenté (`retained_diffusion_sessions() <= sessions_en_attente`) | **couvert** (documentaire) — §J.5 ; la borne côté orchestrateur est mesurée (§E, §J.3), sa contrepartie hôte est normative pour #61 | §J.5 |
| 6. report explicite de l'obligation d'intégration vers #61 | **couvert** (documentaire) | bandeau d'en-tête, §G, §J.4, §J.6 |

**Ce qui reste explicitement hors de ce rapport et de cette PR** : tout appelant applicatif de
production, toute revendication de serving, de long-running ou de « rétention validée en
production ». Ces affirmations sont interdites tant que #61 n'est pas livré et validé (critère 5 de
l'issue).

Issue #36 laissée **ouverte**, PR non fusionnée : la clôture attend la fusion de #58 **et** la
vérification des cinq conditions inscrites dans l'issue par la revue Tech-Lead.

## I. Mission complémentaire — audit de la frontière hôte et charge prolongée (2026-11-29)

> **Provenance de la date.** Cette section et la §J ont d'abord été publiées avec un en-tête daté
> « 2026-11-30 » (commits `7239d39`, `da3bb0b`). C'est une **erreur de datation** : la totalité des
> commits, des exécutions de tests et des captures de journaux de cette PR est du **2026-11-29**
> (`1390560` 14:34:17 +0100, `7239d39` 14:34:27 +0100, `ac1d2cb` 14:46:27 +0100, `da3bb0b`
> 16:04:06 +0100), soit avant l'arbitrage architecte du même jour. Aucune campagne n'a été
> antidatée ni reportée : l'en-tête est simplement corrigé, les chiffres et les journaux ci-dessous
> sont ceux produits le 2026-11-29.

### Audit de la véritable frontière hôte dans le dépôt

- `grep` des appelants hors tests : `ScheduledRuntime` n'est instancié nulle part en code de
  production ; toutes les utilisations de `DiffusionOrchestrator` dans `claymore-model-clover`
  sont dans `#[cfg(test)]` (`executor.rs:494` `mod tests` et au-delà) ; le CLI
  (`claymore-cli/src/main.rs`) n'utilise que `HardwareProfile` (profile/device). **Aucun hôte
  applicatif de sessions diffusion de longue durée n'existe dans le dépôt.**
- Conséquence, conformément au mandat : aucun faux appelant de production n'a été inventé.
  `ScheduledRuntime` (frontière publique du runtime) **est** le niveau d'intégration minimale
  correct : `retire_diffusion_session` y applique la récupération-avant-purge par construction
  (le résultat est cloné dans le snapshot de retour avant toute tentative de purge ; notification
  terminale non délivrée → `reclaimed: false`, session conservée, reprise par
  `run_diffusion_one`/`cancel_diffusion_with_executor`, exactement-once après retries).
- **Contrat d'intégration de l'hôte** (normatif, §J.5) : après consommation du résultat terminal,
  appeler `retire_diffusion_session(session)` ; si `reclaimed == false`, conduire l'owner
  (`run_diffusion_one`, ou `cancel_diffusion_with_executor` pour une session encore en file) puis
  **retenter la réclamation en conservant le résultat** ; assertion de borne côté hôte
  `retained_diffusion_sessions() <= sessions_en_attente`. Ce contrat n'est pas encore exercé par un
  appelant du dépôt : il est la spécification d'entrée de
  [#61](https://github.com/zenhit777/Claymore/issues/61).

### Test de charge prolongée (vert, pas de défaut trouvé)

`tests/issue_36_diffusion_retention.rs::h_prolonged_mixed_load_keeps_retention_bounded_and_metadata_drains_to_zero`
(commit `1390560`) : 512 sessions consécutives couvrant les quatre formes hôte (terminaison
propre, annulation avec flush exécuteur, annulation différée jusqu'au flush owner, terminaison
dont le cleanup échoue une fois puis réussit), chacune retirée via l'API hôte. À chaque étape :
rétention == 1 session / `PLAN_STEPS` tâches ; les résultats différés restent lisibles de bout
en bout du différé puis sont réclamés après reprise ; compteurs de sessions et de tâches
retombent à **zéro après chaque session** avec `reclaim_diffusion_sessions()` vide (aucun résidu
de métadonnées) ; paires de sessions entrelacées : la borne vaut sessions **vivantes**
(2/`2·PLAN_STEPS`), jamais sessions accumulées ; métriques cohérentes (`sessions_completed=256`,
`sessions_cancelled=256`, `cleanups_failed=128`) ; second retrait après réclamation →
`UnknownSession` typé. La charge n'a révélé aucune fuite : les invariants #36 tiennent sous
charge, le test est une épingle de non-régression (vert direct, aucun correctif requis — pas de
défaut à démontrer en rouge ici, le rouge initial de la frontière reste `3022a91`).

## J. Ré-audit systématique des appelants de la frontière hôte (2026-11-29)

La revue Tech-Lead (à `a4e268f`) statuait que `retire_diffusion_session` n'avait **aucun appelant de
production** et maintenait le critère 1 non satisfait. §I affirmait déjà cette absence ; ce ré-audit
la re-vérifie systématiquement, commande par commande, pour que la conclusion soit reproductible
sans rejouer la revue. Périmètre : HEAD `a4e268f5a90e8de1d6ef684f36363cb15a1d1844`, dépôt complet,
lecture seule, aucune allocation VRAM.

**Depuis, l'architecte a tranché (2026-11-29, option A — §J.4) : cette absence d'appelant est un
constat accepté, pas un défaut de la PR.** Les sections J.1 à J.3 restent la preuve du constat ;
J.4 consigne la décision, J.5 le contrat hôte normatif, J.6 le report vers #61.

### J.1 Inventaire exhaustif des exécutables

`find crates -path '*/src/bin/*.rs'` renvoie trois fichiers, aucun n'est un hôte de sessions :

| Exécutable | Rôle | Frontière runtime touchée |
| --- | --- | --- |
| `crates/claymore-cli/src/main.rs` (112 lignes) | commandes `profile`, `device`, `help` | `claymore_runtime::HardwareProfile` uniquement (import ligne 1) |
| `crates/claymore-model-clover/src/bin/inspect_checkpoint.rs` | inventaire d'un checkpoint Clover | aucun |
| `crates/claymore-model-gemma/src/bin/verify_checkpoint.rs` | inventaire d'un checkpoint Gemma | aucun |

Aucune section `[[bin]]` dans les `Cargo.toml` (les trois exécutables relèvent de la découverte
`src/bin/`) ; le workspace ne contient que onze crates bibliothèque/binaire listées dans
`Cargo.toml`, aucun crate d'applicatif.

### J.2 Frontière publique et appelants

Références vérifiées sur le HEAD de cette branche (les numéros de lignes de la première passe de
l'audit, prise à `a4e268f`, ont été recalculés ; les conclusions sont inchangées).

- Constructeurs `ScheduledRuntime` (`scheduled.rs:90`, `:106`) — `grep -rn
  "ScheduledRuntime::new\|ScheduledRuntime::from_profile" --include='*.rs' crates` :
  `scheduled.rs:487` et `:500` (sous `#[cfg(test)]` ligne **445**),
  `tests/issue_36_diffusion_retention.rs:63`, `tests/m11_4_review_regressions.rs:281`.
  → **zéro appelant hors tests**.
- `retire_diffusion_session` (déf. `scheduled.rs:281`) — `grep -rn
  "retire_diffusion_session" --include='*.rs' crates` : 30 occurrences, dont 5 dans
  `scheduled.rs` (la définition + 4 références de documentation, lignes 51, 219, 237, 253) et 25
  dans `tests/issue_36_diffusion_retention.rs` seul. → **zéro appelant hors tests**.
- Chaîne complète du cycle de vie, toutes méthodes inhérentes au type public `ScheduledRuntime`
  (aucune n'est un ré-export séparé de `lib.rs`) : `register_diffusion_executor`
  (`scheduled.rs:165`), `submit_diffusion` (`:181`), `run_diffusion_one` (`:195`),
  `diffusion_session` (`:203`), `cancel_diffusion` (`:226`),
  `cancel_diffusion_with_executor` (`:239`), `reclaim_diffusion_sessions` (`:254`),
  `retire_diffusion_session` (`:281`), `retained_diffusion_sessions` (`:311`),
  `retained_diffusion_tasks` (`:316`) — ne sont composées par **aucune boucle d'hôte** dans le dépôt.
  (Note de correction : une première version de ce bullet citait `run_diffusion_until`, méthode qui
  **n'existe pas** dans le dépôt, et localisait ces méthodes dans `lib.rs:602-621` ; c'était faux.)
- Aucun binaire de serving : pas de dépendance asynchrone/réseau dans tout le workspace
  (`grep -rn "tokio\|axum\|TcpListener\|warp\|hyper" --include='Cargo.toml' .` → aucune
  occurrence). Le moteur de boucle qui consommerait cette frontière n'existe pas encore ; c'est
  exactement la charge de [#61](https://github.com/zenhit777/Claymore/issues/61) (§J.6).

### J.3 Charge prolongée portée à l'échelle demandée

`h_prolonged_mixed_load_keeps_retention_bounded_and_metadata_drains_to_zero` porte la charge de
200 à **512 sessions** (128 par forme hôte) pour couvrir littéralement « des centaines de
sessions » : à chaque étape rétention == 1 session / `PLAN_STEPS` tâches, les résultats différés
restent lisibles puis sont réclamés après reprise, compteurs retombent à zéro avec
`reclaim_diffusion_sessions()` vide. Journal de la passe complète sur le HEAD de la branche :
`docs/audits/logs/issue-36-green-2026-11-29.txt` (§K, « passe de re-validation documentaire »).

### J.4 Arbitrage de l'architecte : option A retenue (décision close, 2026-11-29)

La version précédente de cette section proposait encore deux options (A « frontière prête pour
l'hôte » / B « critère inchangé, #36 attend l'hôte »). **La décision est prise : l'option A est
retenue par l'architecte le 2026-11-29.** Il ne reste rien à trancher dans cette PR, et la
proposition A/B est supprimée d'ici.

Contenu de l'arbitrage, tel que consigné dans [#36](https://github.com/zenhit777/Claymore/issues/36) :

1. le critère D3 (« appelant de production ») est **modifié explicitement** : l'absence d'un hôte
   applicatif de sessions de diffusion est **constatée** et ne doit **pas** conduire à inventer un
   faux appelant ;
2. la frontière publique `ScheduledRuntime`, vérifiée par les tests d'intégration de §E et §J.3, est
   **acceptée comme livraison séparée « prête pour l'hôte »** ;
3. l'obligation d'intégration réelle est **reportée** à
   [#61](https://github.com/zenhit777/Claymore/issues/61) (hôte de génération Clover, CPU,
   non gated matériel, à livrer avant M11.6) ;
4. la clôture de #36 reste conditionnée aux **cinq** points de l'issue (fusion de #58 + CI/Rust 1.86
   vertes sur le HEAD fusionné, documentation du seul chemin hôte autorisé, contrat de borne côté
   hôte, report tracé vers #61, aucune revendication de serving/long-running/rétention production) ;
5. en conséquence, les sections §H et §I de la revue Tech-Lead du 2026-11-29 qui conditionnaient
   encore la clôture à une décision architecturale sont **sans objet**.

**Ce que l'arbitrage ne change pas** : le périmètre de code de cette PR est inchangé (la revue
demande des corrections documentaires, pas du code) ; #36 reste ouverte ; #58 n'est pas fusionnée ;
aucune revendication de serving, de long-running ou de rétention validée en production n'est
autorisée avant la livraison et la validation de #61.

### J.5 Contrat hôte (normatif — ce que l'hôte de #61 doit respecter)

Ce contrat est la contrepartie normative de la frontière livrée ici. Il sera exercé et prouvé par
l'intégration de [#61](https://github.com/zenhit777/Claymore/issues/61), pas par cette PR.

**C1 — Chemin de réclamation unique.**
`ScheduledRuntime::retire_diffusion_session(session)` (`crates/claymore-runtime/src/scheduled.rs:281`)
est le **seul chemin hôte autorisé** de réclamation d'une session de diffusion. Le batch
`ScheduledRuntime::reclaim_diffusion_sessions()` (`scheduled.rs:254` →
`DiffusionOrchestrator::reclaim_closed_sessions`, `diffusion.rs:1134`) purge **toutes** les sessions
fermées dont la notification a été délivrée : un hôte qui a encore des résultats non consommés **ne
doit pas** l'appeler, sous peine de détruire le résultat terminal d'une autre session. Aucun autre
call site de purge n'est autorisé depuis l'hôte.

**C2 — Ordre du cycle de vie.** Le chemin d'une session terminale est, dans cet ordre strict :

```text
1. terminaison            (Completed / Failed / Cancelled — dernier pas propriétaire exécuté)
2. notification terminale délivrée   (on_session_end sur l'adaptateur propriétaire)
3. résultat récupéré / consommé      (snapshot lu par l'hôte, client servi)
4. réclamation             (retire_diffusion_session → purge des enregistrements)
```

La garantie « récupération avant purge » n'est pas laissée à la discipline de l'hôte :
`retire_diffusion_session` clone le snapshot terminal (`self.diffusion.session(session)?`) **avant**
tout appel à `reclaim_session` (`diffusion.rs:1163`), et le rend dans **tous** les cas où la session
est terminale — donc aussi quand la purge échoue.

**C3 — Naissance de la borne.** Pour un hôte qui applique C1 et C2 :

```text
retained_diffusion_sessions() <= sessions_en_attente
```

où `sessions_en_attente` = sessions terminales dont le résultat n'a pas encore été consommé **ou**
dont la notification terminale reste à délivrer, **plus** les sessions non terminales encore vivantes.
Cas d'égalité mesurés (§E, §J.3) : une session en cours → 1 session / `PLAN_STEPS` tâches ; deux
sessions entrelacées → `2` / `2·PLAN_STEPS`. La borne porte sur les sessions **vivantes**, jamais sur
le cumul historique. Contre-épreuves attendues côté hôte (#61) : `retained_diffusion_tasks()` borné
par `sessions_en_attente × PLAN_STEPS`, et compteurs retombant à **zéro** après drainage complet.

**C4 — Traitement de `reclaimed == false` (ne jamais perdre le résultat).**
`retire_diffusion_session` rend `Ok(Some(DiffusionRetiredSession { session, result, reclaimed: false }))`
lorsque la session est terminale mais que sa notification terminale n'a pas été délivrée (cleanup en
échec, ou annulation sans l'exécuteur propriétaire). Dans ce cas l'hôte **doit** :

1. **conserver `result`** (il est déjà rendu : la purge ne l'a pas touché, la session reste retenue) ;
2. conduire l'exécuteur **propriétaire** — `run_diffusion_one(executor, adapter)`
   (`scheduled.rs:195`), ou un chemin autorisé équivalent qui exécute le cleanup différé de
   l'adaptateur lié à la clé `DiffusionExecutorKey` — pour délivrer la notification différée ;
3. **retenter** `retire_diffusion_session(session)` ; le résultat est rendu de nouveau, inchangé,
   jusqu'à ce que `reclaimed == true` ;
4. ne **pas** substituer à cette boucle un appel batch ni une purge « par en haut » : la reprise
   appartient à l'adaptateur propriétaire (prouvé par `d_only_the_owning_adapter_can_flush_a_pending_notification`).

L'itération 2→3 est la seule boucle autorisée ; elle est exactement-une-délivrance (test G), donc
idempotente côté notification comme côté purge (`c_repeated_retirement_is_idempotent…`, et
`Err(Diffusion(UnknownSession))` typé au second retrait).

**C5 — Chemin d'annulation.**
- `cancel_diffusion(id)` (`scheduled.rs:226`) annule **sans** atteindre l'adaptateur : la notification
  terminale est **différée**, donc tout `retire_diffusion_session` qui suit rend `reclaimed: false`
  et conserve la session (résultat toujours lisible) jusqu'à ce que l'owner soit conduit
  (`run_diffusion_one`) pour délivrer `on_session_end`.
- `cancel_diffusion_with_executor(id, executor, adapter)` (`scheduled.rs:239`) est le chemin
  **préféré** quand l'hôte a accès à l'adaptateur propriétaire : il annule et délivre la notification
  **synchronément** sur l'instance liée à la clé, donc le `retire_diffusion_session` qui suit
  réclame immédiatement (`reclaimed: true`) — test `f_cancel_with_executor_delivers_then_retirement_reclaims`.
- Une clé d'exécuteur servie est retirée avec sa session ; un adaptateur Clover fermé à
  `on_session_end` ne peut pas être ré-enregistré (M11.4 P1/P2/P1c) : la génération suivante crée une
  nouvelle instance **avant** le prochain `register_diffusion_executor`.

**C6 — Interdits persistants.** Tant que #61 n'est pas livré et validé, il est interdit d'écrire ou
de revendiquer, dans le code, la documentation, les rapports ou les PR : « serving », « long-running
validé », « rétention validée en production », ou d'appeler `retire_diffusion_session` un appelant de
production. La frontière est **prête pour l'hôte** ; l'hôte n'existe pas.

### J.6 Report explicite de l'intégration vers #61

[#61 — M11 follow-up: deliver the Clover generation host and bounded session lifecycle](https://github.com/zenhit777/Claymore/issues/61)
**porte l'intégration hôte réelle différée depuis #36** et doit être livrée **avant M11.6**. Elle est
CPU, non gated matériel, et n'autorise aucun travail GPU/VRAM ni aucun checkpoint réel. Elle doit :

- composer une stratégie Clover réelle + le crate modèle + `ScheduledRuntime` + un adaptateur
  explicite scheduler ↔ exécuteur + la boucle de génération et le cycle de vie des sessions ;
- appliquer le contrat §J.5 (C1 à C6), y compris la reprise `reclaimed == false` sans perte de
  résultat et l'usage du chemin `cancel_diffusion_with_executor` ;
- apporter un test d'intégration **d'au moins 200 sessions** au niveau hôte (terminaisons propres,
  annulations, notifications différées, échecs/retries de cleanup, borne C3, tâches bornées,
  compteurs à zéro après drainage) ;
- préserver les contrats et les tests de #36 (ce fichier de tests reste l'épingle de non-régression).

La clôture de #36 devra rappeler explicitement ce report.

## K. Passe de re-validation de cette correction documentaire (2026-11-29)

La revue Tech-Lead demandant des corrections **documentaires et de traçabilité uniquement**, ce
commit ne modifie **aucune ligne de code ni aucun test** : ni le périmètre de la frontière, ni la
charge des tests (512 sessions maintenues), ni les assertions, ni les tolérances. Les suites sont
rejouées à l'identique sur le HEAD documentaire pour que la référence reste exacte.

| Commande | Résultat |
| --- | --- |
| `cargo test --locked -p claymore-runtime --test issue_36_diffusion_retention` | `test result: ok. 10 passed; 0 failed; 0 ignored` (exit 0) |
| `cargo test --workspace --all-targets --locked` | exit 0, 28 suites `test result: ok`, aucun `FAILED` |

Journal ajouté (marqueur « Passe de re-validation documentaire ») :
`docs/audits/logs/issue-36-green-2026-11-29.txt` — sortie complète des deux commandes, avec le SHA
`HEAD` pré-commit et la version `rustc` de l'hôte. Aucune allocation GPU : `nvidia-smi` n'est pas
invoqué par ces commandes, et aucune feature `cuda-driver` n'est activée dans cette passe.

**Inventaire des corrections apportées par ce commit** (traçabilité de la revue) :

| Demande de la revue | Où |
| --- | --- |
| Ne plus présenter `retire_diffusion_session` comme appelant de production | bandeau d'en-tête, §D.2, §D (« Aucun faux appelant inventé »), §H critère 1 |
| §H aligné sur l'arbitrage (plus de « partiellement couvert » ni de clôture conditionnée à une décision) | §H |
| Suppression de la proposition A/B | §J.4 (décision close, option A) |
| Contrat hôte : chemin unique, ordre, borne, `reclaimed == false`, chemin d'annulation | §J.5 (C1 à C6) |
| Lien explicite et report vers #61, livraison avant M11.6 | bandeau d'en-tête, §G, §I, §J.4, §J.6 |
| Exclusion explicite de « serving » / « long-running » / « rétention validée en production » | bandeau d'en-tête, §H, §J.5-C6 |
| Dates « 2026-11-30 » corrigées ou expliquées | §I (note de provenance), §J ; `final-mission-report…md` §8 (note, y compris le nom des deux journaux checkpoint déjà commités sur la branche #57) |
| Références de code exactes (une méthode inexistante et une fausse localisation `lib.rs` retirées) | §J.2 |
| Preuves du test prolongé 512 sessions, compteurs, reprises et résultats conservés | §E, §I, §J.3, §K |
