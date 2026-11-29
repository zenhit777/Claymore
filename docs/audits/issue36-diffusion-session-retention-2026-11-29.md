# Issue #36 — Rétention bornée et réclamation des sessions de diffusion : intégration hôte — 2026-11-29

Rapport de validation dédié à l'issue [#36](https://github.com/zenhit777/Claymore/issues/36).
Périmètre strictement CPU, aucun GPU/VRAM, aucun checkpoint réel. Mission TDD : rouge capturé
avant correctif, vert rejoué après, aucune tolérance ni test modifié hors périmètre.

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

Fichier : `crates/claymore-runtime/tests/issue_36_diffusion_retention.rs` — 9 tests d'intégration
`ScheduledRuntime` couvrant les cas A-G du mandat.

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
   : **appelant de production** — récupère le snapshot terminal *avant* toute tentative de purge,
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

**Aucun faux appelant** : la réclamation est appelée par la méthode hôte de production
`retire_diffusion_session`, qui est la surface d'intégration du dépôt pour le serving (cf. critère
3 de l'issue : test d'intégration `ScheduledRuntime`). Le binaire de serving long terme n'existe
pas encore dans le dépôt (`claymore-cli` ne fait que `profile`/`device`) ; quand il arrivera
(M11.5+), ce cycle de vie est le chemin de production qu'il devra suivre. Cette limite est
rappelée en §H.

## E. Tests verts

Commande : `cargo test -p claymore-runtime --locked` — journal
`docs/audits/logs/issue-36-green-2026-11-29.txt`, exit 0.

| Suite | Résultats |
| --- | --- |
| `tests/issue_36_diffusion_retention.rs` (9 tests, nouveau) | 9 passed, 0 failed, 0 ignored |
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

- **Non vérifié** : le comportement d'un binaire de serving réel (n'existe pas dans le dépôt).
  Ce qui est prouvé : la frontière hôte `ScheduledRuntime` appelle la réclamation après
  récupération, et borne la rétention sur 20 sessions successives. À reprendre sans changement
  quand le binaire existera.
- **Propriété documentaire, non testée comme fuite** : une clé enregistrée (`register_executor`)
  puis abandonnée sans `submit` reste dans `executors` (aucune session à réclamer). Le flux de
  production documenté ne le fait pas ; un durcissement futur pourrait exposer une libération
  explicite de clé sans session.
- Les tests E bornent `retained_sessions`/`retained_tasks` côté orchestrateur ; la croissance du
  graphe du scheduler de requêtes est gérée par le `prune_cancelled_requests` existant (inchangé).
- Aucune interaction GPU/VRAM/checkpoint dans cette validation.

## H. Critères d'acceptation de l'issue #36

| Critère | Statut |
| --- | --- |
| 1. appelant de production : récupère/consomme le résultat puis réclame | **partiellement couvert** — la frontière publique est livrée et testée (A/C/D/E/F/G), mais **aucun appelant de production n'existe dans le dépôt** (audit §J) ; le critère ne peut être clos que par l'architecte (§J.4) |
| 2. ordre du cycle de vie documenté (cancel sans exécuteur diffère notification → réclamation) | **couvert** — docs `cancel_diffusion`/`retire_diffusion_session`, test F |
| 3. test d'intégration `ScheduledRuntime` multi-sessions avec compteurs bornés | **couvert** — test E (20 sessions, pics 1/4, indépendants du nombre traité) |
| 4. échec de cleanup garde la notification pending et bloque la réclamation jusqu'à retry du propriétaire | **couvert** — tests D/G (et les tests P4/P1c existants inchangés) |

Issue #36 laissée ouverte, PR non mergée : acceptation par revue Tech-Lead/architecte.

## I. Mission complémentaire — audit d'appelant de production et charge prolongée (2026-11-30)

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
- **Proposition d'intégration minimale pour l'hôte à venir** (binaire de serving, hors périmètre
  de cette PR) : après chaque résultat consommé par le client, appeler
  `retire_diffusion_session(session)` ; si `reclaimed == false`, conduire l'owner
  (`run_diffusion_one`) puis retraiter ; l'assertion de borne à poser côté hôte est
  `retained_diffusion_sessions() <= sessions_vérifiees_en_attente`.

### Test de charge prolongée (vert, pas de défaut trouvé)

`tests/issue_36_diffusion_retention.rs::h_prolonged_mixed_load_keeps_retention_bounded_and_metadata_drains_to_zero`
(commit `1390560`) : 200 sessions consécutives couvrant les quatre formes hôte (terminaison
propre, annulation avec flush exécuteur, annulation différée jusqu'au flush owner, terminaison
dont le cleanup échoue une fois puis réussit), chacune retirée via l'API hôte. À chaque étape :
rétention == 1 session / `PLAN_STEPS` tâches ; les résultats différés restent lisibles de bout
en bout du différé puis sont réclamés après reprise ; compteurs de sessions et de tâches
retombent à **zéro après chaque session** avec `reclaim_diffusion_sessions()` vide (aucun résidu
de métadonnées) ; paires de sessions entrelacées : la borne vaut sessions **vivantes**
(2/`2·PLAN_STEPS`), jamais sessions accumulées ; métriques cohérentes (`sessions_completed=100`,
`sessions_cancelled=100`, `cleanups_failed=50`) ; second retrait après réclamation →
`UnknownSession` typé. La charge n'a révélé aucune fuite : les invariants #36 tiennent sous
charge, le test est une épingle de non-régression (vert direct, aucun correctif requis — pas de
défaut à démontrer en rouge ici, le rouge initial de la frontière reste `3022a91`).

## J. Ré-audit systématique de l'appelant de production (réponse à la revue Tech-Lead, 2026-11-30)

La revue (à `a4e268f`) statue que `retire_diffusion_session` n'a **aucun appelant de production**
et maintient le critère 1 non satisfait. §I affirmait déjà cette absence ; ce ré-audit la
re-vérifie systématiquement, commande par commande, pour que la conclusion soit reproductible
sans rejouer la revue. Périmètre : HEAD `a4e268f5a90e8de1d6ef684f36363cb15a1d1844`, dépôt complet,
lecture seule, aucune allocation VRAM.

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

- Constructeurs `ScheduledRuntime` (`scheduled.rs:90`, `:108`) — `grep -rn
  "ScheduledRuntime::new\|ScheduledRuntime::from_profile" --include='*.rs' crates` :
  `scheduled.rs:487` et `:500` (sous `#[cfg(test)]` ligne **445**),
  `tests/issue_36_diffusion_retention.rs:63`, `tests/m11_4_review_regressions.rs:281`.
  → **zéro appelant hors tests**.
- `retire_diffusion_session` (déf. `scheduled.rs:281`) — `grep -rn
  "retire_diffusion_session" --include='*.rs' crates` : la définition, quatre références de
  documentation (`scheduled.rs:51,219,237,253`) et dix appels, tous dans
  `tests/issue_36_diffusion_retention.rs`. → **zéro appelant hors tests**.
- Chaîne complète du cycle de vie : `register_diffusion_executor`
  (`scheduled.rs:164`), `submit_diffusion` (`:185`), `run_diffusion_one` (`:203`),
  `run_diffusion_until` (`:224`), `diffusion_session` (`:239`),
  `cancel_diffusion_with_executor` (`:263`), `retire_diffusion_session` (`:281`),
  `retained_diffusion_sessions` (`:121`) sont exposés dans `claymore-runtime/src/lib.rs:602-621`
  mais ne sont composés par **aucune boucle d'hôte** dans le dépôt.
- Aucun binaire de serving : pas de dépendance asynchrone/réseau dans tout le workspace
  (`grep -rn "tokio\|axum\|TcpListener\|warp\|hyper" --include='Cargo.toml' .` → aucune
  occurrence). Le moteur de boucle qui consommerait cette frontière n'existe pas encore.

### J.3 Charge prolongée portée à l'échelle demandee

`h_prolonged_mixed_load_keeps_retention_bounded_and_metadata_drains_to_zero` porte la charge de
200 a **512 sessions** (128 par forme hote) pour couvrir littéralement « des centaines de
sessions » : a chaque etape rétention == 1 session / `PLAN_STEPS` tâches, les résultats différés
restent lisibles puis sont réclamés après reprise, compteurs retombent à zéro avec
`reclaim_diffusion_sessions()` vide. Vert en 0,02 s (`cargo test --locked -p claymore-runtime
--test issue_36_diffusion_retention` : 10 tests, 0 échec).

### J.4 Ce que l'architecte doit trancher (proposition, pas une réécriture du critère)

Le dépôt ne permet pas de faire apparaître un appelant de production sans inventer un composant
d'applicatif hors périmètre. Deux issues sont compatibles avec l'intention du critère 1 :

- **Option A — borne prête pour l'hôte** : reformuler le critère 1 en « frontière publique
  prête pour l'hôte, vérifiée par tests d'intégration, appelant livré avec l'hôte de génération
  de la phase M11.5 ». Le dépôt satisfait alors cette formulation ; #36 peut être fusionné
  séparément, la charge de l'appelant étant transférée à la phase qui introduit la boucle d'hôte.
- **Option B — critère inchangé** : #36 reste ouvert jusqu'à l'implémentation de l'hôte de
  génération ; `retire_diffusion_session` et ses tests deviennent une dépendance de ce travail.

Point d'intégration le plus court, quel que soit le choix (à budgéter par l'architecte, non
implémenté ici) : le binaire `claymore-cli`, dont `profile` (`main.rs:51-113`) produit
exactement le `HardwareProfile` consommé par `ScheduledRuntime::from_profile`
(`scheduled.rs:108`). Il lui manque : une implémentation de `GenerationStrategy` pour un modèle
Clover, la dépendance à `claymore-model-clover`, un adaptateur
`claymore_scheduler::Scheduler` → `Executor` (`claymore-scheduler/src/lib.rs:177`), et la boucle
de session soumettre → exécuter → consommer le résultat → `retire_diffusion_session`
(± `run_diffusion_one` en reprise si `reclaimed == false`). Aucune de ces pièces n'existe
aujourd'hui ; les composer relève d'une décision d'architecte, pas d'une correction de cette PR.
