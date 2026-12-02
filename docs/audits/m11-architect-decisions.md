# Registre des décisions architecturales M11

## Statut du registre

**A2 — ACCEPTÉE AVEC AMENDEMENTS par l'architecte le 2026-11-27.**

Cette décision fixe les contrats de métadonnées du checkpoint Clover. Elle ne vaut pas validation d'une génération exécutable et ne tranche pas les comportements de terminaison ou d'échantillonnage qui relèvent de A2-B.

## A2 — Préserver les trois couches EOS/PAD du checkpoint Clover

**Contexte authentifié**

Sur la révision upstream épinglée `4b0402b65e523d0183a14c431955438714cb16ff`, l'audit CPU-only M11.1 relève trois contrats distincts :

| Source | EOS | PAD |
|---|---|---|
| `tokenizer.json` / `tokenizer_config.json` | `<|im_end|>` = 248046 | `<|endoftext|>` = 248044 |
| `config.json` | `eos_token_id = 248044` | `pad_token_id = null` |
| `generation_config.json` | `eos_token_id = [248046, 248044]` | `pad_token_id = 248044` |

L'audit observe également que le tokenizer rapide émet 248077 identifiants, alors que les matrices d'embeddings et de sortie conservent 248320 lignes. Ces 243 lignes supplémentaires ne doivent pas conduire à tronquer les poids.

**Décision de l'architecte — ACCEPTÉE AVEC AMENDEMENTS**

1. Conserver les trois sources distinctes et leurs valeurs brutes : configuration modèle, configuration de génération et configuration/tokenizer.
2. Ne pas normaliser ni réécrire `config.eos_token_id` (248044) ou `config.pad_token_id` (`null`) à partir du tokenizer.
3. Pour la tokenisation, respecter les identifiants EOS/PAD du tokenizer, indépendamment du contrat de génération.
4. Conserver les dimensions de poids épinglées `[248320, 2048]`. `tie_word_embeddings = false` : `lm_head` est un tenseur distinct.
5. Les contrats source-spécifiques futurs doivent préserver le type réellement fourni : `generation_config.eos_token_id` accepte un scalaire ou une liste ; `pad_token_id` reste optionnel. Aucun repli implicite, aucune valeur PAD par défaut, aucun `Default` qui remplace un `null`. Les champs inconnus restent rejetés et chaque source doit avoir ses propres tests.

**Exclusions explicites et décisions ouvertes**

- Le point proposé initialement sur l'utilisation de `[248046, 248044]` comme ensemble terminal est retiré de A2. C'est une décision de comportement du moteur, pas un contrat de métadonnées.
- **A2-B — historique, désormais tranchée :** la sémantique EOS/STOP est fixée dans la décision finale ci-dessous.
- **A2-B — historique, désormais tranchée :** les 243 lignes sont traitées selon les politiques explicites Reject/Mask définies dans la décision finale ci-dessous.
- Les décisions de fin de bloc/EOS en cours de diffusion restent hors du périmètre de A2.

**Périmètre**

Cette décision fixe la frontière des contrats de métadonnées. Elle n'implémente pas le décodeur et ne constitue pas une preuve d'exécution.

**État**

- [x] Acceptée avec amendements par l'architecte
- [ ] Acceptée sans amendement
- [ ] Rejetée

**Référence probante**

Verdict de l'architecte sur la PR #53, HEAD `f62c31c5396ed6aaadfcc538f2515c1fbaca3edf`, commentaire GitHub du 2026-11-27. Audit : `docs/audits/m11.1-clover-checkpoint-audit-2026-11-26.md`, section 9 ; `docs/audits/fixtures/clover-tokenizer-fixtures.json`, champ `eos_pad_layers`.


## A2-B — décision finale de génération (architecte, 2026-11-28)

**Statut : TRANCHÉE par le verdict architecte sur la PR #56** (issuecomment-7246678042). Cette décision complète A2 sans réécrire les métadonnées brutes du checkpoint.

### 1. Les 243 lignes de tête sans identifiant tokenizer

Deux politiques typées, explicites et sans valeur par défaut :

- **Reject — politique de conformité** : conserver la normalisation softmax amont sur la tête complète ; si l'argmax tombe hors du vocabulaire tokenizer, retourner une erreur typée.
- **Mask — politique de service autorisée avec écart déclaré** : exclure les 243 lignes du dénominateur de confiance. Les rapports doivent nommer explicitement la politique utilisée.

Invariant commun : aucun ID supérieur ou égal à tokenizer_vocab_size ne peut être publié, compté dans les pénalités, ni utilisé comme EOS, STOP, PAD ou think-end. Le choix reste une donnée explicite de la requête ; aucun défaut n'est introduit.

### 2. Ensemble terminal EOS / STOP

Aucune règle moteur codée en dur. L'ensemble terminal est une donnée de requête : eos_token_ids union stop_token_ids.

Pour tout usage chat, le host doit alimenter eos_token_ids depuis generation_config.json, dont la valeur épinglée est [248046, 248044]. Sans cette donnée, <|im_end|> ne termine pas la génération.

Le repli vers config.eos_token_id (248044 seul) n'est toléré que si la reproduction amont est documentée avec sa ligne source exacte ; en l'absence de cette preuve, le repli est supprimé. M11.4 choisit donc l'absence de repli : EOS omis signifie liste EOS vide ; les STOP explicitement fournis restent actifs.

### 3. Fin en cours de bloc

Acceptée telle que livrée : les étapes restantes sont Skipped et les blocs fantômes ne sont pas comptés.

### 4. PAD

Le PAD est Option<u32>, fourni uniquement par la requête / host depuis generation_config.json (pad_token_id = 248044) lorsqu'il existe. None signifie aucun PAD, aucune rampe PAD et output().pad_token_id == None. Ni config.pad_token_id, ni le premier EOS/STOP, ni zéro ne sont des replis autorisés.

## D1 — durcissements non bloquants du contrat M9 (2026-11-28)

- AdapterInstanceId reste un jeton Copy pour l'API actuelle ; son contrat interdit de copier/cloner l'identité dans une autre instance d'adaptateur. Une implémentation qui clone un adaptateur doit émettre une identité neuve.
- Les bornes + 'static ont été retirées de register_executor, validate_binding, run_one et cancel_with_executor ; elles ne sont pas requises par la liaison d'identité.
- completed_steps compte les étapes terminées, y compris Skipped. Les métriques de travail exécuté restent séparées et n'incrémentent pas les compteurs d'exécution pour Skipped.

## Gates de fidélité et de M11.5

- Issue #57 : le gate de fidélité est remplacé par le contrat C1–C4 approuvé le 2026-12-02 et levé pour le développement CUDA de #52. #57 reste ouverte en attente de la PR documentaire de clôture.
- Issue #37 est fermée ; elle ne constitue plus un prérequis ouvert de #52.
- Issue #36 reste ouverte jusqu'à intégration de l'appel de réclamation dans le host et test de croissance multi-sessions au niveau ScheduledRuntime.
- Aucune validation CUDA/VRAM n'est incluse dans ces décisions ; toute session matérielle requiert une autorisation explicite ponctuelle du propriétaire.

## C1–C6 — Contrat de fidélité CPU/upstream Clover (décision du 2026-12-02)

**Autorité :** décision écrite de l'architecte sur [l'issue #57, commentaire du 2026-12-02](https://github.com/zenhit777/Claymore/issues/57#issuecomment-7341180136), après fusion de la PR #70 au commit `79bd4597cc206d1b7ea933a9593381f3c85c765b`. Cette décision remplace le gate de fidélité antérieur pour le développement M11.5. Elle ne ferme pas #57 et ne vaut pas validation matérielle de #52.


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


Le fichier `docs/audits/fixtures/issue57-g7-5-architect-decision-2026-12-01.json` porte désormais la décision amendée du 2026-12-02 : les quatre métriques sont `diagnostic_only`. L'original du 2026-12-01 est préservé byte pour byte dans `docs/audits/fixtures/issue57-g7-5-architect-decision-original-2026-12-01.json` et couvert par un test de non-régression. Les journaux, mesures et empreintes expérimentales ne sont pas modifiés ; les comparaisons dérivées sont régénérées selon la décision courante.

Les ratios G8.5 sont des ratios de maxima agrégés par bras, pas des comparaisons d'un même tenseur/couche ; le bras injecté conserve un écart non nul. L'interprétation architecturale de sensibilité BF16 est retenue mais non démontrée.

### C6 — Préfixe long et portée des revendications

Les tests d'étage CPU↔CUDA de #52 devront inclure une continuation après un préfixe long d'au moins 128 tokens, dont la longueur sera fixée avant la campagne. Aucune revendication de serving n'est permise sans extension CPU de G8 à ce même préfixe.
