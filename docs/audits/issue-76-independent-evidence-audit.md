# Issue #76 — Audit indépendant des preuves récupérées

- **Date de l'audit :** 2026-12-05
- **Branche examinée :** `feat/issue-76-cuda-hardware-validation`
- **SHA de campagne autorisé/testé :** `1eeef7560bdd85c1d83d6d669c9589a6c8703d83`
- **Périmètre :** vérification des journaux JSON G8.4, du manifeste et de la présence des artefacts versionnés.
- **Décision :** G8.4 JSON confirmé ; dossier de preuves matérielles complet non démontré ; issue #76 à conserver ouverte.

## 1. Vérification indépendante des journaux JSON

Les trois journaux JSON finaux ont été récupérés depuis GitHub et analysés indépendamment, sans relancer de campagne ni modifier les données.

### Journal CUDA

- `code_sha` : `1eeef7560bdd85c1d83d6d669c9589a6c8703d83`
- `pass_ids` : `run-a`, `run-b`
- `protocol_sha` : `53e7c53aacebd7c9d8dbff6a9a0bfceb5e793c09`
- `base_sha` : `d134681e37ab7246c051196580d87bd3e52fedfa`
- Lignes JSON : 1 400
- Comparaisons gated recomptées : **680**
- Comparaisons gated hors borne : **0**
- Valeurs non finies dans les lignes gated : **0**
- Pire `rel_l2` gated recalculé : **0.003992537519959103**
- Borne : **0.0078125**
- Verdict journal : `G8.4 satisfied`

Le comptage et le maximum ont été recalculés à partir des lignes `rows`, et non simplement repris du champ `summary`.

### Journal CPU/CUDA

- Paires : **1 400**
- `worst_cpu_cuda_rel_l2` : **0.0**

Le journal rapporte donc une identité numérique CPU/CUDA sur les paires qu'il couvre.

### Journal CPU

- `issue` : `57`
- Lignes JSON : 5 680
- Comparaisons gated recomptées : **1 400**
- Comparaisons gated hors borne : **0**
- Valeurs non finies dans les lignes gated : **0**
- Pire `rel_l2` gated recalculé : **0.003992537519959103**
- Verdict journal : `G8.4 satisfied`

Le champ `issue=57` du journal CPU diffère de `issue=76` dans le journal CUDA. Cela peut correspondre à la provenance du bras CPU de référence, mais le rapport doit conserver cette distinction explicite plutôt que présenter les deux journaux comme s'ils portaient le même identifiant d'issue.

## 2. Vérification de l'historique Git

La comparaison entre le SHA de campagne `1eeef7560bdd85c1d83d6d669c9589a6c8703d83` et la branche auditée montre trois commits documentaires/de restitution après le SHA testé.

Dans le répertoire final `docs/audits/logs/issue-76-campaign-final/`, les fichiers nouvellement versionnés identifiés par la comparaison Git sont :

- `clover-repro.ptx`
- `issue-76-2026-12-04T21-33-41Z-04-g8-cuda-journal.json`
- `issue-76-2026-12-04T21-33-41Z-04-g8-cuda-vs-cpu-journal.json`
- `issue-76-2026-12-04T21-33-41Z-05-g8-cpu-journal.json`
- `issue-76-campaign-final.sha256`

Les deux journaux de la campagne précédente ont également été déplacés depuis leur emplacement sous le crate vers `docs/audits/logs/`.

**Constat :** les journaux texte et matériels cités dans le manifeste et dans le rapport de restitution ne figurent pas dans la liste des fichiers versionnés de cette branche. Plusieurs tentatives de lecture GitHub de ces chemins retournent 404. Cela concerne notamment les logs préflight, build, provenance, checkpoint, primitives, mémoire, tensor, rejeu G8.4, postflight et campagne globale.

Il faut distinguer :
- leur présence éventuelle dans l'espace de travail de l'agent au moment de la restitution ;
- leur présence effective et consultable dans l'historique GitHub de la branche.

Seule la seconde est établie ici pour les cinq artefacts listés ci-dessus. Le manifeste référence 20 fichiers, mais la présence du manifeste ne prouve pas à elle seule que les 20 fichiers référencés sont versionnés ou que leurs empreintes ont été recalculées depuis les objets GitHub.

## 3. Écarts et conséquences

1. **G8.4 JSON : confirmé.** Le résultat 680/680 gated, zéro dépassement est directement vérifié sur le journal CUDA versionné.
2. **Comparaison CPU/CUDA : résultat déclaré 0.0.** Le journal dédié est versionné ; son contenu rapporte 1 400 paires.
3. **Provenance checkpoint : partielle dans GitHub.** Le journal JSON porte les SHA du config et de l'index, mais le log détaillant les 30 fichiers n'est pas accessible dans la branche auditée.
4. **Tests matériels primitives/mémoire/tensor : non auditables indépendamment depuis GitHub.** Le rapport cite 16/16, 17/17 et 19/19, mais les sorties brutes correspondantes ne sont pas versionnées dans les fichiers identifiés.
5. **Postflight et erreurs GPU : non auditables indépendamment depuis GitHub.** Les logs de postflight annoncés ne sont pas versionnés dans la branche auditée.
6. **Manifeste : incomplet comme preuve autonome.** Il contient les empreintes attendues, mais les fichiers correspondants manquent de l'arbre Git consultable.

Le code de retour 101 expliqué par l'échec du test G8.5 hors périmètre explique pourquoi le script a produit des fichiers `failure-post` et s'est interrompu avant sa génération native du manifeste. Cela ne transforme pas le code retour global de campagne en succès : il faut distinguer le résultat ciblé G8.4 du statut global du script.

## 4. Verdict développeur principal

**PARTIAL — NOT READY TO CLOSE.**

- La preuve JSON G8.4 post-correctif est confirmée.
- La récupération a corrigé le mauvais emplacement des journaux JSON.
- La complétude du dossier de preuves matérielles n'est pas démontrée dans GitHub.
- Les tests matériels 16/16, 17/17 et 19/19, les 30 empreintes checkpoint et le postflight ne peuvent pas encore être vérifiés indépendamment depuis les artefacts versionnés accessibles.

Aucune nouvelle campagne GPU n'est demandée par cet audit. Aucune nouvelle autorisation n'est nécessaire pour examiner les preuves déjà collectées sur le SHA autorisé.

**Ne pas clôturer l'issue #76 et ne pas soumettre la PR #75 au Tech-Lead sur la seule base de ce dossier.** La PR #75 doit conserver son état Draft jusqu'à satisfaction de tous les critères de clôture.

## 5. Action corrective documentaire requise

Compléter la branche de restitution en versionnant les fichiers texte originaux manquants, sans les régénérer, puis vérifier chaque empreinte du manifeste contre le contenu effectivement commité. Si certains fichiers ne peuvent pas être récupérés, corriger le rapport de restitution et lister précisément les preuves indisponibles au lieu de déclarer les 20/20 artefacts présents dans le dépôt.
