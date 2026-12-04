# Rapport d'audit — anomalie du replay G8.4 CUDA (issue #76)

**Date :** 2026-12-04  
**Branche auditée :** `feat/issue-52-m11-5-clover-cuda`  
**HEAD observé :** `f86ab6ce95d9c164f68b3defe0e4f45608055b72`  
**PR d'implémentation :** [#75](https://github.com/zenhit777/Claymore/pull/75), Draft  
**Campagne matérielle :** [issue #76](https://github.com/zenhit777/Claymore/issues/76)

## 1. Verdict

**G8.4 CUDA est en échec. La validation matérielle ne peut pas être déclarée réussie et l'issue #76 doit rester ouverte.**

Le log transmis rapporte 280 comparaisons hors tolérance :
- preview : 80/80 `layer_output` hors tolérance ;
- prefill : 80 `layer_output`, 60 `gdn_conv_state` et 60 `gdn_ssm_state` hors tolérance ;
- continuation : aucune comparaison hors tolérance.

Pour la couche 0 en preview, CPU : `rel_l2=1.845066e-3`, `max_abs=4.882812e-4`; CUDA : `rel_l2=1.953003e1`, `max_abs=7.948059e0`. La divergence est donc massive, et non un simple bruit d'arrondi.

Ces chiffres proviennent des extraits de log fournis dans la conversation. Le fichier brut complet n'était pas joint comme fichier consultable à cette session ; les conclusions quantitatives ci-dessus sont donc rapportées depuis ces extraits et non recalculées depuis le log intégral.

## 2. Vérification du périmètre Git

La branche existe et pointe au SHA `f86ab6ce95d9c164f68b3defe0e4f45608055b72`. Ce commit est un commit documentaire (« docs(m11.5): record audit provenance CI results ») dont le parent est `317ba7c539b631b00e8db31136e0e57b9cfdf7a6`.

Clarification importante : dans le dépôt, **#76 est une issue, pas une pull request**. La PR correspondante est la **PR #75**, ouverte en Draft, avec `feat/issue-52-m11-5-clover-cuda` comme branche source. La description de la PR #75 indique explicitement que la validation GPU réelle relève de l'issue #76 et que la PR doit rester Draft jusqu'à sa clôture satisfaisante.

Au HEAD audité, l'arbre Git contient :
- `crates/claymore-cuda/src/compute.rs` et les kernels PTX/CUDA Clover ;
- `crates/claymore-model-clover/src/cpu_backend.rs`, qui porte l'implémentation de référence CPU ;
- le test CPU de rejeu `issue_57_g8_forced_layer.rs`.

En revanche, l'arbre versionné à ce HEAD ne contient ni `crates/claymore-model-clover/src/cuda_backend.rs`, ni `crates/claymore-model-clover/tests/issue_76_g8_cuda_replay.rs`. Le test nommé dans l'extrait de terminal semble donc provenir d'un état de travail local/non poussé, ou d'un autre arbre que le HEAD de la branche vérifiée. Il n'est pas possible de l'auditer ni d'associer ses lignes de code au commit versionné sans récupérer cet état exact.

Cette distinction est bloquante pour attribuer avec certitude le défaut à un kernel, au lanceur, à l'adaptateur modèle ou au harness de rejeu.

## 3. Analyse du premier soupçon : beta dans BlockPreview

Le soupçon initial de l'agent (« BlockPreview ne reçoit pas beta_tensor ») **n'est pas, à lui seul, une explication valide**.

Dans la référence versionnée :
- `CloverCpuBackend::forward_gdn` calcule bien `(decay, beta)` ;
- le chemin preview appelle `clover_gdn::block_preview` avec `decay`, mais sans `beta` ;
- le chemin commit appelle `recurrent_commit` avec `decay` **et** `beta`.

Le kernel CUDA `claymore_block_preview_f32` reçoit également `g` (decay), mais pas beta. Cette signature correspond donc à la référence CPU pour l'opération preview. Ajouter beta à BlockPreview sans démontrer une divergence du contrat serait une modification incorrecte du modèle de calcul.

**Conclusion : ne pas corriger l'absence de beta dans BlockPreview.**

## 4. Localisation probable par phase

Les résultats orientent vers deux familles de défauts, qui doivent être isolées séparément.

### 4.1 Preview : chemin bloc GDN

La divergence existe dès la couche 0 en preview. Le chemin CPU versionné effectue successivement :
1. projections QKV et projections des gates ;
2. convolution bidirectionnelle de bloc (`gdn_preview_conv_stage`) ;
3. calcul GDN `block_preview` en lecture seule sur l'état SSM propre ;
4. RMSNorm/SiLU gate et projection de sortie.

Le chemin CUDA direct expose notamment `block_conv_silu` et `block_preview`. Une erreur d'intégration dans les pointeurs, strides, ordre des tenseurs, paramètres de tête, dtype de sortie, ou dans l'appel de l'un de ces lanceurs reste une hypothèse prioritaire. La divergence de grande amplitude rend une simple différence FMA peu plausible.

L'inspection statique du kernel `claymore_block_preview_f32` montre que ses entrées correspondent globalement à la signature de la référence : Q/K/V, decay, masque valid, état propre, paramètres du softmax historique, dtype et facteur d'échelle. Cela ne valide toutefois ni les pointeurs transmis par le backend local non versionné, ni les contenus effectivement copiés vers le GPU.

### 4.2 Prefill : convolution causale et commit récurrent multi-token

Les écarts sur `gdn_conv_state` et `gdn_ssm_state` en prefill indiquent que le problème ne se limite pas à la sortie du bloc :
- `gdn_conv_state` est produit par la transition de convolution causale ;
- `gdn_ssm_state` est produit par le commit récurrent GDN.

Le fait que continuation soit conforme est compatible avec un défaut qui ne se manifeste que lorsque plusieurs tokens sont traités dans un même appel : ordre de boucle, offsets/strides, avancement d'état, masquage par token, ou mauvaise sélection entre kernels bloc et kernels token-par-token. Ce n'est pas une preuve suffisante pour choisir entre ces possibilités.

## 5. Hypothèses à départager (ordre d'investigation)

1. **Contrat d'intégration multi-token incorrect** : les buffers ou les dimensions fournis aux lanceurs CUDA ne correspondent pas aux layouts exacts des références CPU.
2. **Mauvais kernel sélectionné pour preview/prefill** : confusion entre convolution causale et convolution bidirectionnelle de preview, ou entre preview read-only et commit stateful.
3. **Mauvaise gestion des états** : utilisation d'un état déjà modifié, mauvais état « clean », ou écriture/lecture d'un buffer d'état avec un stride incorrect.
4. **Décalage dtype/arrondi à la frontière backend** : conversion BF16/F32 omise ou effectuée au mauvais point du pipeline.
5. **Harness de rejeu non équivalent** : les entrées CPU et CUDA ne sont pas strictement identiques, ou les sorties sont comparées à des étapes différentes. Cette possibilité doit être éliminée par des hashes des entrées et des dumps intermédiaires.

La continuation correcte est un indice utile, mais elle ne disculpe pas les kernels : les formes, les strides et les chemins de lancement peuvent être différents entre un token et un bloc.

## 6. Plan d'isolation requis avant toute correction

Ne pas modifier les tolérances, les fixtures, le checkpoint ou les règles de comparaison.

1. **Geler les artefacts** : publier le SHA exact du code réellement exécuté, le SHA-256 du binaire/test, le PTX/manifest, le checkpoint et le log brut complet. Identifier explicitement les modifications non commitées.
2. **Comparer les entrées** : pour chaque sous-étape, produire CPU/GPU avec mêmes dimensions, dtype, masques, paramètres, et hashes des buffers d'entrée.
3. **Localiser la première divergence** dans cet ordre :
   - projections QKV et gates ;
   - sortie de convolution preview ;
   - sortie de BlockPreview avant RMSNorm ;
   - sortie RMSNorm/SiLU gate ;
   - sortie out_proj ;
   - pour prefill : sortie convolution causale + next_conv_state, puis sortie recurrent_commit + next_ssm_state.
4. **Ajouter des tests différentiels minimaux** : au moins 1, 2 et plusieurs tokens, puis masques avec token invalide en début/milieu/fin ; comparer chaque sortie intermédiaire et chaque état. Le test doit couvrir explicitement les mêmes layouts que l'adaptateur modèle.
5. **Faire un test de contrôle token-par-token** : exécuter le même bloc en répétant le chemin continuation/commit token par token à partir du même état initial, puis comparer à l'appel multi-token. Cela sépare un défaut mathématique du kernel d'un défaut de batching/intégration.
6. **Corriger en TDD** : écrire le test rouge qui reproduit la première divergence, corriger uniquement le niveau responsable, puis rejouer les cas minimaux avant le checkpoint complet.
7. **Rejouer G8.4 intégralement** sur le SHA corrigé, avec les tolérances pré-enregistrées inchangées et deux exécutions reproductibles.

## 7. Conclusion opérationnelle

- **G8.4 CUDA : FAIL** selon les extraits de campagne fournis.
- **Cause racine : non établie à ce stade.** Les données indiquent un défaut du chemin multi-token, mais le backend/harness ayant échoué n'est pas présent dans l'arbre Git versionné au SHA audité.
- **Hypothèse beta manquant dans BlockPreview : rejetée** car la référence CPU preview n'utilise pas beta.
- **Issue #76 : à maintenir ouverte.**
- **PR #75 : à maintenir en Draft ; ne pas demander la review Tech-Lead et ne pas fusionner.**

La prochaine preuve décisive est le commit ou le patch contenant le backend CUDA modèle et le test `issue_76_g8_cuda_replay`, ainsi que le log brut complet. Sans cet état exact, toute correction du kernel serait prématurée et risquerait de masquer le vrai défaut.


## 8. Mise à jour après diagnostic du 2026-12-04

L'investigation sur la branche séparée `feat/issue-76-cuda-hardware-validation` a localisé un défaut concret dans l'assemblage des projections multi-tokens :

- `TensorOp::Linear` renvoie chaque tuile de poids dans l'ordre row-major `[tokens, rows]`.
- Le backend concaténait les tuiles entières, ce qui produisait un ordre tile-major au lieu de la disposition attendue `[tokens, out_features]`.
- Le défaut affectait `linear()` et `linear_offset_f32()`, ce qui est cohérent avec les divergences massives constatées sur preview/prefill.
- Le commit `c7cb1c4e3fbd7d92fcf4d8001b62dfbe440aec40` corrige ces deux chemins en dispersant chaque tuile à son offset de colonnes.

L'audit développeur principal a trouvé le même défaut de concaténation dans `lm_head()`. Un helper pur commun `scatter_projection_tile` est désormais utilisé par les trois chemins ; des tests CPU couvrent plusieurs tokens, plusieurs tuiles, une dernière tuile partielle et les fenêtres invalides. Ces corrections sont sur la branche issue #76, notamment les commits `92fe300710812b24cf53246926aae5eb4c983aee` et les commits de campagne qui les suivent.

**Cette correction n'est pas encore validée par un nouveau rejeu matériel.** Le seul journal G8.4 versionné reste celui qui rapporte 280/680 paires hors tolérance. Le rapport matériel a brièvement annoncé 680/680 PASS après le correctif, mais aucun nouveau journal correspondant n'a été ajouté ; ce PASS est donc rejeté comme non prouvé.

L'audit a également relevé que :
- le backend `CloverCudaBackend`, le harness G8.4 et six kernels/launchers additionnels sont sur la branche issue #76, pas dans la PR #75 ;
- la branche issue #76 et la branche de la PR #75 divergent depuis `f86ab6c` ;
- le journal initial n'épingle pas le SHA du code exécuté ;
- les journaux bruts des tests matériels primitives/mémoire ne sont pas versionnés ;
- l'autorisation écrite du propriétaire exigée par l'issue #76 n'est pas publiée dans l'issue.

Le script de campagne a été corrigé pour échouer en l'absence de référence à un commentaire d'autorisation du propriétaire, d'un SHA autorisé identique au HEAD, d'une RTX 5090/sm_120, de 12 GiB libres ou en présence de processus compute concurrents. Il vérifie désormais les 26 shards de modèle et les deux poids GDN épinglés, ainsi que les SHA du config et de l'index. Les nouveaux journaux G8.4 porteront leur SHA de code et les SHA config/index. Ces protections n'ont pas encore été exercées par une nouvelle campagne, faute d'autorisation publiée.

**Verdict inchangé :** G8.4 initial = FAIL ; correction logicielle en place mais non rejouée sur GPU ; issue #76 ouverte ; PR #75 reste Draft et ne doit pas être soumise au Tech-Lead.
