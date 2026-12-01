# Jour 2 : mesures (distillation, élagage, quantification)

Mesures du 01/12/2026, sur berthier (RTX 5090, torch 2.11, onnxruntime 1.18.1) et sur la Raspberry Pi 5 du banc
(onnxruntime 1.32.0). Recette de `main.py` : SGD, lr 0,1 en cosinus, momentum 0,9, weight decay 5e-4, lots de 128,
retournement et recadrage aléatoires, 30 époques. Précision = jeu de test CIFAR-10, **dernière époque**.

À savoir avant de citer un chiffre :

- **Une seule graine (0)** pour le réseau de base, le teacher, tout l'élagage et toute la quantification. Seule la
  distillation a trois graines. L'écart entre deux graines atteint 1 point (ResNet-14 largeur 16 seul : 89,08 à
  90,11) : un écart de quelques dixièmes sur une graine ne prouve rien.
- `--seed` fixe l'initialisation et l'ordre des images, pas les opérations du GPU : relancer une commande ne redonne
  pas le chiffre au centième.
- Pas de jeu de validation : toutes les précisions sont lues sur le jeu de test, comme au jour 1.
- Les MAC sont ceux de torchinfo (`total_mult_adds`).
- Latence Pi : une image, un fil, médiane de 200 inférences (banc du cours, groupe `prof`, dépôts 10 à 18).

## Reproduire

```bash
cd ~/Projects/fast_efficient_deep_learning
export PYTHONPATH=$PWD/cours/jour2/scripts/pylib     # torchinfo : pip install --target cours/jour2/scripts/pylib --no-deps torchinfo
PY=~/Projects/resnet-zedboard/venv/bin/python
$PY cours/jour2/scripts/mesures.py base distillation elagage structure int8 pi dat
$PY cours/jour2/scripts/quantif_poids.py cours/jour2/scripts/out/base_r14w32/*.pt
```

`mesures.py` lance les commandes ci-dessous (outils des étudiants) avec `EFFDL_SUIVI=http://127.0.0.1:9`,
`--group prof --code x` et `--chkpt_path cours/jour2/scripts/out/NOM/` : rien n'arrive sur la page de la classe.
Chaque résultat est dans `scripts/out/NOM/resultat.json` (non versionné, comme les `.pt` et `.onnx`) ; le résumé
versionné est `scripts/resultats.json` (commande exacte, config, précision, mesure Pi complète de chaque réseau).
Dans les commandes ci-dessous, `base.pt` et `teacher.pt` désignent les checkpoints
`scripts/out/base_r14w32/32111bcd.pt` et `scripts/out/teacher_r14w64/91d4ea0b.pt`.

## Réseaux de départ

| Réseau | Commande | Paramètres | MAC | Précision | Latence Pi |
|---|---|---|---|---|---|
| Base : ResNet-14 largeur 32 | `main.py --blocks 2 2 2 --widths 32 --seed 0` | 696 618 | 105 745 866 | 91,86 % | 8,023 ms |
| Teacher : ResNet-14 largeur 64 | `main.py --blocks 2 2 2 --widths 64 --seed 0` | 2 777 674 | 421 206 922 | 93,26 % | 28,299 ms |

Jour 1, mêmes architectures, autre script : 91,64 % et 93,57 %. La Pi retrouve la précision de PyTorch à une image
près (base : 91,85 % sur la Pi).

## 1. Distillation

`main.py [architecture] --seed G` contre `main.py [architecture] --seed G --teacher teacher.pt --temperature 4 --alpha 0.9`,
30 époques dans les deux cas. Teacher : ResNet-14 largeur 64 à 93,26 %.

| Student | Paramètres | | Graine 0 | Graine 1 | Graine 2 | Moyenne |
|---|---|---|---|---|---|---|
| ResNet-8 largeur 16 (défaut) | 78 042 | seul | 85,38 | 84,86 | 85,05 | 85,10 |
| | | avec teacher | 87,17 | 87,39 | 87,17 | 87,24 |
| ResNet-14 largeur 16 (`--blocks 2 2 2 --widths 16`) | 175 258 | seul | 89,08 | 89,18 | 90,11 | 89,46 |
| | | avec teacher | 90,53 | 90,47 | 90,41 | 90,47 |

Gain moyen : +2,15 points pour le ResNet-8, +1,01 point pour le ResNet-14 largeur 16. Pour le ResNet-8, le plus
mauvais run distillé (87,17) dépasse le meilleur run seul (85,38) de 1,79 point. Pour le ResNet-14 largeur 16,
l'écart minimal n'est que de 0,30 point (90,41 contre 90,11) : la graine 2 seule est nettement au-dessus des deux
autres. Avec le teacher, les trois graines passent 90 % ; seule, une sur trois.
Non fait : autres températures, autres alpha, autre teacher.

## 2. Élagage non structuré du réseau de base

`prune.py base.pt --amount A --epochs 5 --lr 0.01 --seed 0`. Élagage global par valeur absolue sur les
694 368 poids des convolutions et de la couche dense (les 2 250 paramètres de BatchNorm et de biais ne sont pas
touchés). La précision sans fine-tuning est celle que `prune.py` affiche juste après l'élagage.
Fichiers : `fig/elagage_sans.dat`, `fig/elagage_avec.dat` (colonnes `taux restants acc`).

| Retiré | Poids restants | Sans fine-tuning | Avec 5 époques (lr 0,01) |
|---|---|---|---|
| 0 % | 694 368 | 91,86 | |
| 50 % | 347 184 | 90,91 | 91,79 |
| 70 % | 208 310 | 79,00 | 91,63 |
| 80 % | 138 874 | 48,01 | 91,24 |
| 90 % | 69 437 | 18,38 | 89,81 |
| 95 % | 34 718 | 10,33 | 86,22 |

Sur la Pi, le réseau élagué à 90 % (ONNX de même forme, 70 567 valeurs non nulles sur 695 498) : 89,82 %,
**8,042 ms** contre 8,023 ms pour le réseau de base, même taille de fichier (2,789 Mo). Les zéros n'accélèrent
rien avec onnxruntime et ne réduisent pas le fichier.
Non fait : élagage itératif (plusieurs pas), élagage couche par couche, fine-tuning plus long.

## 3. Élagage structuré du réseau de base

`prune.py base.pt --structured --amount A --epochs 10 --lr 0.01 --seed 0`. Dans chaque bloc, la fraction A des
filtres de la première convolution est retirée (plus petites normes L1), même fraction dans tous les blocs.
Fichier : `fig/structure.dat`.

| Réseau | Filtres internes par bloc | Paramètres | MAC | Sans fine-tuning | Après 10 époques | Latence Pi | Débit Pi (4 fils) |
|---|---|---|---|---|---|---|---|
| Base | 32 32 64 64 128 128 | 696 618 | 105 745 866 | | 91,86 | 8,023 ms | 377 img/s |
| 25 % retirés | 24 24 48 48 96 96 | 525 898 | 79 793 386 | 78,32 | 92,01 | 6,262 ms | 464 img/s |
| 50 % retirés | 16 16 32 32 64 64 | 355 178 | 53 840 906 | 31,90 | 90,98 | 4,449 ms | 647 img/s |
| 75 % retirés | 8 8 16 16 32 32 | 184 458 | 27 888 426 | 10,06 | 89,62 | 2,716 ms | 923 img/s |
| ResNet-14 largeur 16 entraîné directement (graine 0) | 16 16 32 32 64 64, sorties 16 32 64 | 175 258 | 26 658 538 | | 89,08 | 2,455 ms | 1 186 img/s |

Lecture honnête : à 75 %, le réseau élagué (184 458 paramètres, 89,62 %, 2,716 ms) n'est pas meilleur que le
ResNet-14 largeur 16 entraîné directement, qui est un peu plus petit et un peu plus rapide, et dont les trois
graines donnent 89,08, 89,18 et 90,11 (moyenne 89,46). Le réseau élagué a coûté 30 + 10 époques, l'autre 30.
Le 92,01 % à 25 % (au-dessus de la base à 91,86 %) est dans le bruit d'une graine, avec 10 époques de plus.
La latence suit les MAC : 105,7 M → 8,02 ms, 53,8 M → 4,45 ms, 27,9 M → 2,72 ms.
Ces trois mesures ont été faites avec la version de `prune.py` du commit ad672ad ; la version finale lit le type
de convolution bloc par bloc (même calcul pour un réseau standard, vérifié numériquement, mesures non relancées).
Non fait : classement global des filtres (taux différent par bloc), élagage des sorties de bloc et des raccourcis,
convolutions groupées (refusées par `prune.py`).

## 4. Quantification

### 4a. Entiers 8 bits par onnxruntime (réseau de base)

`quantize.py base.onnx --calibration 500` : quantification statique, format QDQ, poids int8 avec une échelle par
filtre, activations uint8, calibration sur 500 images d'entraînement (graine 0), entrée et sortie en float32.

| Fichier | Taille | Précision onnxruntime x86 | Précision Pi | Latence Pi | Débit Pi (4 fils) | Mémoire Pi |
|---|---|---|---|---|---|---|
| `base.onnx` (float32) | 2 788 939 octets | 91,85 % | 91,85 % | 8,023 ms | 377 img/s | 7,0 Mo |
| `base-int8.onnx` | 746 422 octets | 91,83 % | 91,82 % | 2,338 ms | 1 439 img/s | 6,0 Mo |

**La Pi accepte le fichier int8 tel quel** (QDQ, par canal) : onnxruntime le fusionne en `QLinearConv` (92 % du
temps) et `QLinearAdd` (6 %). Latence divisée par 3,43, fichier par 3,74, perte de 0,03 point sur la Pi. La
précision diffère d'une image entre x86 et Pi pour le fichier int8.

Autres essais du même outil, à titre de contrôle :

| Modèle | Float | Int8 | Où |
|---|---|---|---|
| ResNet-14 largeur 32 du jour 1 (`cours/jour1/scripts/r14w32.onnx`) | 91,64 %, 8,042 ms | 91,64 %, 2,363 ms | Pi |
| ResNet-8 entraîné 2 époques sur kaboul, quantifié sur kaboul (onnxruntime 1.32) | 54,94 %, 1,186 ms | 54,76 %, 0,510 ms | Pi |
| ResNet-14 largeur 64 séparable du jour 1 | 92,42 % | 92,35 % (92,52 % avec `--per_tensor`) | x86 seulement |
| ResNet-14 largeur 64 groupes de 4 du jour 1 | 92,19 % | 92,08 % (92,21 % avec `--per_tensor`) | x86 seulement |

Sur un réseau mixte (étages 2 et 3 séparables) entraîné une seule époque sur kaboul, l'int8 a perdu 8 points
(58,05 → 49,99 %) : réseau non convergé, une seule observation, à ne pas généraliser, mais les étudiants peuvent
tomber dessus.

### 4b. Quantification simulée des poids seuls

`quantif_poids.py base.pt` (5 époques, lr 0,01, graine 0). Poids des convolutions et de la couche dense quantifiés
(uniforme symétrique, une échelle par filtre) ; activations, BatchNorm et biais en flottants. Le fine-tuning passe
par un straight-through estimator. Taille = poids sur N bits + reste sur 32 bits (calcul, pas un fichier).
Fichiers : `fig/quantif_ptq.dat`, `fig/quantif_qat.dat`, `fig/quantif_ref.dat` (colonnes `bits acc`).

| Bits | Taille calculée | Sans fine-tuning | Avec 5 époques (STE) |
|---|---|---|---|
| 32 (flottant) | 2 786,5 ko | 91,86 | |
| 8 | 703,4 ko | 91,85 | 91,69 |
| 6 | 529,8 ko | 91,85 | 91,69 |
| 4 | 356,2 ko | 89,95 | 91,50 |
| 3 | 269,4 ko | 74,78 | 91,35 |
| 2 | 182,6 ko | 10,29 | 85,19 |

À 8 et 6 bits le fine-tuning n'apporte rien (91,69 contre 91,85 : il fait même perdre 0,16 point, dans le bruit).
Il devient utile à partir de 4 bits. « 2 bits » veut dire ici trois niveaux (-1, 0, +1 fois l'échelle).
Non fait : quantification des activations en dessous de 8 bits, mesure sur la Pi (onnxruntime n'exécute pas ces
largeurs : le gain en taille est théorique).

## Outils : ce qui a été testé

- berthier (torch 2.11, onnxruntime 1.18) : toutes les mesures ci-dessus.
- kaboul (python3.11, torch 2.4.1, torchvision 0.19.1, RTX 3060), dans un dossier neuf supprimé ensuite : `main.py`
  seul, avec `--init`, avec `--teacher`, `--separable 0 1 1` ; `prune.py` non structuré et structuré (réseau
  standard et réseau mixte séparable) ; `export_onnx.py` sur un checkpoint élagué ; `quantize.py`. Une époque ou
  deux à chaque fois, serveur de suivi injoignable (runs locaux). Version finale des fichiers retestée.
  onnxruntime 1.32.0 y a été installé par `pip install --target` dans le dossier de test (avec flatbuffers, comme
  le ferait `--user` d'après `pip install --user --dry-run`), pas par `--user` : le dossier personnel n'a pas été
  modifié. La commande `--user` elle-même n'a donc pas été exécutée.
- Essai réel avec le serveur de suivi local (`EFFDL_SUIVI=http://127.0.0.1:8796`, groupe `prof`) : trois runs,
  notés « essai jour 2 » : f5380d29 (distillation, 2 époques), 2916bf40 (élagage structuré 50 %, 1 époque),
  e2a37ced (élagage non structuré 80 %, 1 époque). Ils sont sur la page de la classe.
- Banc Pi : 13 dépôts du groupe `prof` (numéros 6 à 18).

## Ce qui n'a pas marché ou reste à savoir

- `quant_pre_process` d'onnxruntime 1.18 échoue en inférence de forme symbolique sur nos ONNX (« Incomplete
  symbolic shape inference ») : `quantize.py` la saute (`skip_symbolic_shape=True`), l'inférence de forme d'ONNX
  suffit. Non vérifié : si elle passerait avec onnxruntime 1.32.
- Un dépôt `submit.py` a échoué une fois par le tunnel (`cannot reach the server: The read operation timed out`,
  le fichier n'est pas arrivé à la Pi) ; relancé aussitôt, il est passé en 6 s. Cause non cherchée.
- `prune.py --structured` refuse les convolutions groupées (dès qu'un étage en a).
- La page Résultats reçoit `inner` dans la config d'un run élagué ; les paramètres et MAC envoyés sont ceux du
  réseau réduit. Pour un élagage non structuré, `params` reste le nombre total et la config porte
  `nonzero_weights` et `prunable_weights`. La config porte aussi `accuracy_after_pruning` (avant fine-tuning).
- Un checkpoint du jour 1 (`cours/jour1/scripts/*.pt`, poids seuls) n'est pas accepté par `--teacher` ni par
  `prune.py` : il faut un checkpoint `{"config", "state_dict"}` écrit par `main.py`. `--init` et `export_onnx.py`
  l'acceptent avec les arguments d'architecture.
- `.effdl.json` à la racine contient maintenant le groupe `prof` et le code de la classe (fichier ignoré par git).
