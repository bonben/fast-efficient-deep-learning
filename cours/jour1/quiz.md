# Questions du quiz du jour 1 : un ResNet, couche par couche

Réseau : ResNet-8 de largeur 16 (celui du premier entraînement), 78 042 paramètres, 12,5 millions de MAC.
Chaque question a son schéma (image `Qn.png`, la page du support) affiché avec la question.
Les questions sont servies par le quiz de cours de berthier (`~/Projects/quiz`, jeu `enseirb-2026-jour1`).

## Q1. Première convolution (3 feature maps 32×32 vers 16 feature maps 32×32, 3×3, padding 1, sans biais)

| Question | Réponse |
|---|---|
| Combien de kernels dans un filter ? | 3 (un par feature map d'entrée) |
| Combien de poids dans un filter ? | 27 (3 kernels de 3 × 3) |
| Combien de multiplications pour une valeur de sortie ? | 27 |
| Combien de paramètres pour la couche ? | 432 (16 × 27) |
| Combien de MAC pour la couche ? | 442 368 (432 × 32 × 32) |

## Q2. BatchNorm et ReLU (16 feature maps 32×32)

| Question | Réponse |
|---|---|
| Paramètres appris dans la BatchNorm ? | 32 (gain et décalage par feature map) |
| Paramètres dans la ReLU ? | 0 |
| Opérations par valeur à l'inférence ? | BatchNorm : une multiplication et une addition ; ReLU : une comparaison |

## Q3. Bloc 1 (deux convolutions 3×3 de 16 vers 16, en 32×32)

| Question | Réponse |
|---|---|
| Paramètres d'une convolution ? | 2 304 (9 × 16 × 16) |
| MAC de cette convolution ? | 2 359 296 (2 304 × 32 × 32) |
| Paramètres du bloc, BatchNorm comprises ? | 4 672 (2 × 2 304 + 2 × 32) |
| Paramètres du raccourci ? | 0 |

## Q4. Changement d'étage (premier bloc du deuxième étage, stride 2)

| Question | Réponse |
|---|---|
| Forme de la sortie du bloc ? (QCM : 32×32×32, 32×16×16, 16×16×16, 64×16×16) | 32×16×16 |
| Conv 3×3, 16 vers 32, stride 2 : paramètres, MAC ? | 4 608 ; 1 179 648 |
| Conv 3×3, 32 vers 32 : paramètres, MAC ? | 9 216 ; 2 359 296 |
| Raccourci 1×1, stride 2 : paramètres, MAC ? | 512 ; 131 072 |

## Q5. Couche dense (64 entrées, 10 sorties, avec biais)

| Question | Réponse |
|---|---|
| Multiplications pour une sortie ? | 64 |
| Paramètres de la couche ? | 650 (64 × 10 + 10) |
| MAC de la couche ? | 640 |

## Q6. Le réseau entier (sans les BatchNorm)

| Question | Réponse |
|---|---|
| Quel bloc a le plus de paramètres ? (QCM : bloc 1, bloc 2, bloc 3, couche dense) | bloc 3 : 57 344, soit 74 % |
| Quel bloc demande le plus de MAC ? (QCM : bloc 1, bloc 2, bloc 3, couche dense) | bloc 1 : 4,72 M ; blocs 2 et 3 : 3,67 M chacun |
