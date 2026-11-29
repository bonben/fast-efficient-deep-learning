# Serveur de mesure sur Raspberry Pi

Les groupes déposent un fichier ONNX (page web ou `submit.py`). Le fichier entre dans une file d'attente, la
Raspberry Pi 5 le mesure seule, un modèle à la fois, et le résultat alimente le classement. Aucun code
d'étudiant n'est exécuté : seulement un graphe ONNX, par onnxruntime, dans un processus séparé limité en temps
(25 min) et en mémoire (3 Go).

## Ce qui est mesuré

| Mesure | Méthode |
|---|---|
| Précision | les 10 000 images de test de CIFAR-10, images float32 dans [0, 1], sans normalisation |
| Latence | une image à la fois, 1 fil d'exécution, cœur 3 réservé à la mesure, médiane de 200 inférences après 30 d'échauffement |
| Débit | images par seconde sur tout le jeu de test, 4 fils (lots de 100 si le lot est dynamique) |
| Mémoire | pic de mémoire résidente ajouté par le chargement et l'exécution du modèle (coût fixe d'onnxruntime retiré) |
| Taille | taille du fichier, nombre de paramètres stockés, nombre de paramètres non nuls |
| Profil | part du temps d'inférence par type d'opérateur (profileur d'onnxruntime) |

Classement : meilleur modèle de chaque groupe ; sont classés les modèles à 90 % de précision ou plus, du plus
rapide au plus lent ; les autres apparaissent en gris. Le seuil se change par la variable `EFFDL_THRESHOLD` du
service. Le gouverneur de fréquence passe en `performance` tant que le service tourne.

Un fichier est refusé avec un message explicite s'il n'est pas un ONNX valide, si l'entrée n'est pas
(N, 3, 32, 32), si la sortie n'est pas (N, 10), si les poids sont dans un fichier `.data` séparé, s'il dépasse
64 Mo, ou s'il est trop lent. Un groupe a au plus 2 dépôts en attente ; un fichier déjà déposé n'est pas remesuré.

## Utilisation

Tout se lance depuis berthier, dans ce dossier.

| Action | Commande |
|---|---|
| Installer ou mettre à jour | `./installer.sh` |
| Lire le code de la classe | `ssh raspberry cat effdl-bench/code.txt` |
| Changer le code | écrire le nouveau dans `~/effdl-bench/code.txt` sur la Pi (pris en compte tout de suite) |
| Fermer les dépôts | vider ce fichier |
| Vider le classement | `./remise-a-zero.sh` (archive l'ancien contenu sur la Pi) |
| Journal | `ssh raspberry journalctl -u effdl-bench -f` |
| Arrêter, relancer | `ssh raspberry sudo systemctl stop effdl-bench` (ou `start`) |

Sur la Pi, tout est dans `~/effdl-bench` : `app/` (le code), `venv/`, `bench.sqlite`, `soumissions/` (tous les
fichiers reçus, numérotés), `archives/`. Le service démarre avec la Pi.

## Accès des étudiants

Depuis berthier, la page est sur http://192.168.60.227:8000. Deux façons de la rendre accessible à la salle :

1. **La Pi reste sur berthier** : `./exposer.sh ouvrir` publie le serveur par Tailscale Funnel et affiche
   l'adresse HTTPS à donner aux étudiants ; `./exposer.sh fermer` la retire. C'est une adresse publique : le
   code de la classe protège les dépôts, le classement reste lisible par qui a l'adresse. Ouvert le 29/11/2026 :
   https://roustam.tail998fff.ts.net:8443, vérifié par la route Internet. Reste à vérifier sur place que le
   port 8443 sort du réseau de la salle.
2. **La Pi est dans la salle**, branchée sur le réseau : les étudiants utilisent `http://<adresse de la Pi>:8000`.

Dans les deux cas, donner l'adresse aux étudiants (`export EFFDL_SERVER=...`) ou la mettre dans
`DEFAULT_SERVER` de `submit.py`.

## Références mesurées le 27/11/2026

| Modèle | Précision | Latence | Débit | Mémoire | Paramètres |
|---|---|---|---|---|---|
| ResNet-14, largeur 64 | 94,34 % | 28,3 ms | 115 img/s | 20,5 Mo | 2 775 434 |
| ResNet-8, largeur 16 | 85,98 % | 1,20 ms | 2 411 img/s | 3,0 Mo | 77 708 |

Précision identique à celle de PyTorch sur GPU à 2 images près (94,32 % et 85,98 %). Deux mesures du même
fichier : 28,28 ms et 28,27 ms.
