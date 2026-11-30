# Quiz de cours

Les étudiants répondent sur leur poste ou leur téléphone, l'enseignant ouvre les questions une à une et projette
la répartition des réponses. Tourne sur berthier (pas sur la Raspberry Pi, réservée aux mesures), sans dépendance.

| Action | Commande ou adresse |
|---|---|
| Lancer | service utilisateur `effdl-quiz` de berthier (démarre avec la session ; `systemctl --user restart effdl-quiz`, journal : `journalctl --user -u effdl-quiz`). À la main : `python3 serveur.py` (port 8795, écoute locale) |
| Installer le service ailleurs | copier `effdl-quiz.service` dans `~/.config/systemd/user/`, puis `systemctl --user enable --now effdl-quiz` |
| Rendre accessible à la salle | `./exposer.sh ouvrir` : adresse publique https://roustam.tail998fff.ts.net:10000 ; `./exposer.sh fermer` ensuite |
| Page des étudiants | l'adresse publique ; ils donnent leur prénom |
| Page de l'enseignant | `/prof?cle=…`, la clé est dans `cle.txt` |
| Page d'accueil à projeter | la page de l'enseignant tant qu'aucune question n'est ouverte : adresse, QR code, participants connectés. L'adresse vient de `adresse.txt` ; si elle change, refaire le QR code avec `faire_qr.py` |
| Changer les questions | `questions.json` (relu à chaque requête) ; images dans `images/` |
| Lire les réponses | `quiz.sqlite`, table `reponse` (question, nom, valeur, date ; la colonne groupe reste vide) |

Déroulé d'une question : ouvrir (les étudiants répondent, la réponse reste modifiable), fermer (la répartition
s'affiche sur la page de l'enseignant), corriger (la bonne réponse et son calcul s'affichent partout), question
suivante. Une réponse numérique s'écrit avec ou sans espaces. Un QCM a un champ `choix` et l'indice de la bonne
réponse.
