#!/bin/bash
# Repart d'un suivi vide : la base et les fichiers ONNX sont déplacés dans data/archives/<date>/ (rien n'est effacé).
set -euo pipefail
cd "$(dirname "$0")/data"
d=archives/$(date +%Y%m%d-%H%M%S)
mkdir -p "$d"
systemctl --user stop effdl-suivi
[ -f suivi.sqlite ] && mv suivi.sqlite "$d/"
[ -d onnx ] && mv onnx "$d/"
systemctl --user start effdl-suivi
echo "suivi vidé, ancien contenu dans suivi/data/$d"
