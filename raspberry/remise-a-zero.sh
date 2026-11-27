#!/bin/bash
# Vide le classement : la base et les fichiers reçus sont archivés sur la Pi, rien n'est effacé.
# Usage : ./remise-a-zero.sh [hôte ssh]
set -euo pipefail
PI=${1:-raspberry}
ssh "$PI" 'set -e; cd ~/effdl-bench; sudo systemctl stop effdl-bench
  A=archives/$(date +%Y-%m-%d_%H%M%S); mkdir -p $A
  [ -f bench.sqlite ] && mv bench.sqlite $A/; mv soumissions $A/; mkdir soumissions
  sudo systemctl start effdl-bench; echo "classement vidé, ancien contenu dans ~/effdl-bench/$A"'
