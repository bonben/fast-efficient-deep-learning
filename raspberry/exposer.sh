#!/bin/bash
# Ouvre ou ferme l'accès public au serveur de mesure, par Tailscale Funnel depuis berthier.
# La Pi reste branchée sur berthier ; les étudiants passent par l'adresse HTTPS affichée.
# C'est une mise en ligne publique : à lancer par Mathieu, pas par un agent.
# Usage : ./exposer.sh ouvrir | fermer | etat
set -euo pipefail
PORT=8443                       # 443 est pris par Roustam (accès tailnet seulement)
CIBLE=http://192.168.60.227:8000
case "${1:-etat}" in
  ouvrir) tailscale funnel --bg --https=$PORT "$CIBLE"; tailscale funnel status ;;
  fermer) tailscale funnel --https=$PORT off; tailscale funnel status ;;
  etat)   tailscale funnel status ;;
  *) echo "usage : $0 ouvrir | fermer | etat"; exit 1 ;;
esac
