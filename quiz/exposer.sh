#!/bin/bash
# Ouvre ou ferme l'accès public au quiz, par Tailscale Funnel depuis berthier (port 10000).
# C'est une mise en ligne publique : à lancer par Mathieu, pas par un agent.
# Usage : ./exposer.sh ouvrir | fermer | etat
set -euo pipefail
PORT=10000
CIBLE=http://127.0.0.1:8795
case "${1:-etat}" in
  ouvrir) tailscale funnel --bg --https=$PORT "$CIBLE"; tailscale funnel status ;;
  fermer) tailscale funnel --https=$PORT off; tailscale funnel status ;;
  etat)   tailscale funnel status ;;
  *) echo "usage : $0 ouvrir | fermer | etat"; exit 1 ;;
esac
