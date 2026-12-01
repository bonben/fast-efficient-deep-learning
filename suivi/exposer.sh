#!/bin/bash
# Ouvre ou ferme l'accès public à la page du cours, par Tailscale Funnel depuis berthier (port 10000) :
#   /       page du cours et suivi des entraînements (service effdl-suivi, port local 8796)
#   /quiz   quiz de cours (service quiz, port local 8795)
# C'est une mise en ligne publique : à lancer par Mathieu ou à sa demande.
# Usage : ./exposer.sh ouvrir | fermer | etat
set -euo pipefail
PORT=10000
case "${1:-etat}" in
  ouvrir) tailscale funnel --bg --https=$PORT --set-path /quiz http://127.0.0.1:8795
          tailscale funnel --bg --https=$PORT http://127.0.0.1:8796
          tailscale funnel status ;;
  fermer) tailscale funnel --https=$PORT off; tailscale funnel status ;;
  etat)   tailscale funnel status ;;
  *) echo "usage : $0 ouvrir | fermer | etat"; exit 1 ;;
esac
