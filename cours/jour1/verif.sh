#!/bin/sh
# Compile et rapporte les débordements, avec le titre de la page concernée.
latexmk -pdf -interaction=nonstopmode -halt-on-error jour1.tex > build.log 2>&1 || { grep -n "^!" -A8 jour1.log | head -30; exit 1; }
awk '/^\[[0-9]+/ || /\[[0-9]+$/ {} /Overfull/ {print}' jour1.log | sed 's/ detected at line / L/; s/ in paragraph at lines / L/; s/ in alignment at lines / L/' | while read a b c d e l; do
  n=$(echo "$l" | sed 's/L//; s/--.*//'); t=$(awk -v n="$n" 'NR<=n && /frametitle/ {t=$0} END{print t}' jour1.tex)
  echo "$b $c $d | $t"; done
pdfinfo jour1.pdf | grep Pages
