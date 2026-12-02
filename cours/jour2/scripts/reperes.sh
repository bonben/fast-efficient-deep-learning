#!/bin/bash
# Reperes des fiches du TP jour 2, mesures sur le reseau de la classe du 2/12 au soir
# (--blocks 2 3 2 --widths 16 --separable 0 1 1, 175 epoques, graine 0). Rien n'est envoye a la page de la classe.
# Usage : cours/jour2/scripts/reperes.sh [elagage] [quantif] [distillation]   (depuis la racine du depot)
set -u
export PYTHONPATH=$PWD/cours/jour2/scripts/pylib EFFDL_SUIVI=http://127.0.0.1:9
PY=${PY:-$HOME/Projects/resnet-zedboard/venv/bin/python}
O=cours/jour2/scripts/out
C=$(ls $O/classe_r232w16sep/*.pt | head -1); X=${C%.pt}.onnx
T=$(ls $O/teacher_r14w64/*.pt | head -1)
R=$O/reperes; mkdir -p $R
COMMUN="--group prof --code x --seed 0"
run() { n=$1; shift; mkdir -p $R/$n; echo "== $n : $*"; "$@" --chkpt_path $R/$n $COMMUN > $R/$n/sortie.log 2>&1; grep -E "Step|after|Remaining|parameters" $R/$n/sortie.log | tail -4; }
for quoi in "$@"; do case $quoi in
elagage)
  $PY prune.py $C --amount 0.5 --sensitivity $COMMUN > $R/sensibilite.log 2>&1; cat $R/sensibilite.log | tail -22
  for a in 0.3 0.5 0.7 0.8; do run poids_$a $PY prune.py $C --amount $a --epochs 12; done
  run poids_0.7_4etapes $PY prune.py $C --amount 0.7 --epochs 12 --steps 4
  run poids_0.7_local $PY prune.py $C --amount 0.7 --epochs 12 --local
  run poids_0.7_hasard $PY prune.py $C --amount 0.7 --epochs 12 --criterion random
  for a in 0.25 0.5; do run filtres_$a $PY prune.py $C --amount $a --structured --epochs 12; done
  run filtres_0.5_4etapes $PY prune.py $C --amount 0.5 --structured --epochs 12 --steps 4
  run filtres_0.5_hasard $PY prune.py $C --amount 0.5 --structured --epochs 12 --criterion random
  ;;
quantif)
  mkdir -p $R/q; cp $X $R/q/classe.onnx; [ -f $X.data ] && cp $X.data $R/q/classe.onnx.data
  q() { n=$1; shift; echo "== $n"; $PY quantize.py $R/q/classe.onnx -o $R/q/$n.onnx "$@" 2>&1 | grep -E "onnx |Weights" ; }
  q int8; q int8_couche --per_tensor
  for b in 6 5 4 3 2; do q int$b --bits $b; done
  q int4_couche --bits 4 --per_tensor; q int4_extremes --bits 4 --keep_first_last; q int3_extremes --bits 3 --keep_first_last
  q int8_percentile --method percentile; q int8_entropie --method entropy
  for c in 10 50 2000; do q int8_cal$c --calibration $c; done
  ;;
distillation)
  A="--blocks 2 3 2 --widths 16 --separable 0 1 1 --epochs 175"
  for t in 2 4 8; do run distill_T$t $PY main.py $A --teacher $T --temperature $t; grep "Epoch: 174" $R/distill_T$t/sortie.log; done
  run distill_alpha05 $PY main.py $A --teacher $T --alpha 0.5; grep "Epoch: 174" $R/distill_alpha05/sortie.log
  B="--blocks 2 2 2 --widths 16 --separable 0 1 1 --epochs 175"
  run petit_seul $PY main.py $B; grep "Epoch: 174" $R/petit_seul/sortie.log
  run petit_distill $PY main.py $B --teacher $T; grep "Epoch: 174" $R/petit_distill/sortie.log
  ;;
esac; done
