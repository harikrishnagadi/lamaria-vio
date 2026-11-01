#!/bin/zsh
# uzhfpv_k_grid.sh: speedup K (--lm_keep --lm_rtol 1e-3) spent on faster updates, UZH-FPV dev flights only (same 4 as the
# earlier grid). Rule, fixed before running: lowest dev mean live 4-DoF ATE among configs <= 100% solver busy on every dev
# flight; the earlier grid's A (1.61 m) is the bar. KA = K, 240 s every 8 s | K4 = every 4 s | K2 = every 2 s | KB = 60 s every 2 s
DEV="indoor_forward_3 indoor_45_2 outdoor_forward_1 outdoor_45_1"; K="--lm_keep --lm_rtol 1e-3"
for cfg in "KA:$K" "K4:$K --every 4" "K2:$K --every 2" "KB:$K --span 60 --every 2"; do
  tag=${cfg%%:*}; ba=${cfg#*:}
  for s in ${=DEV}; do TAG=out_$tag KF=10 BA="$ba" zsh ~/paper/lamaria_code/drone/drone_run.sh $s | sed "s/^/$tag /"; done
done
echo "K GRID DONE $(date)"
