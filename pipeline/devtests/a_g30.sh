#!/bin/bash
# a_g30.sh: option (a) (results/debate.md): our offline final on the grid-30 Basalt bases (visloc_run/vio_g30), dev R_04-R_07;
# Basalt-alone ATE grid 50 vs 30, then the final's ATE / 30 s noise, against base (grid 50) .281/.261/.620/.428
cd ~/paper/lamaria_runs/speed; source ~/miniconda3/etc/profile.d/conda.sh; conda activate gtsam_tbb; export VDIR=vio_g30
one(){ s=$1; t=$2; until [ -s ../../lamaria_code/visloc_run/vio_g30/$s.tum ]; do sleep 60; done
  OTAG=_g30 ./prof.sh $s $t --jobs 4
  b50=$(evo_ape tum ~/paper/lamaria_runs/${s}_gt.tum ../../lamaria_code/visloc_run/vio_ref/$s.tum -as --t_max_diff 0.1 2>/dev/null | grep -a rmse | awk '{print $2}')
  b30=$(evo_ape tum ~/paper/lamaria_runs/${s}_gt.tum ../../lamaria_code/visloc_run/vio_g30/$s.tum -as --t_max_diff 0.1 2>/dev/null | grep -a rmse | awk '{print $2}')
  echo "$(python noise.py $s g30 off_${t}_g30.txt)  Basalt-alone grid50 $b50 grid30 $b30  last $(grep -a '^window' off_${t}_g30.txt.log | tail -1 | grep -o 'kfs [0-9]* lm [0-9]*')"; }
one R_04_medium g04 & one R_05_medium g05 & one R_06_medium g06 & one R_07_medium g07 & wait
