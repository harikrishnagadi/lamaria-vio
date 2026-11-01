#!/bin/zsh
# uzhfpv_dev_grid.sh: drone config on the 4 UZH-FPV dev flights only (lowest-numbered per setup; fixed before tuning).
# Rule (fixed before running): lowest dev mean live 4-DoF ATE among configs whose solver stays <= 100% busy on every dev flight.
# A = LaMAria frozen (kf 10 = 3 Hz, 240 s windows every 8 s) | B = 60 s windows every 2 s | C = B + kf every 5 | D = kf 3, 30 s every 1 s
while pgrep -f '[r]un_uzhfpv_all.sh|[r]erun_if10.sh' > /dev/null; do sleep 30; done
DEV="indoor_forward_3 indoor_45_2 outdoor_forward_1 outdoor_45_1"
for cfg in "A:10:" "B:10:--span 60 --every 2" "C:5:--span 60 --every 2" "D:3:--span 30 --every 1"; do
  IFS=: read tag kf ba <<< "$cfg"
  for s in ${=DEV}; do TAG=out_$tag KF=$kf BA="$ba" zsh ~/paper/lamaria_code/drone/drone_run.sh $s | sed "s/^/$tag /"; done
done
echo "DEV GRID DONE $(date)"
