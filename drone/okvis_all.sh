#!/bin/zsh
# okvis_all.sh: OKVIS2 on every prepared UZH-FPV flight (okvis_run.sh), one at a time
for d in ~/paper/drone/prep/{indoor,outdoor}_*(/); do s=${d:t}; [ -s $d/okvis/okvis.tum ] && continue; zsh ~/paper/lamaria_code/drone/okvis_run.sh $s; done
echo "OKVIS ALL DONE $(date)"
