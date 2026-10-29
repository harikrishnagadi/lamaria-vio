#!/bin/bash
# job.sh <seq> <tag>: one walk end to end with refinement-on Basalt VIO, then our BA (bzr.sh); prints each stage's time
R=~/paper/lamaria_code/visloc_run; S=/private/tmp/claude-501/-Users-hari-paper/50cd1b1f-af1d-4728-bd64-ad74579bff5f/scratchpad; q=$1; t=$2
t0=$(date +%s); $R/run_vio_ref.sh $q >> $R/vio_ref/all.out 2>&1; t1=$(date +%s)
$S/bzr.sh $q $t > $S/bzr_$t.out 2>&1; t2=$(date +%s)
echo "$q TIMING: Basalt VIO $((t1 - t0)) s, our BA $((t2 - t1)) s, total $((t2 - t0)) s" | tee -a $S/bzr_$t.out
