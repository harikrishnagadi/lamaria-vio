#!/bin/bash
# runall.sh: job.sh over the remaining walks, 4 at a time, longest first
S=/private/tmp/claude-501/-Users-hari-paper/50cd1b1f-af1d-4728-bd64-ad74579bff5f/scratchpad
for x in R_10_hard:b10 R_13_15cp:r13 R_09_hard:b09 R_12_10cp:r12 R_08_hard:b08 R_11_5cp:r11 R_07_medium:f07 R_06_medium:f06 R_05_medium:f05 R_04_medium:f04 R_03_easy:f03 R_02_easy:f02; do
  while [ $(pgrep -f "job.sh R_" | wc -l) -ge 4 ]; do sleep 20; done
  nohup $S/job.sh ${x%%:*} ${x#*:} > $S/job_${x#*:}.out 2>&1 &
  sleep 2
done
wait
