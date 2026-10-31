#!/bin/zsh
# frozen on dev (dev mean causal 0.493): LS = loops + stereo 2 px <5 m + online toe from 60 s + odo trans 0.1 m + live scale.
# stereo caches for the other walks in parallel (each crashes after writing its cache: span 60 at t=1e5 has no keyframes), then runs one at a time
S=/private/tmp/claude-501/-Users-hari-paper/50cd1b1f-af1d-4728-bd64-ad74579bff5f/scratchpad; cd $S
W="R_01_easy:f01 R_02_easy:f02 R_03_easy:f03 R_08_hard:b08 R_09_hard:b09 R_10_hard:b10 R_11_5cp:r11 R_12_10cp:r12 R_13_15cp:r13"
for x in ${=W}; do OTAG=_stcache ./onl.sh ${x%%:*} ${x##*:} 60 100000 --stereo 2 --stereo_zmax 5 > /dev/null 2>&1 & done; wait
for x in ${=W}; do OTAG=_stLS ./onl.sh ${x%%:*} ${x##*:} 240 8 --online_loops --stereo 2 --stereo_zmax 5 --toe_online 60 --odo_sigma 0.01 0.1 --live_scale; done
