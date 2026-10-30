#!/bin/bash
# after onl_dev.sh: pick span/every by dev mean causal ATE (R_04-R_07) among settings whose solver kept up (busy < 100% on every
# dev walk), fixed before any other walk runs; then that setting on R_01-R_03, R_08-R_13 (caches in parallel, runs one at a time)
S=/private/tmp/claude-501/-Users-hari-paper/50cd1b1f-af1d-4728-bd64-ad74579bff5f/scratchpad
until ! pgrep -f "[o]nl_dev.sh" >/dev/null; do sleep 60; done
pick=$(awk '/causal ATE/{k=$4" "$6; a[k]+=$10; n[k]++; b=$0; sub(/.*busy /,"",b); b+=0; if(b>=100) bad[k]=1}
  END{best=""; for(k in a) if(n[k]==4 && !bad[k] && (best=="" || a[k]<a[best])) best=k; print best, a[best]/4}' $S/onl_dev.out)
set -- $pick; sp=$1; ev=$2; echo "PICK span $sp every $ev (dev mean causal ATE $3)"
W="R_01_easy:f01 R_02_easy:f02 R_03_easy:f03 R_08_hard:b08 R_09_hard:b09 R_10_hard:b10 R_11_5cp:r11 R_12_10cp:r12 R_13_15cp:r13"
for x in $W; do OTAG=_cache $S/onl.sh ${x%%:*} ${x##*:} 60 100000 > /dev/null 2>&1 & done; wait
for x in $W; do $S/onl.sh ${x%%:*} ${x##*:} $sp $ev; done
