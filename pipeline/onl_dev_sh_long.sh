#!/bin/bash
# two longer windows at the same solver load (span/every = 30), added on dev after 60 s windows lost on R_05/R_06; the name matches onl_all.sh's wait
S=/private/tmp/claude-501/-Users-hari-paper/50cd1b1f-af1d-4728-bd64-ad74579bff5f/scratchpad
until ! pgrep -f "[o]nl_dev.sh " >/dev/null && ! pgrep -f "onl_dev.sh$" >/dev/null; do sleep 30; done
for c in "120 4" "240 8"; do for x in R_04_medium:f04 R_05_medium:f05 R_06_medium:f06 R_07_medium:f07; do $S/onl.sh ${x%%:*} ${x##*:} $c >> $S/onl_dev.out; done; done
