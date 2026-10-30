#!/bin/bash
# match caches for R_04-R_07 in parallel (no timing depends on them), then each config/walk alone so solver timing is clean
S=/private/tmp/claude-501/-Users-hari-paper/50cd1b1f-af1d-4728-bd64-ad74579bff5f/scratchpad
for x in R_04_medium:f04 R_05_medium:f05 R_06_medium:f06 R_07_medium:f07; do OTAG=_cache $S/onl.sh ${x%%:*} ${x##*:} 60 100000 > /dev/null 2>&1 & done; wait
for c in "60 2" "60 5" "30 2"; do for x in R_04_medium:f04 R_05_medium:f05 R_06_medium:f06 R_07_medium:f07; do $S/onl.sh ${x%%:*} ${x##*:} $c; done; done
