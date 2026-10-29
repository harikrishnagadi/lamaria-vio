#!/bin/bash
# score each extra walk's v4 base (official CP score) as soon as ex.sh reports it
S=/private/tmp/claude-501/-Users-hari-paper/50cd1b1f-af1d-4728-bd64-ad74579bff5f/scratchpad; done_=""
while [ $(echo $done_ | wc -w) -lt 6 ]; do
  for x in sequence_1_19:e119 sequence_1_20:e120 sequence_2_11:e211 sequence_3_17:e317 sequence_4_10:e410 sequence_5_11:e511; do
    q=${x%%:*}; t=${x#*:}; case " $done_ " in *" $t "*) continue;; esac
    if grep -q "base ATE" $S/ex_$t.out 2>/dev/null; then
      cp $S/hb_$t.txt ~/paper/lamaria_runs/${q}_v4base.txt
      echo "$(grep 'base ATE' $S/ex_$t.out) | $(bash ~/paper/lamaria_code/eval/score.sh $q v4base 2>&1 | grep -a 'CP Score\|Recall @ 1m' | sed 's/.*INFO] //' | tr '\n' ' ')"
      done_="$done_ $t"
    elif ! pgrep -f "exdrive.sh $q" > /dev/null; then done_="$done_ $t"; echo "$q: driver ended before base"; fi
  done; sleep 60
done
