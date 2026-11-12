#!/bin/zsh
# progress.sh [seconds]: live progress bars of the offline test run on the Mac and the Hetzner servers (refresh every 30 s; Ctrl-C quits)
C=~/paper/lamaria_code; S=$C/pipeline/walk_stage.sh
servers=(big:root@178.104.204.30 small:root@88.99.191.40)
bar(){ local n=$(( $1 * $2 / 100 )); repeat $n printf '█'; repeat $(( $2 - n )) printf '░'; }
show(){   # show <name> <rows>
  local out="  $1"$'\n' r w rest p
  [ -z "$2" ] && out+="    (nothing running)"$'\n'
  for r in ${(f)2}; do w=${r%%|*}; rest=${r#*|}; p=${rest%%|*}
    out+=$(printf '    %-5s %s %3d%%  %s' $w "$(bar $p 30)" $p "${rest#*|}")$'\n'; done
  print -r -- "$out"
}
while :; do
  finals=($(ls ~/paper/lamaria_runs/test_submission/final | sed 's/^sequence_//; s/\.txt$//')); body=""; theirs=()
  for h in $servers; do
    rows=$(ssh -o BatchMode=yes -o ConnectTimeout=8 ${h#*:} 'bash -s' < $S 2>/dev/null)
    finals+=($(print -r -- "$rows" | grep '|100|' | cut -d'|' -f1)); theirs+=($(print -r -- "$rows" | cut -d'|' -f1))
    body+=$(show ${h%%:*} "$(print -r -- "$rows" | grep -v '|100|')")$'\n'
  done
  mac=$(bash $S 2>/dev/null | grep -v '|100|' | while read -r r; do (( ${theirs[(Ie)${r%%|*}]} )) || print -r -- $r; done)   # walks the servers run are only reserved here
  n=${#${(u)finals}}
  clear; print "LaMAria offline test run   $(date +%H:%M:%S)   (refresh ${1:-30} s, Ctrl-C quits)"
  print "  all walks  $(bar $(( n * 100 / 63 )) 40)  $n/63 finals\n"
  show Mac "$mac"; print -r -- "$body"
  sleep ${1:-30}
done
