#!/bin/bash
# walk_stage.sh: one line per test walk on this machine (Mac or Linux server), for pipeline/progress.sh:
#   <walk>|<percent of the whole walk>|<stage text>
# stages: download 0-5%, unzip 5-8, Basalt 8-50 (by frame), database 50-52, SIFT+matching 52-60, BA windows 60-100 (by walk time), final 100
cd ~/paper/lamaria_code; T=~/paper/lamaria_runs/test_submission
for s in $(cat ~/paper/lamaria_data/test_seqs.txt); do
  d=~/paper/lamaria_data/training/$s; w=${s#sequence_}; L=~/paper/lamaria_runs/visloc/vio_test/$s.log; O=$T/logs/$s.onl.log
  if [ -s $T/final/$s.txt ]; then echo "$w|100|done"; continue; fi
  [ -d $d ] || [ -f $T/work/$s.ready ] || continue   # not started on this machine
  dur=$(awk 'NR==1{a=$1} END{printf "%d", $1-a}' $d/camstamp_cam0.txt 2>/dev/null)
  if [ -f $T/work/$s.solvefail ] || { [ -s $O ] && grep -aq '^Traceback' $O && ! pgrep -f "window_ba.py .*$s " > /dev/null; }; then echo "$w|0|SOLVE FAILED: $(grep -a 'Error' $O | tail -1 | cut -c1-60)"
  elif [ -f $T/work/$s.ready ] && [ -s $O ]; then
    t=$(grep -a '^window ' $O | tail -1 | sed 's/.* t=\([0-9]*\)s.*/\1/')
    if [ -n "$t" ] && [ "${dur:-0}" -gt 0 ]; then echo "$w|$(( 60 + 40 * t / dur ))|solve: BA window at ${t}s of ${dur}s"
    elif grep -aq '^matching:' $O; then echo "$w|60|solve: matching done, starting windows"
    elif grep -aq '^SIFT:' $O; then echo "$w|55|solve: matching"
    else echo "$w|52|solve: SIFT"; fi
  elif [ -f $T/work/$s.ready ] && pgrep -f "window_ba.py .*$s " > /dev/null; then echo "$w|55|solve: SIFT + matching"   # log is block-buffered: empty until matching ends
  elif [ -f $T/work/$s.ready ]; then echo "$w|52|ready, waiting for a solve slot"
  elif [ -s ~/paper/lamaria_runs/visloc/vio_test/$s.tum ]; then echo "$w|50|building database"
  elif [ -s $L ] && grep -aq frame= $L; then
    n=$(wc -l < $d/camstamp_cam0.txt); f=$(grep -a frame= $L | tail -1 | sed 's/frame=\([0-9]*\).*/\1/')
    echo "$w|$(( 8 + 42 * f / n ))|Basalt frame $f/$n"
  elif [ -s $d/imu.txt ]; then echo "$w|8|starting Basalt"
  elif [ -f $d/$s.zip ]; then echo "$w|3|downloading $(du -sh $d/$s.zip | cut -f1)"
  else echo "$w|0|queued"; fi
done
