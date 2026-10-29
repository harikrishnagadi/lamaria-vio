#!/bin/bash
# download_test.sh <dest dir>: the LaMAria test set in the form our pipeline reads, resumable (rerun to continue).
# Per sequence: ASL zip + pinhole and Aria calibrations, and the first 50 MB of the raw .vrs (factory IMU model for
# imu_rect.txt). ~950 GB for all 63. Keeps the Mac awake while it runs; a file is redone only if its size is short.
set -u
D=${1:?usage: download_test.sh <dest dir>}; B=https://cvg-data.inf.ethz.ch/lamaria
mkdir -p "$D" && cd "$D" || exit 1
seqs=$(curl -s $B/asl_folder/test/ | grep -o 'href="sequence_[0-9_]*\.zip"' | sed 's/href="//;s/\.zip"//' | sort -t_ -k2,2n -k3,3n)
[ -n "$seqs" ] || { echo "could not list $B/asl_folder/test/"; exit 1; }
size(){ curl -sI "$1" | awk 'tolower($1)=="content-length:"{print $2}' | tr -d '\r'; }
get(){   # get <url> <file>: resume until the local size matches the server's
    local want; want=$(size "$1")
    for try in 1 2 3 4 5; do
        [ -n "$want" ] && [ -f "$2" ] && [ "$(stat -f%z "$2")" = "$want" ] && return 0
        curl -sS -C - --retry 5 --retry-delay 10 -o "$2" "$1"
    done
    echo "FAILED $2"; return 1
}
caffeinate -i -w $$ &
for s in $seqs; do
    mkdir -p "$s"
    get $B/pinhole_calibrations/test/$s.json "$s/pinhole_calibration.json"
    get $B/aria_calibrations/test/$s.json "$s/aria_calibration.json"
    [ -s "$s/$s.head.vrs" ] || curl -sS --retry 5 -r 0-52428799 -o "$s/$s.head.vrs" $B/raw_data/test/$s.vrs
    get $B/asl_folder/test/$s.zip "$s/$s.zip" && echo "$(date '+%F %T') done $s $(du -sh "$s" | cut -f1)"
done
echo "$(date '+%F %T') all listed sequences done"; du -sh "$D"
