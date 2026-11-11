#!/bin/bash
# drive_sync.sh: Google Drive (rclone remote gdrive:lamaria) as the archive, so the SSD can travel. Copies only: nothing is deleted on either side.
#   out                    what cannot be rebuilt: lamaria_code and lamaria_runs without the SIFT caches
#   push|pull cache <file> one SIFT cache (its name in lamaria_runs/speed)
#   push|pull walk <seq>   one walk's folder as a tar stream (no temporary copy on disk; a walk is ~40k images, too slow as loose files)
R=${R:-gdrive:lamaria}; H=~/paper; D=${D:-$H/lamaria_data/training}; S=$H/lamaria_runs/speed
F="--transfers 8 --drive-chunk-size 256M --stats 60s --stats-one-line"
set -eo pipefail
case "$1 $2" in
  "out ")       for d in lamaria_code lamaria_runs; do
                  rclone copy $H/$d $R/$d $F --exclude "*.sift*.pkl" --exclude "v*work_*/**" --exclude "__pycache__/**" --exclude ".DS_Store"; done;;
  "push cache") rclone copy $S/$3 $R/cache -L $F;;   # -L: caches may be symlinks to the SSD
  "pull cache") rclone copy $R/cache/$3 $S $F;;
  "push walk")  cd -P $D/$3 && tar -cf - -C .. $3 | rclone rcat $R/walks/$3.tar $F;;   # cd -P: the walk may be a symlink to the SSD
  "pull walk")  rclone cat $R/walks/$3.tar | tar -xf - -C $D;;
  *) sed -n 2,5p "$0"; exit 1;;
esac
