#!/bin/bash
# exdrive.sh <seq> <tag> <calib npy>: wait for fetch_train_extra.sh to finish the walk, build imu_rect.txt from its VRS header, run ex.sh
S=/private/tmp/claude-501/-Users-hari-paper/50cd1b1f-af1d-4728-bd64-ad74579bff5f/scratchpad; q=$1
until grep -q "$q ready" $S/fetch_$q.out 2>/dev/null; do sleep 30; pgrep -f "fetch_train_extra.sh $q" > /dev/null || grep -q "$q ready" $S/fetch_$q.out || { echo "$q fetch stopped"; exit 1; }; done
source ~/miniconda3/etc/profile.d/conda.sh; conda activate lamaria_eval
cd ~/paper/lamaria_code/analysis && python imu_rectify.py ~/paper/lamaria_data/vrs_head/${q}_head.vrs $q > $S/rect_$q.log 2>&1 || { echo "$q imu_rectify failed"; tail -3 $S/rect_$q.log; exit 1; }
echo "$q imu_rect $(wc -l < ~/paper/lamaria_data/training/$q/imu_rect.txt) rows"
$S/ex.sh "$@"
