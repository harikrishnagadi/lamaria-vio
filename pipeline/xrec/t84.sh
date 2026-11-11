#!/bin/bash
# t84.sh: cross-walk graph over the 21 training walks and all 63 test walks (33 from the SSD zips, 30 fetched by fetch30.sh).
# Waits for t54.sh and fetch30.sh, reuses t54's descriptors, scores the six walks.
X=~/paper/lamaria_runs/xrec; source ~/miniconda3/etc/profile.d/conda.sh; cd ~/paper/lamaria_code/maslam
SPEC=$(grep ^SPEC= $X/t21.sh | cut -d= -f2); XT=$(grep -o 'XT=[^ ]*' $X/t54.sh | head -1 | cut -d= -f2); XU=sequence_1_1:x1_1,sequence_1_2:x1_2,sequence_1_3:x1_3,sequence_1_4:x1_4,sequence_1_7:x1_7,sequence_1_8:x1_8,sequence_1_9:x1_9,sequence_1_10:x1_10,sequence_1_11:x1_11,sequence_2_2:x2_2,sequence_3_15:x3_15,sequence_3_16:x3_16,sequence_4_1:x4_1,sequence_4_3:x4_3,sequence_4_4:x4_4,sequence_4_5:x4_5,sequence_4_6:x4_6,sequence_4_7:x4_7,sequence_4_8:x4_8,sequence_4_9:x4_9,sequence_5_1:x5_1,sequence_5_2:x5_2,sequence_5_3:x5_3,sequence_5_4:x5_4,sequence_5_5:x5_5,sequence_5_6:x5_6,sequence_5_7:x5_7,sequence_5_8:x5_8,sequence_5_9:x5_9,sequence_5_10:x5_10
while pgrep -f '^/bin/bash ./(t54|fetch30).sh' > /dev/null; do sleep 20; done
grep -q "ALL DONE" $X/t54.log && grep -q "ALL DONE" $X/fetch30.log && ! grep -q MISSING $X/fetch30.log || { echo "t54 or fetch30 failed"; exit 1; }
conda activate fvio; echo "$(date +%H:%M) desc"; python xrec_desc.py $X/desc_x30.npy $XU _4hzc || exit 1
python -c "import numpy as np; np.save('$X/desc_t84.npy', np.concatenate([np.load('$X/desc_t54.npy'), np.load('$X/desc_x30.npy')]))" || exit 1
echo "$(date +%H:%M) edges"; python xrec_edges.py $X/desc_t84.npy $X/edges_t84.pkl $SPEC,$XT,$XU _4hzc || exit 1
conda activate gtsam_tbb; echo "$(date +%H:%M) graph"; python xrec_graph.py $X/edges_t84.pkl t84d || exit 1
echo "$(date +%H:%M) score t84d"; bash $X/score6.sh t84d
echo "ALL DONE $(date +%H:%M)"
