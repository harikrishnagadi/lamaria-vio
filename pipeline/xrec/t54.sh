#!/bin/bash
# t54.sh: cross-walk graph over the 21 training walks plus the 33 test walks whose zips are on the SSD (1 Hz frames from xrec_prep.py,
# estimates = the submission's lamaria_runs/test_submission/final). Waits for t21.sh, reuses its descriptors, scores the six walks for both graphs.
X=~/paper/lamaria_runs/xrec; source ~/miniconda3/etc/profile.d/conda.sh; cd ~/paper/lamaria_code/maslam
SPEC=$(grep ^SPEC= $X/t21.sh | cut -d= -f2); XT=sequence_1_12:x1_12,sequence_1_13:x1_13,sequence_1_14:x1_14,sequence_1_15:x1_15,sequence_1_16:x1_16,sequence_1_17:x1_17,sequence_1_18:x1_18,sequence_1_5:x1_5,sequence_1_6:x1_6,sequence_2_10:x2_10,sequence_2_1:x2_1,sequence_2_3:x2_3,sequence_2_4:x2_4,sequence_2_5:x2_5,sequence_2_6:x2_6,sequence_2_7:x2_7,sequence_2_8:x2_8,sequence_2_9:x2_9,sequence_3_10:x3_10,sequence_3_11:x3_11,sequence_3_12:x3_12,sequence_3_13:x3_13,sequence_3_14:x3_14,sequence_3_1:x3_1,sequence_3_2:x3_2,sequence_3_3:x3_3,sequence_3_4:x3_4,sequence_3_5:x3_5,sequence_3_6:x3_6,sequence_3_7:x3_7,sequence_3_8:x3_8,sequence_3_9:x3_9,sequence_4_2:x4_2
while pgrep -f t21.sh > /dev/null; do sleep 20; done; grep -q "ALL DONE" $X/t21.log || { echo "t21 failed"; exit 1; }
echo "$(date +%H:%M) score t21d"; bash $X/score6.sh t21d
conda activate fvio; echo "$(date +%H:%M) desc"; python xrec_desc.py $X/desc_x33.npy $XT _4hzc || exit 1
python -c "import numpy as np; np.save('$X/desc_t54.npy', np.concatenate([np.load('$X/desc_t21.npy'), np.load('$X/desc_x33.npy')]))" || exit 1
echo "$(date +%H:%M) edges"; python xrec_edges.py $X/desc_t54.npy $X/edges_t54.pkl $SPEC,$XT _4hzc || exit 1
conda activate gtsam_tbb; echo "$(date +%H:%M) graph"; python xrec_graph.py $X/edges_t54.pkl t54d || exit 1
echo "$(date +%H:%M) score t54d"; bash $X/score6.sh t54d
echo "ALL DONE $(date +%H:%M)"
