#!/bin/bash
# t21.sh: cross-walk graph over all 21 training walks with a _4hzc estimate and local cam0 keyframes (10 Nov; the 8-walk v8 graph connected 4)
X=~/paper/lamaria_runs/xrec; source ~/miniconda3/etc/profile.d/conda.sh; cd ~/paper/lamaria_code/maslam
SPEC=R_01_easy:k01,R_02_easy:k02,R_03_easy:k03,R_04_medium:k04,R_05_medium:k05,R_06_medium:k06,R_07_medium:k07,R_08_hard:k08,R_09_hard:k09,R_10_hard:k10,R_11_5cp:q11,R_12_10cp:q12,R_13_15cp:q13,sequence_1_19:v119,sequence_1_20:v120,sequence_2_11:v211,sequence_3_18:v318,sequence_4_10:v410,sequence_4_11:v411,sequence_5_11:q511,sequence_5_12:q512
conda activate fvio; echo "$(date +%H:%M) desc"; python xrec_desc.py $X/desc_t21.npy $SPEC _4hzc || exit 1
echo "$(date +%H:%M) edges"; python xrec_edges.py $X/desc_t21.npy $X/edges_t21.pkl $SPEC _4hzc || exit 1
conda activate gtsam_tbb; echo "$(date +%H:%M) graph"; python xrec_graph.py $X/edges_t21.pkl t21d || exit 1
echo "ALL DONE $(date +%H:%M)"
