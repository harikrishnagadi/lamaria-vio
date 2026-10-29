#!/bin/bash
while ! grep -aq "BATCH_COMPLETE" ~/lamaria/run_batch1.log; do sleep 60; done
cd ~/lamaria && ./run_lamaria_vi.sh R_01_easy sequence_1_19 sequence_4_10 sequence_5_11 > run_batch2.log 2>&1
