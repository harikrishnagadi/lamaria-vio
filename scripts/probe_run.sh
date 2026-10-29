#!/bin/bash
source ~/miniforge3/etc/profile.d/conda.sh
conda activate mast3r_fusion
cd ~/lamaria
python gpu_probe.py cpu > /tmp/cpu_probe.out 2>&1 &
CPU_PID=$!
python gpu_probe.py gpu > /tmp/gpu_probe.out 2>&1 &
GPU_PID=$!
wait $GPU_PID; echo "GPU_EXIT=$?" >> /tmp/gpu_probe.out
wait $CPU_PID; echo "CPU_EXIT=$?" >> /tmp/cpu_probe.out
echo "PROBE_DONE"
