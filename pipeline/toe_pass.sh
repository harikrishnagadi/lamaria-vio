#!/bin/bash
# toe_pass.sh <seq> <old tag> <arm> <toe deg|0>: final3.sh (pass, revisits, second pass) on the old Basalt base + windows, with cam0-cam1 stereo (2 px) and cam1 toe-in
S=/private/tmp/claude-501/-Users-hari-paper/50cd1b1f-af1d-4728-bd64-ad74579bff5f/scratchpad; q=$1; t=$2; arm=$3; toe=$4
case $q in R_08*|R_09*|R_10*) cal=calib_devB_rect.npy;; *) cal=calib_devA_rect.npy;; esac
w=$S/bzrw_$t.txt.first.loop; [ -s $w ] || w=$S/bzrw_$t.txt.first
x="--stereo 2 ${MORE-}"; [ "$toe" != 0 ] && x="$x --toe $toe"
DEV="--imu_rect --calib $cal" CAL="--calib $cal" EXTRA="$x" TP=${arm}_ $S/final3.sh $q ${arm}$t $S/bzr_$t.txt $w
