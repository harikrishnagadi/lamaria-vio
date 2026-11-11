# TODO

## Now
- Loop route has a low ceiling (2026-11-02, results.txt): walks rarely revisit places > 120 s apart; GT loop edges gain <= .06 m. Next lever: smaller per-window scale/heading drift in odometry + BA.
- Heading (2026-11-02, results.txt): GT gyro bias, looser bias random walk, --px 2/4 all give no dev gain. Next: per-window scale.
- Scale (2026-11-02): noise not bias; fixed toe, no stereo, loose Basalt link, stereo 10 m all worse on dev; scale noise same without stereo. Stereo is nearly absent (1.2 stereo landmarks per kf, cams 75 deg apart); --stereo_keep no effect. Next: guided epipolar stereo matching. Alt: magnetometer heading.

## Next
- Basalt landmark recall (Mateo de Mayo's Monado fork, `optical_flow_recall_*`; demo https://www.youtube.com/watch?v=5mkVgoRCnqU).
  Our visloc-rs port has no recall (`ext/visloc-rs/crates/vision/src/optical_flow/config.rs`) and runs Basalt defaults (grid 50, 7 keyframes; the fork's demo uses grid 128, 15).
  Cheap first test: grid 128 + 15 keyframes on R_04–R_07. Then recall itself: build the C++ fork (download, ask first) or port it to Rust (~1 day).

## Datasets (moving platforms and more egocentric references; found 2026-11-04)
- LaMAria training `sequence_5_11` (funicular) and `sequence_5_12` (tram): downloaded 2026-11-04, sparse GT (control points) only. Running through the submission pipeline (`~/paper/lamaria_runs/moving/run_moving.sh`). visloc-rs scores to beat: 66.4 / 7.4.
- Monado SLAM dataset (arXiv 2508.00088, https://huggingface.co/datasets/collabora/monado-slam-datasets): VR headsets, EuRoC format, CC BY 4.0. Odyssey+ 46 GB (others 16 seqs, 35 GB), Reverb G2 113 GB, Valve Index 258 GB. Check which sequences have mocap GT; reuse `drone/euroc_family.py`. Awaiting Hari's go for the download.
- ADVIO (https://github.com/AaltoVision/ADVIO): iPhone mono + IMU; escalators (seqs 1, 4, 8, 9), elevators (7, 14, 18); GT valid on the platform (inertial + manual fixes). CC BY-NC 4.0, 5.1 GB. Needs a mono path.
- InCrowd-VI (https://github.com/banafshebamdad/InCrowd-VI): Aria glasses, escalator (Ground_53), moving walkway (Ramp_checkin2), train exit (Getoff_pharmacy); GT is Aria MPS (weak on platforms). ~100 GB raw VRS.
- FusionPortableV2 handheld_escalator00/01: stereo + STIM300 IMU, Leica MS60 GT (position only). Held-out check on other hardware.
- Elevator-VIGS (https://huggingface.co/datasets/Rui5125/Elevator-VIGS): 16 real elevator rides, height-error protocol; mono fisheye. CC BY-NC 4.0, 77 GB.
- Lower priority: NUFR-M3F (7 elevator transits, no GT inside), M2DGR lift_01–04 (GT outside the lift only).

## Open
- Agreed tests from the debate with the side session (`results/debate.md`): A (max_lm 300, then `--kf_every 5`), B (`--gba_full`, gate R_06/R_07), E2 (stereo once the toe has settled).
- Gated global BA (`--gba`): R_12, R_13 not run (`train_gba2.sh R_12_10cp:r12 R_13_15cp:r13`).
- SIFT refinement v2 (`--lk`): R_06 better, R_07 worse, rest neutral; not adopted.
- Re-upload the live training zip (entry 50 shows the offline files).
- Test set: all 63 offline finals uploaded 2026-11-03 (tag `lamaria-test-offline-2026-11-03`).
