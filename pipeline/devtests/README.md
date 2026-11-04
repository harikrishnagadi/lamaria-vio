# devtests

The evaluation scripts behind `results/debate.md` (2026-11-04), copied from the scratch folders they ran in
(`~/paper/lamaria_runs/speed`, `~/paper/lamaria_runs/moving`, `~/paper/lamaria_runs/e6`; paths inside still point there).

- `prof.sh` — one offline solve as the test run (`WBA_NOSKIP=1`, frozen LS config), env `KF` (keyframe stride), `OFFS` (offsets), `VDIR` (Basalt dir), `OTAG`.
- `noise.py` — Sim3 ATE plus the 30 s scale / heading noise used for every gate.
- `a4hz.sh`, `combo7.sh`, `combo7g.sh`, `hard3*.sh` — 4 Hz, 4 Hz + E7 (`--consistent`), 4 Hz + guided on R_01–R_10.
- `cpcheck*.sh` — official CP of 4 Hz + E7 vs 2 Hz on R_11–R_13, sequence_5_11, sequence_5_12.
- `b_gate.sh`, `a_test.sh`, `a_g30.sh`, `neutral.sh`, `lctime.sh`, `e7split.sh`, `e6.sh` — the rejected or diagnostic tests (B, A part 1, (a), neutral perturbations, --lc_time, 4 Hz without E7, partial oracles).
- `dl_moving.sh`, `run_moving.sh` — download and solve the moving-platform training walks 5_11 / 5_12.
- `bench_match.py`, `bench_ransac.py` — matching micro-benchmarks (BLAS knn, RANSAC vs USAC).
