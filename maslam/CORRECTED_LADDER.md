# R_11 odo Sim3 ladder — CORRECTED (2026-07-13, ns>1e7 conversion)
# Artifact regime (>1e12 awk) had produced: frozen 4.887, ep5nc 5.33, wiseft 5.97, fnoise 5.19 — ALL WRONG.
frozen             5.757
frozen+factory_noise 5.486   <- BEST R_11 odo ever (fnoise verdict FLIPPED positive)
ep2+conj           12.406
ep2-noconj         17.176
ep4+conj           8.627
ep5+conj           8.569
ep5-noconj         12.581   <- NOT 5.33; conjugation wins at EVERY ckpt; NO frame migration
wiseft(0.5,ep2)    6.982    <- best ft-derived variant, still worse than frozen
# ep5nc 10-row column (correct scoring): R_02 3.04, R_04 17.84, R_05 17.79, R_06 58.22,
# R_07 33.59, R_08 32.79, R_09 39.33, R_10 55.01, R_12 22.38, R_13 46.16 -> noconj wrong everywhere except R_02.
# ftcol (ep2+conj) VERIFIED CORRECT: gains R_05 4.78(vs12.85) R_08 4.07(vs13.31) R_09 8.80(vs24.17) R_13 19.97(vs31.59);
# regressions R_02 5.51(vs3.06) R_04 21.84(vs15.34) R_06 49.14(vs18.56) R_10 76.04(vs26.90) R_11 12.41(vs5.76) R_12 19.18(vs10.41).
# Historical Table-2 numbers independently re-verified correct (R_11 5.53 anchored, R_12 10.38, etc).
