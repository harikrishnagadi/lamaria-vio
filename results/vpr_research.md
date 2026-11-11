# Visual place recognition: literature check (2026-11-09)

Deep-research run (22 sources, 25 claims verified 3-way, 1 refuted). For the cross-recording pose graph.

## Summary

Modern foundation-model retrievers clearly beat NetVLAD-style VLAD retrieval. Most are built on DINOv2: MegaLoc, SelaVPR++, EffoVPR, BoQ and SALAD. On the most relevant evidence they beat it by a wide margin.
- On Aria egocentric night queries in the hloc pipeline, swapping NetVLAD for MegaLoc raised strict localisation accuracy in all 5 scenes. Bodleian went from 25% to 70%.
- On LaMAR, LaMAria's predecessor benchmark, MegaLoc set the best localisation recall by changing only the retrieval step.
- On SF-XL night, NetVLAD scores R@1 6.7 against MegaLoc's 52.8.

On standard benchmarks the top methods are close and near saturation. Each paper ran its own evaluation:
- MegaLoc: Pitts30k 94.1, Tokyo24/7 96.5, MSLS-val 91.0.
- SelaVPR++ (performance): Pitts30k 94.4, Tokyo 98.1, MSLS-val 94.5, Nordland 97.2.
- EffoVPR-R: Tokyo 98.7, SF-XL night 61.6, AmsterTime 65.5.

Hard night images and occlusion are still the open problem. On those, re-ranking with local matchers helps (e.g. Matchformer raises SF-XL night from 52.8 to 61.8). On saturated day benchmarks it can lower R@1. The RANSAC inlier count works as a usable retrieval-confidence score, which fits your geometric-verification step.

Two options to test first:
(1) MegaLoc as the global retriever, followed by SuperPoint+LightGlue (or SuperGlue) geometric verification, with the inlier count used as the edge confidence for the pose graph. Reasons: it was trained on indoor plus outdoor data (GSV-Cities, MSLS, MegaScenes, ScanNet, SF-XL); it has the only direct evidence on Aria and LaMAR data; its code is public; and a single DINOv2-B model at 322x322 is a manageable cost.
(2) A two-stage DINOv2 method aimed at hard and night cases: EffoVPR-R, or SelaVPR++ as the alternative. Reasons: these report the strongest numbers on night and long-term benchmarks.

The evidence does not cover sequence-based VPR, multi-session SLAM systems, Apple Silicon (MPS) cost, licences, grayscale fisheye input, fine-tuning, or DINOv3 and 2026 methods. See caveats and open questions.

## Findings

- **[high, 3-0 (x2, merged)]** MegaLoc is the strongest-evidenced general-purpose global retriever. Architecture: DINOv2-base backbone, SALAD aggregation, then a linear projection to an 8448-dim descriptor. Size: about 228M parameters, most of them in the 16640-to-8448 projection. Inference runs at 322x322. Training used five merged datasets, outdoor and indoor: GSV-Cities, MSLS, MegaScenes, ScanNet, SF-XL. Code is at github.com/gmberton/MegaLoc.
  Sources: https://arxiv.org/html/2502.17237v3, https://arxiv.org/pdf/2502.17237

- **[high, 3-0 (x2, merged)]** MegaLoc Recall@1 (R@10 in brackets), from its own Table 1: Pitts30k 94.1 (98.2), MSLS val 91.0 (95.8), Tokyo 24/7 96.5 (99.4), Baidu indoor 87.7 (98.0), SF-XL night 52.8 (73.8), SF-XL occlusion 51.3 (75.0). SALAD R@1 on the same sets: 92.3, 88.2, 94.6, 72.7, 46.1. CliqueMining is slightly ahead of MegaLoc on MSLS val (91.6) and Tokyo (96.8). The paper does not report Nordland, SPED, AmsterTime, SVOX-night or BoQ.
  Sources: https://arxiv.org/html/2502.17237v3, https://arxiv.org/pdf/2502.17237

- **[medium, 2-1 (x2, merged)]** Hard night images are not solved, even for the best retriever. On SF-XL night: MegaLoc R@1 52.8, SALAD and CliqueMining 46.1, NetVLAD 6.7. The authors list SF night queries among the 'very difficult' failure cases. Part of the gap comes from GPS label noise and the 25 m threshold. Tokyo 24/7, which also has night queries, is near saturation (96.5).
  Sources: https://arxiv.org/html/2502.17237v3, https://arxiv.org/pdf/2502.17237

- **[high, 3-0 (x4, merged)]** SelaVPR++ (performance variant: DINOv2-L, 4096-d, trained on a merged multi-dataset set) is the top row in its own comparison tables. R@1 is Pitts30k 94.4, Tokyo24/7 98.1, MSLS-val 94.5, MSLS-challenge 84.0, Nordland 97.2, SVOX-Night 98.4, SPED 92.9. In the same tables BoQ (DINOv2-B, 12288-d) scores 93.7/96.5/93.8/79.0/90.6, SVOX-Night 97.7, SPED 92.5. SALAD scores 92.5/94.6/92.2/75.0/89.7, SVOX-Night 95.4, SPED 92.1. MixVPR (ResNet50) collapses on SVOX-Night (64.4). The resource variant (DINOv2-B, 2048-d) scores 93.3/97.5/94.5/81.0/94.6.
  Sources: https://arxiv.org/pdf/2502.16601, https://arxiv.org/html/2502.16601v2

- **[high, 3-0 (x3, merged)]** SelaVPR++ retrieves in two stages using global features only. Stage 1 searches 512-bit binary hash codes by Hamming distance and keeps the top 100. Stage 2 re-ranks those with float global descriptors: 2048-d for the resource variant, 4096-d for the performance variant. No local features are used, which makes retrieval cheap at database scale. The original SelaVPR (ICLR 2024, MIT-licensed repo) instead adds lightweight adapters to a frozen DINOv2 ViT-L/14 and up-convolution layers that produce dense local features. It re-ranks by direct local matching without RANSAC. With re-ranking it reports Tokyo24/7 94.0, Pitts30k 92.8, MSLS-val 90.8, Nordland 85.2 R@1.
  Sources: https://arxiv.org/html/2502.16601v2, https://github.com/Lu-Feng/SelaVPR

- **[high, 3-0 (x2, merged)]** EffoVPR-R reports the strongest night and long-term numbers among the claims checked. Method: a DINOv2 ViT-L/14 with registers, last 5 layers fine-tuned on SF-XL. A CLS global descriptor retrieves; the top 100 are re-ranked zero-shot with intermediate-layer Value features and mutual-nearest-neighbour counts, with no spatial verification. R@1: Pitts30k 93.9, Tokyo24/7 98.7, MSLS-val 92.8, MSLS-challenge 79.0, SF-XL night 61.6 (SALAD 46.6), SVOX Night 97.4 (SALAD 95.4), Nordland 95.0 (CricaVPR 90.7), AmsterTime 65.5 (CricaVPR 64.7).
  Sources: https://arxiv.org/html/2405.18065v2

- **[high, 3-0 (x2, merged)]** Re-ranking with local matchers has mixed results behind a strong retriever. Setup: MegaLoc top 100, 25 m threshold, re-sorted by RANSAC inlier count. On saturated benchmarks it can lower R@1, e.g. LoFTR takes Pitts30k from 94.1 to 87.2 and MSLS val from 91.0 to 85.4. It helps where retrieval is uncertain: Matchformer takes SF-XL night from 52.8 to 61.8, and Baidu gains about 3.3 on average. Across 10 datasets, only LoFTR and Matchformer improve average R@1. SVOX night is among the sets where the best re-rankers lower R@1, so the gain tracks retrieval uncertainty rather than night as such.
  Sources: https://arxiv.org/pdf/2504.06116

- **[high, 3-0]** The inlier count of the top-1 match is a useful retrieval-confidence signal, and it maps onto accepting or rejecting edges in a cross-recording pose graph. On SF-XL night, AUPRC is 75.5 for SuperGlue, 75.8 for SuperPoint+LightGlue and 76.5 for GIM-LightGlue, against 69.8 for MegaLoc's L2 descriptor distance. MASt3R (67.4), DUSt3R (63.8) and RoMa (62.1) score worse than L2. The paper gives no fixed inlier threshold.
  Sources: https://arxiv.org/pdf/2504.06116

- **[high, 3-0 (x2, merged)]** This is the closest evidence to LaMAria: egocentric Aria night queries (Oxford Day-and-Night, hloc pipeline, RoMA matcher). Swapping retrieval to MegaLoc beats NetVLAD, DIR and OpenIBL in all five scenes and at every threshold. Accuracy at 0.25 m / 2 deg: Bodleian 25.24 to 70.25, Keble 14.96 to 31.50. MegaLoc still trails a ground-truth-pose top-20 retrieval oracle in every scene: Keble 31.5 vs 41.5, Bodleian 70.25 vs 80.57. The authors conclude retrieval, not matching, is the main bottleneck.
  Sources: https://arxiv.org/abs/2506.04224

- **[high, 3-0]** On LaMAR (HoloLens and phone queries, indoor and outdoor), swapping only the retrieval step in the official pipeline gave MegaLoc the most consistently high localisation recall. Examples: LIN HoloLens (5 deg, 1 m) 99.0 vs NetVLAD 83.0; CAB HoloLens (1 deg, 0.1 m) 77.4 vs 63.1. MegaLoc is not best in every column: SALAD 99.4 on LIN; CliqueMining and SALAD beat it on HGE HoloLens.
  Sources: https://arxiv.org/pdf/2502.17237

- **[medium, 3-0 (x2, merged)]** Model-free re-ranking (a histogram of D2-Net keypoint shifts, no RANSAC) on top of MixVPR's top 50 can give large gains on sequence-style datasets. Nordland R@1 goes from 89.2 to 97.5 and Oxford RobotCar from 81.6 to 93.6, both at a 1-frame tolerance. In that paper's own test set the variant has the best average recall. It also lowers R@1 on some sets (Berlin A100 97.5 to 84.0), and the paper does not compare it with SALAD, BoQ, MegaLoc or SelaVPR++.
  Sources: https://arxiv.org/html/2410.18573v2

- **[medium, 3-0]** Night-specific fine-tuning helps older backbones. NocPlace raises EigenPlaces (ResNet-50) R@1 by 7.6 points on Tokyo 24/7 Night (83.8 to 91.4) and by 16.8 on SVOX Night (58.8 to 75.6). Current DINOv2 methods already exceed these baselines.
  Sources: https://arxiv.org/abs/2402.17159

## Caveats

Coverage gaps. No verified claims address:
- compute cost on Apple Silicon (MPS)
- licences for most models (only the SelaVPR repo is noted as MIT)
- whether pretrained weights are available beyond MegaLoc's code and SelaVPR
- grayscale, low-resolution or fisheye input
- sequence-based VPR (SeqSLAM, SeqNet and successors)
- multi-session SLAM systems (ORB-SLAM3 Atlas, maplab 2.0, Kimera-Multi)
- fine-tuning on small datasets with GPS or ground-truth weak supervision
- DINOv3-based or late-2025 to 2026 methods
- AnyLoc, standalone CricaVPR and EigenPlaces details, and BoQ's own paper numbers

Reliability of the numbers:
- Every benchmark number is self-reported by the method's authors. Cross-paper comparisons mix different protocols, backbones (ViT-B vs ViT-L), resolutions (322 vs 504) and training data (GSV-only vs merged sets).
- MegaLoc and SelaVPR++ are never compared in the same table.
- MegaLoc's training data overlaps MSLS and SF-XL.
- All sources are from 2024 to mid-2025, so newer 2026 methods may have overtaken them.
- Night results differ a lot by benchmark: Tokyo 24/7 and SVOX night are near saturation, while SF-XL night is around 50 to 60.
- Transfer to LaMAria's grayscale SLAM cameras is untested. The Oxford Day-and-Night Aria result is the closest proxy.

One refuted claim, about a camera+LiDAR VGGT method (arXiv 2602.19735), was dropped.

## Open questions

- How do MegaLoc, SelaVPR++ and EffoVPR-R perform on LaMAria's grayscale fisheye SLAM-camera frames, with the single channel replicated to RGB, especially on the low-light and moving-platform sequences? What is the runtime on MPS for MegaLoc at 322x322 versus ViT-L at 504x504?
- Do any 2025 to 2026 methods, such as DINOv3 backbones, beat MegaLoc's SF-XL night 52.8, or EffoVPR-R's 61.6, under a common evaluation protocol?
- Would sequence-level matching (SeqSLAM-style, or temporal consistency over keyframe windows) on top of MegaLoc descriptors recover the night and low-texture failures more cheaply than local-matcher re-ranking?
- Does light fine-tuning of MegaLoc on LaMAria-like data with ground-truth or relative-pose weak supervision help, or does it overfit given the small number of recordings in one district?
