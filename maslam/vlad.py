#!/usr/bin/env python3
"""VLAD place descriptors from the BA's own SIFT (window_ba --lc_vlad): loop candidates by appearance, not by the drifting
estimate. RootSIFT residuals to a k-means vocabulary, intra- and power-normalised (Arandjelovic & Zisserman 2013).
Vocabulary: python vlad.py vocab.npy <run>.txt.sift1500c0.01.pkl ...  (training walks only, never the evaluated ones)"""
import pickle
import sys

import cv2
import numpy as np


def root(d):   # RootSIFT: L1-normalise, square root (Hellinger kernel)
    d = d / np.maximum(np.abs(d).sum(1, keepdims=True), 1e-12)
    return np.sqrt(np.abs(d)).astype(np.float32)


def encode(desc, C):
    """unit-norm VLAD of one image's SIFT descriptors against the vocabulary C (K x 128)"""
    if len(desc) == 0:
        return np.zeros(C.size, np.float32)
    d = root(desc)
    a = np.argmin((C ** 2).sum(1)[None] - 2 * d @ C.T, 1)   # nearest word (|d|^2 is the same for every word)
    V = np.zeros_like(C)
    np.add.at(V, a, d - C[a])
    V /= np.maximum(np.linalg.norm(V, axis=1, keepdims=True), 1e-12)   # intra-normalisation
    v = V.ravel()
    v = np.sign(v) * np.sqrt(np.abs(v))   # power normalisation
    return (v / max(np.linalg.norm(v), 1e-12)).astype(np.float32)


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    D = []
    for f in sys.argv[2:]:
        for kf in pickle.load(open(f, "rb"))[::4]:
            for c in (0, 1):
                d = kf[c]["qdesc"]
                D.append(root(d[rng.choice(len(d), min(len(d), 100), replace=False)]) if len(d) else np.zeros((0, 128), np.float32))
    D = np.vstack(D)
    cv2.setRNGSeed(0)
    _, _, C = cv2.kmeans(D, 64, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 1e-4), 3, cv2.KMEANS_PP_CENTERS)
    np.save(sys.argv[1], C)
    print(f"vocabulary: 64 words from {len(D)} descriptors of {len(sys.argv) - 2} walks -> {sys.argv[1]}")
