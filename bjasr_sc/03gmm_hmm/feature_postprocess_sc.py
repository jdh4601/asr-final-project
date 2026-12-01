"""MFCC post-processing for noise robustness (CMVN, delta features).

Lecture reference: 2602-ASR-14 "잡음 환경에 효과적인 음성인식 기법", pp.16-17 (CMN/CMVN).
Uses NumPy only, so no extra package is installed.
"""
# [AI 도움] Claude(Anthropic)로 초안 작성. 이주은이 검토·실험함.
import numpy as np


def cmn(feat):
    """Cepstral Mean Normalization: subtract the per-utterance mean of each dimension.

    feat: (num_frames, num_dims) array of one utterance.
    Removes a constant offset in the cepstral domain (e.g. channel / stationary level).
    """
    return feat - feat.mean(axis=0, keepdims=True)


def cmvn(feat, eps=1e-8):
    """Cepstral Mean and Variance Normalization (per utterance).

    Each dimension becomes zero-mean, unit-variance within the utterance,
    reducing the 1st/2nd-order moment mismatch between clean training and noisy test speech.
    """
    mean = feat.mean(axis=0, keepdims=True)
    std = feat.std(axis=0, keepdims=True)
    return (feat - mean) / np.maximum(std, eps)


def deltas(feat, window=2):
    """Regression-based delta coefficients (HTK style).

    d_t = sum_{n=1..N} n * (c_{t+n} - c_{t-n}) / (2 * sum_{n=1..N} n^2)
    The first and last frames are repeated at the edges.
    """
    num_frames = feat.shape[0]
    padded = np.concatenate([np.repeat(feat[:1], window, axis=0),
                             feat,
                             np.repeat(feat[-1:], window, axis=0)], axis=0)
    denom = 2.0 * sum(n * n for n in range(1, window + 1))
    out = np.zeros_like(feat)
    for n in range(1, window + 1):
        out += n * (padded[window + n:window + n + num_frames]
                    - padded[window - n:window - n + num_frames])
    return out / denom


def add_deltas(feat, order=2, window=2):
    """Append delta (order=1) or delta + delta-delta (order=2) features: 13 -> 26 or 39 dims."""
    parts = [feat]
    current = feat
    for _ in range(order):
        current = deltas(current, window)
        parts.append(current)
    return np.concatenate(parts, axis=1)


# Step names accepted on the command line, applied in the given order.
STEPS = {
    'cmn': cmn,
    'cmvn': cmvn,
    'delta': lambda f: add_deltas(f, order=1),
    'delta2': lambda f: add_deltas(f, order=2),
}


def apply_steps(feat, steps):
    """Apply the named steps in order, e.g. ['delta2', 'cmvn']."""
    out = feat.astype(np.float64)
    for name in steps:
        out = STEPS[name](out)
    return out.astype(np.float32)
