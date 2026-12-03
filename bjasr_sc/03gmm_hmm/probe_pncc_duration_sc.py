"""Validate a waveform-duration prior without accessing public test labels."""

# [AI 도움] OpenAI Codex로 강건한 발화 길이와 단어별 길이 사전분포를 작성했다.
import argparse
import json
from pathlib import Path
import time

import numpy as np

from prepare_pncc_sc import FRAME_SHIFT, FRAME_SIZE, SAMPLE_RATE, restore_noise
from rerank_word_hmm_sc import standardize
from run_noise_augmentation_sc import FEATURE_DIR, read_wave
from run_word_hmm_sc import load_rows


WEIGHTS = (0.0, 0.025, 0.05, 0.1, 0.2)


def log_duration(waveform):
    if len(waveform) <= FRAME_SIZE:
        return np.log(FRAME_SIZE / SAMPLE_RATE)
    frames = np.lib.stride_tricks.sliding_window_view(waveform - waveform.mean(), FRAME_SIZE)[::FRAME_SHIFT]
    power = (frames ** 2).mean(axis=1)
    energy = np.sqrt(np.maximum(power - np.quantile(power, 0.2), 0.0))
    cumulative = np.cumsum(energy)
    if cumulative[-1] == 0:
        return np.log(len(waveform) / SAMPLE_RATE)
    first, last = np.searchsorted(cumulative, [0.1 * cumulative[-1], 0.9 * cumulative[-1]])
    return np.log(((last - first) * FRAME_SHIFT + FRAME_SIZE) / SAMPLE_RATE)


def fit(rows, words):
    pooled = np.asarray([duration for _, duration in rows])
    mean = pooled.mean()
    var = pooled.var()
    means, scales = [], []
    for word in words:
        samples = np.asarray([d for utt, d in rows if utt.split("/")[0] == word])
        count = len(samples) + 4
        center = (samples.sum() + 4 * mean) / count
        variance = (((samples - center) ** 2).sum() + 4 * (var + (mean - center) ** 2)) / count
        means.append(center)
        scales.append(max(np.sqrt(variance), 0.15))
    return np.asarray(means), np.asarray(scales)


def fuse_scores(phone_path, word_path):
    with np.load(phone_path) as phone, np.load(word_path) as word:
        for key in ("words", "utterances", "lengths"):
            if not np.array_equal(phone[key], word[key]):
                raise ValueError(f"Mismatched {key} in {phone_path} and {word_path}")
        scores = (0.75 * standardize(phone["scores"] / phone["lengths"][:, None])
                  + 0.25 * standardize(word["scores"] / word["lengths"][:, None]))
        return phone["words"], phone["utterances"], scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phone", type=Path, required=True)
    parser.add_argument("--word", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    start = time.monotonic()
    args.output.mkdir(parents=True, exist_ok=False)
    training_wavs = dict(line.split(maxsplit=1)
                         for line in Path("../data/label/train/wav.scp").read_text().splitlines())
    split = Path("exp/word-hmm-split")
    training_ids = [line.split(maxsplit=1)[0] for line in (split / "train.scp").read_text().splitlines()]
    training_rows = [(utt, log_duration(read_wave(FEATURE_DIR / training_wavs[utt])))
                     for utt in training_ids]
    meta = json.loads((split / "split.json").read_text())
    clean_rows = ((utt, read_wave(FEATURE_DIR / training_wavs[utt]))
                  for utt, _, _ in load_rows(split / "valid-clean.scp"))
    noisy_rows = ((utt, waveform) for utt, waveform, _ in restore_noise(
        load_rows(split / "valid-noisy.scp"), training_wavs, meta, Path("exp/esc50-validation")))
    report = {"training_rows": len(training_rows), "scores": {}, "weights": WEIGHTS}
    for name, rows in (("valid-clean", clean_rows), ("valid-noisy", noisy_rows)):
        words, ids, scores = fuse_scores(args.phone / name / "scores.npz", args.word / name / "scores.npz")
        means, scales = fit(training_rows, words)
        observed = [(utt, log_duration(waveform)) for utt, waveform in rows]
        if not np.array_equal([utt for utt, _ in observed], ids):
            raise ValueError("Waveform IDs and score IDs must match")
        durations = np.asarray([d for _, d in observed])
        prior = -0.5 * ((durations[:, None] - means) / scales) ** 2 - np.log(scales)
        prior = np.maximum(prior - prior.max(axis=1, keepdims=True), -4)
        truth = np.asarray([utt.split("/")[0] for utt in ids])
        baseline = words[scores.argmax(axis=1)] == truth
        report["scores"][name] = {}
        for weight in WEIGHTS:
            correct = words[(scores + weight * prior).argmax(axis=1)] == truth
            report["scores"][name][weight] = {
                "hits": int(correct.sum()), "fixed": int((~baseline & correct).sum()),
                "lost": int((baseline & ~correct).sum()), "total": int(len(ids)),
            }
        model = {"words": words.tolist(), "means": means.tolist(), "scales": scales.tolist()}
    path = args.output / "model.json"
    path.write_text(json.dumps(model, indent=2) + "\n")
    report["model_bytes"] = path.stat().st_size
    report["seconds"] = time.monotonic() - start
    (args.output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report)


if __name__ == "__main__":
    main()
