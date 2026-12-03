"""Compare latent-tempo inference with averaged tempo views on labeled validation."""

# [AI 도움] OpenAI Codex로 속도별 HMM 증거 선택과 점수 결합을 작성했다.
import argparse
import json
from pathlib import Path
import time

import numpy as np

from decode_pncc_speed_sc import SpeedDecoder, VIEW_WEIGHTS
from prepare_pncc_sc import restore_noise
from prepare_pncc_speed_sc import speed_waveform
from rerank_word_hmm_sc import standardize
from run_noise_augmentation_sc import FEATURE_DIR, read_wave
from run_word_hmm_sc import load_rows


def all_view_scores(decoder, waveform, utt):
    phone = []
    word = []
    for rate, _ in VIEW_WEIGHTS:
        features = decoder.extractor.features(speed_waveform(waveform, rate))
        if len(features) < decoder.minimum:
            raise ValueError(f"Insufficient frames for {utt} at {rate}x")
        phone.append(decoder.phone.score(features) / len(features))
        word.append(decoder.word.score(features) / len(features))
    return np.asarray(phone), np.asarray(word)


def shift_on_original(scores):
    return (scores - scores[0].mean()) / max(scores[0].std(), 1e-12)


def select(phone, word):
    centered = 0.75 * standardize(phone) + 0.25 * standardize(word)
    shared = 0.75 * shift_on_original(phone) + 0.25 * shift_on_original(word)
    highest_two = np.partition(centered, -2, axis=1)[:, -2:]
    weights = np.asarray([weight for _, weight in VIEW_WEIGHTS])
    scores = {
        "baseline": centered[0],
        "weighted-average": weights @ centered,
        "single-likelihood": shared[shared.max(axis=1).argmax()],
        "per-word-likelihood": shared.max(axis=0),
        "single-margin": centered[(highest_two[:, 1] - highest_two[:, 0]).argmax()],
    }
    for beta in (2, 4):
        probability = np.exp(beta * (centered - centered.max(axis=1, keepdims=True)))
        probability /= probability.sum(axis=1, keepdims=True)
        scores[f"likelihood-pool-{beta}"] = weights @ probability
    return scores


def evaluate(decoder, rows, output):
    start = time.monotonic()
    feature_and_decode = 0.0
    ids = []
    matrices = {}
    for utt, waveform in rows:
        begin = time.monotonic()
        views = all_view_scores(decoder, waveform, utt)
        feature_and_decode += time.monotonic() - begin
        for name, values in select(*views).items():
            matrices.setdefault(name, []).append(values)
        ids.append(utt)

    words = np.asarray(decoder.words)
    scores = {name: np.asarray(values) for name, values in matrices.items()}
    truth = np.asarray([utt.split("/")[0] for utt in ids])
    baseline = words[scores["baseline"].argmax(axis=1)] == truth
    results = {}
    for name, values in scores.items():
        correct = words[values.argmax(axis=1)] == truth
        results[name] = {"hits": int(correct.sum()), "fixed": int((~baseline & correct).sum()),
                         "lost": int((baseline & ~correct).sum())}
    np.savez(output, words=words, utterances=ids, **scores)
    return {"total": len(ids), "feature_and_decode_seconds": feature_and_decode,
            "seconds": time.monotonic() - start, "results": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phone-model", type=Path, required=True)
    parser.add_argument("--word-model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    start = time.monotonic()
    args.output.mkdir(parents=True, exist_ok=False)
    decoder = SpeedDecoder(args.phone_model, args.word_model)
    mfcc_split = Path("exp/word-hmm-split")
    wavs = dict(line.split(maxsplit=1) for line in Path("../data/label/train/wav.scp").read_text().splitlines())
    clean = ((utt, read_wave(FEATURE_DIR / wavs[utt])) for utt, _, _ in load_rows(mfcc_split / "valid-clean.scp"))
    metadata = json.loads((mfcc_split / "split.json").read_text())
    noisy = ((utt, waveform) for utt, waveform, _ in restore_noise(
        load_rows(mfcc_split / "valid-noisy.scp"), wavs, metadata, Path("exp/esc50-validation")))
    summary = {
        "model_bytes": args.phone_model.stat().st_size + args.word_model.stat().st_size,
        "valid-clean": evaluate(decoder, clean, args.output / "valid-clean.npz"),
        "valid-noisy": evaluate(decoder, noisy, args.output / "valid-noisy.npz"),
        "total_seconds": time.monotonic() - start,
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(summary)


if __name__ == "__main__":
    main()
