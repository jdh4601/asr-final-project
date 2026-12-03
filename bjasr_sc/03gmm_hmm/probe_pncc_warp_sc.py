"""Compare label-free VTLN-style PNCC scoring with the same trained models."""

# [AI 도움] OpenAI Codex로 구간 선형 주파수 워핑과 점수 비교를 작성했다.
import argparse
import json
from pathlib import Path
import time

import numpy as np

from decode_word_hmm_fusion_sc import load_decoder
from prepare_pncc_sc import FFT_SIZE, PNCC, SAMPLE_RATE, restore_noise
from rerank_word_hmm_sc import standardize
from run_noise_augmentation_sc import FEATURE_DIR, read_wave
from run_word_hmm_sc import load_rows


RATIOS = (0.9, 0.95, 1.0, 1.05, 1.1)
PHONE_WEIGHT = 0.75
WORD_WEIGHT = 0.25


def warped_extractor(ratio):
    if ratio <= 0 or ratio * 5000 >= SAMPLE_RATE / 2:
        raise ValueError("Warp makes the upper frequency segment non-increasing")
    extractor = PNCC()
    if ratio == 1:
        return extractor
    hz = np.fft.rfftfreq(FFT_SIZE, d=1 / SAMPLE_RATE)
    nyquist = hz[-1]
    mapped = np.interp(hz, (0, 5000, nyquist), (0, 5000 * ratio, nyquist))
    extractor.bank = np.stack([np.interp(mapped, hz, band) for band in extractor.bank])
    extractor.bank /= extractor.bank.sum(axis=1, keepdims=True)
    return extractor


def variant_scores(waveform, extractors, phone, word):
    phone_scores = []
    word_scores = []
    for extractor in extractors:
        features = extractor.features(waveform)
        phone_scores.append(phone.score(features) / len(features))
        word_scores.append(word.score(features) / len(features))
    return np.array([phone_scores, word_scores])


def combined_scores(values):
    # axes: acoustic model, warp ratio, word candidate
    for key, radius in (("reference", 0), ("5", 1), ("10", 2)):
        window = values[:, 2 - radius:3 + radius]
        if radius == 0:
            norms = standardize(window[:, 0])
            yield key, PHONE_WEIGHT * norms[0] + WORD_WEIGHT * norms[1]
            continue
        max_norms = standardize(window.max(axis=1))
        mean_norms = standardize(window.mean(axis=1))
        yield "max-" + key, PHONE_WEIGHT * max_norms[0] + WORD_WEIGHT * max_norms[1]
        yield "mean-" + key, PHONE_WEIGHT * mean_norms[0] + WORD_WEIGHT * mean_norms[1]
        chosen = window[0].max(axis=1).argmax()
        chosen_norms = standardize(window[:, chosen])
        yield "select-" + key, PHONE_WEIGHT * chosen_norms[0] + WORD_WEIGHT * chosen_norms[1]


def run_validation(split, noise_root, phone, word, output):
    metadata = json.loads((split / "split.json").read_text())
    wavs = dict(line.split(maxsplit=1) for line in Path("../data/label/train/wav.scp").read_text().splitlines())
    clean = load_rows(split / "valid-clean.scp")
    noisy = load_rows(split / "valid-noisy.scp")
    if [row[0] for row in clean] != [row[0] for row in noisy]:
        raise ValueError("Validation manifests do not have the same ordered IDs")
    extractors = [warped_extractor(ratio) for ratio in RATIOS]
    output.mkdir(parents=True, exist_ok=False)
    result = {}
    for name, rows in (
        ("valid-clean", ((utt, read_wave(FEATURE_DIR / wavs[utt]), old.shape) for utt, _, old in clean)),
        ("valid-noisy", restore_noise(noisy, wavs, metadata, noise_root)),
    ):
        start = time.monotonic()
        ids = []
        scores = []
        hits = {}
        for utt, waveform, _ in rows:
            values = variant_scores(waveform, extractors, phone, word)
            ids.append(utt)
            scores.append(values)
            actual = utt.split("/", 1)[0]
            for key, values in combined_scores(values):
                hits.setdefault(key, []).append(phone.words[values.argmax()] == actual)
        np.savez(output / f"{name}.npz", utterances=np.array(ids), ratio=RATIOS, words=np.array(phone.words),
                 scores=np.array(scores))
        baseline = np.array(hits["reference"])
        result[name] = {"seconds": time.monotonic() - start, "utterances": len(ids), "results": {}}
        for key, predictions in hits.items():
            correct = np.array(predictions)
            result[name]["results"][key] = dict(
                hits=int(correct.sum()), corrected=int((~baseline & correct).sum()),
                lost=int((baseline & ~correct).sum()),
            )
    (output / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", type=Path, default=Path("exp/word-hmm-split"))
    parser.add_argument("--noise-root", type=Path, default=Path("exp/esc50-validation"))
    parser.add_argument("--phone-model", type=Path, required=True)
    parser.add_argument("--word-model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    phone = load_decoder("phone", args.phone_model)
    word = load_decoder("word", args.word_model)
    if phone.words != word.words:
        raise ValueError("Phone and word lexicons differ")
    run_validation(args.split, args.noise_root, phone, word, args.output)


if __name__ == "__main__":
    main()
