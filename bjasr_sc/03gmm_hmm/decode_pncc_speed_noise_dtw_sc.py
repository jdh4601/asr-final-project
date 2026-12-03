"""Decode with speed/noise HMMs and a fixed speed-phone posterior DTW correction."""

# [AI 도움] OpenAI Codex로 독립 학습 모델 3개와 15% 속도 모델 posterior DTW를 연결했다.
import argparse
import json
from pathlib import Path
import time

import numpy as np

from decode_pncc_posterior_dtw_sc import (
    DTW_WEIGHT, FRAMES, NEIGHBORS, RADIUS, TEMPERATURE, posterior_grid,
)
from decode_word_hmm_fusion_sc import load_decoder
from dtw_pncc_sc import batch_scores, frozen_score
from prepare_pncc_sc import PNCC
from rerank_kernel_sc import baseline_scores
from run_noise_augmentation_sc import FEATURE_DIR, read_wave


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--speed-model", type=Path, required=True)
    parser.add_argument("--noise-model", type=Path, required=True)
    parser.add_argument("--word-model", type=Path, required=True)
    parser.add_argument("--templates", type=Path, required=True)
    parser.add_argument("--wav-scp", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    started = time.monotonic()
    manifest = [line.split(maxsplit=1) for line in args.wav_scp.read_text().splitlines()]
    if not manifest or any(len(row) != 2 for row in manifest):
        raise ValueError("Expected a nonempty WAV manifest with ID and path")
    if len({utt for utt, _ in manifest}) != len(manifest):
        raise ValueError("Duplicate utterance IDs")
    with np.load(args.templates) as model:
        bank, labels = model["bank"], model["labels"]
    speed = load_decoder("phone", args.speed_model)
    noise = load_decoder("phone", args.noise_model)
    word = load_decoder("word", args.word_model)
    if not (speed.words == noise.words == word.words) or set(speed.words) != set(labels):
        raise ValueError("Model vocabularies must match")
    if bank.shape != (len(labels), FRAMES, len(speed.bank.means)):
        raise ValueError("Template bank shape does not agree with the speed phone states")
    args.output.mkdir(parents=True, exist_ok=False)
    extractor = PNCC()
    stage = time.monotonic()
    rows = [extractor.features(read_wave(FEATURE_DIR / path)) for _, path in manifest]
    feature_seconds = time.monotonic() - stage
    stage = time.monotonic()
    required_frames = max(int(model.ends.max()) for model in (speed, noise, word)) + 1
    if any(len(features) < required_frames for features in rows):
        raise ValueError(f"Waveforms must have at least {required_frames} frames")
    lengths = np.asarray([len(features) for features in rows])
    word_scores = np.stack([word.score(features) for features in rows])
    speed_scores = np.stack([speed.score(features) for features in rows])
    noise_scores = np.stack([noise.score(features) for features in rows])
    hmm = 0.5 * (baseline_scores(speed_scores, word_scores, lengths)
                 + baseline_scores(noise_scores, word_scores, lengths))
    hmm_seconds = time.monotonic() - stage
    stage = time.monotonic()
    query = np.stack([posterior_grid(speed, features) for features in rows])
    template = batch_scores(query, bank, RADIUS, labels, speed.words, (NEIGHBORS,))[NEIGHBORS]
    chosen = frozen_score(hmm, template, DTW_WEIGHT, len(speed.words))
    dtw_seconds = time.monotonic() - stage
    result = "".join(f"{utt} {path}\nResult = {speed.words[index]}\n"
                     for (utt, path), index in zip(manifest, chosen))
    (args.output / "result.txt").write_text(result)
    models = {str(path): path.stat().st_size
              for path in (args.speed_model, args.noise_model, args.word_model, args.templates)}
    summary = {"utterances": len(manifest), "frames": FRAMES, "radius": RADIUS,
               "temperature": TEMPERATURE, "neighbors": NEIGHBORS,
               "weights": {"speed": 0.31875, "noise": 0.31875, "word": 0.2125, "dtw": DTW_WEIGHT},
               "models": models, "model_bytes": sum(models.values()), "feature_seconds": feature_seconds,
               "hmm_seconds": hmm_seconds, "dtw_seconds": dtw_seconds,
               "total_seconds": time.monotonic() - started}
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
