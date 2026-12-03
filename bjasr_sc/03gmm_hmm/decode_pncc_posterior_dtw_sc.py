"""Fit and decode PNCC phone-state posterior DTW with frozen HMM fusion."""

# [AI 도움] OpenAI Codex로 HMM 방출 점수 변환, 고정 템플릿 저장 및 결합 추론을 작성했다.
import argparse
import json
from pathlib import Path
import time

import numpy as np

from decode_word_hmm_fusion_sc import load_decoder
from dtw_pncc_sc import batch_scores, frozen_score
from prepare_pncc_sc import PNCC
from rerank_kernel_sc import baseline_scores, temporal_grid
from run_noise_augmentation_sc import FEATURE_DIR, read_wave
from run_word_hmm_sc import load_rows


FRAMES = 24
RADIUS = 6
TEMPERATURE = 20
NEIGHBORS = 3
DTW_WEIGHT = 0.15


def posterior_grid(model, features):
    likelihood = model.bank.emissions(features)
    stable = (likelihood - likelihood.max(axis=1, keepdims=True)) / TEMPERATURE
    unnormalized = np.exp(stable)
    square_root = np.sqrt(unnormalized / unnormalized.sum(axis=1, keepdims=True))
    return temporal_grid(square_root, FRAMES).astype(np.float32)


def fit(args):
    started = time.monotonic()
    phone = load_decoder("phone", args.phone_model)
    train = load_rows(args.train_scp)
    bank = np.stack([posterior_grid(phone, features) for _, _, features in train])
    labels = np.asarray([utt.split("/", 1)[0] for utt, _, _ in train])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, bank=bank, labels=labels)
    print(json.dumps({"training": len(train), "model_bytes": args.output.stat().st_size,
                      "seconds": time.monotonic() - started}))


def decode(args):
    started = time.monotonic()
    manifest = [line.split(maxsplit=1) for line in args.wav_scp.read_text().splitlines()]
    if not manifest or any(len(row) != 2 for row in manifest):
        raise ValueError("Expected a nonempty WAV manifest with ID and path")
    if len({utt for utt, _ in manifest}) != len(manifest):
        raise ValueError("Duplicate utterance IDs")
    with np.load(args.templates) as model:
        bank, labels = model["bank"], model["labels"]
    phone = load_decoder("phone", args.phone_model)
    word = load_decoder("word", args.word_model)
    if phone.words != word.words or set(phone.words) != set(labels):
        raise ValueError("Model vocabularies must match")
    if bank.shape != (len(labels), FRAMES, len(phone.bank.means)):
        raise ValueError("Template bank shape does not agree with the phone states")
    args.output.mkdir(parents=True, exist_ok=False)
    extractor = PNCC()
    feature_start = time.monotonic()
    rows = [extractor.features(read_wave(FEATURE_DIR / path)) for _, path in manifest]
    feature_seconds = time.monotonic() - feature_start
    hmm_start = time.monotonic()
    required_frames = max(int(phone.ends.max()), int(word.ends.max())) + 1
    if any(len(features) < required_frames for features in rows):
        raise ValueError(f"Waveforms must have at least {required_frames} frames")
    lengths = np.asarray([len(features) for features in rows])
    hmm = baseline_scores(
        np.stack([phone.score(features) for features in rows]),
        np.stack([word.score(features) for features in rows]), lengths,
    )
    hmm_seconds = time.monotonic() - hmm_start
    dtw_start = time.monotonic()
    query = np.stack([posterior_grid(phone, features) for features in rows])
    template = batch_scores(query, bank, RADIUS, labels, phone.words, (NEIGHBORS,))[NEIGHBORS]
    chosen = frozen_score(hmm, template, DTW_WEIGHT, len(phone.words))
    dtw_seconds = time.monotonic() - dtw_start
    result = "".join(f"{utt} {path}\nResult = {phone.words[index]}\n"
                     for (utt, path), index in zip(manifest, chosen))
    (args.output / "result.txt").write_text(result)
    models = {str(path): path.stat().st_size for path in (args.phone_model, args.word_model, args.templates)}
    summary = {"utterances": len(manifest), "frames": FRAMES, "radius": RADIUS,
               "temperature": TEMPERATURE, "neighbors": NEIGHBORS, "dtw_weight": DTW_WEIGHT,
               "models": models, "model_bytes": sum(models.values()), "feature_seconds": feature_seconds,
               "hmm_seconds": hmm_seconds, "dtw_seconds": dtw_seconds,
               "total_seconds": time.monotonic() - started}
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    training = commands.add_parser("fit")
    training.add_argument("--phone-model", type=Path, required=True)
    training.add_argument("--train-scp", type=Path, required=True)
    training.add_argument("--output", type=Path, required=True)
    training.set_defaults(run=fit)
    inference = commands.add_parser("decode")
    inference.add_argument("--phone-model", type=Path, required=True)
    inference.add_argument("--word-model", type=Path, required=True)
    inference.add_argument("--templates", type=Path, required=True)
    inference.add_argument("--wav-scp", type=Path, required=True)
    inference.add_argument("--output", type=Path, required=True)
    inference.set_defaults(run=decode)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
