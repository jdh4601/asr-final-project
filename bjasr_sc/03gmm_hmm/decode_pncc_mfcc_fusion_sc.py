"""Decode a WAV manifest with three HMMs and frozen PNCC/MFCC weights."""

# [AI 도움] OpenAI Codex로 기존 특징 추출기와 HMM 점수 표준화를 연결했다.
import argparse
import importlib
import json
from pathlib import Path
import sys
import time

import numpy as np

from decode_word_hmm_fusion_sc import load_decoder
from feature_postprocess_sc import apply_steps
from prepare_pncc_sc import PNCC
from prepare_word_hmm_sc import STEPS
from rerank_word_hmm_sc import standardize
from run_noise_augmentation_sc import FEATURE_DIR, read_wave


MODEL_WEIGHTS = {"pncc_phone": 0.375, "pncc_word": 0.125, "mfcc_phone": 0.5}


def normalized_scores(decoder, features):
    return standardize(decoder.score(features)[None, :] / len(features))[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pncc-phone-model", type=Path, required=True)
    parser.add_argument("--pncc-word-model", type=Path, required=True)
    parser.add_argument("--mfcc-phone-model", type=Path, required=True)
    parser.add_argument("--wav-scp", type=Path, required=True,
                        help="WAV paths are absolute or relative to 01compute_features")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    start = time.monotonic()
    manifest = [line.split(maxsplit=1) for line in args.wav_scp.read_text().splitlines()]
    if not manifest or any(len(row) != 2 for row in manifest):
        raise ValueError("Expected a nonempty WAV manifest with an ID and path on each line")
    if len({row[0] for row in manifest}) != len(manifest):
        raise ValueError("Duplicate utterance IDs")
    pncc_phone = load_decoder("phone", args.pncc_phone_model)
    pncc_word = load_decoder("word", args.pncc_word_model)
    mfcc_phone = load_decoder("phone", args.mfcc_phone_model)
    if pncc_phone.words != pncc_word.words or pncc_phone.words != mfcc_phone.words:
        raise ValueError("All models must predict the same vocabulary order")
    required_frames = max(
        int(decoder.ends.max()) for decoder in (pncc_phone, pncc_word, mfcc_phone)
    ) + 1
    args.output.mkdir(parents=True, exist_ok=False)
    sys.path.insert(0, str(FEATURE_DIR))
    mfcc = importlib.import_module("01_compute_mfcc_kr_sc").FeatureExtractor()
    pncc = PNCC()
    np.random.seed(0)

    predictions = []
    feature_seconds = recognition_seconds = 0.0
    for utt, path in manifest:
        begin = time.monotonic()
        waveform = read_wave(FEATURE_DIR / path)
        pncc_features = pncc.features(waveform)
        mfcc_features = apply_steps(mfcc.ComputeMFCC(waveform), STEPS)
        feature_seconds += time.monotonic() - begin
        if min(len(pncc_features), len(mfcc_features)) < required_frames:
            raise ValueError(f"Utterance {utt} has fewer than {required_frames} frames")

        begin = time.monotonic()
        scores = (
            MODEL_WEIGHTS["pncc_phone"] * normalized_scores(pncc_phone, pncc_features)
            + MODEL_WEIGHTS["pncc_word"] * normalized_scores(pncc_word, pncc_features)
            + MODEL_WEIGHTS["mfcc_phone"] * normalized_scores(mfcc_phone, mfcc_features)
        )
        predictions.append(f"{utt} {path}\nResult = {pncc_phone.words[int(scores.argmax())]}\n")
        recognition_seconds += time.monotonic() - begin

    models = {
        str(path): path.stat().st_size
        for path in (args.pncc_phone_model, args.pncc_word_model, args.mfcc_phone_model)
    }
    (args.output / "result.txt").write_text("".join(predictions))
    summary = {
        "utterances": len(manifest),
        "weights": MODEL_WEIGHTS,
        "models": models,
        "model_bytes": sum(models.values()),
        "feature_seconds": feature_seconds,
        "recognition_seconds": recognition_seconds,
        "total_seconds": time.monotonic() - start,
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(summary)


if __name__ == "__main__":
    main()
