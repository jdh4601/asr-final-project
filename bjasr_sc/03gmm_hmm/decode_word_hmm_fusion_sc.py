"""Decode an unlabeled WAV manifest with fixed phone and word HMMs."""

# [AI 도움] OpenAI Codex로 WAV만 교체할 수 있는 고정 모델 인식기를 작성했다.
import argparse
import importlib
import json
from pathlib import Path
import sys
import time

import numpy as np

from prepare_word_hmm_sc import STEPS
from rerank_word_hmm_sc import standardize
from run_noise_augmentation_sc import FEATURE_DIR, read_wave
from run_word_hmm_sc import Decoder, model_and_lexicon
from feature_postprocess_sc import apply_steps


def load_decoder(unit, model):
    hmm, lexicon = model_and_lexicon(unit, 8)
    expected = hmm.phones
    hmm.load_hmm(model)
    if hmm.phones != expected or hmm.num_dims != 39:
        raise ValueError(f"Incompatible {unit} model: {model}")
    return Decoder(hmm, lexicon)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phone-model", type=Path, required=True)
    parser.add_argument("--word-model", type=Path, required=True)
    parser.add_argument("--word-weight", type=float, default=0.25)
    parser.add_argument("--wav-scp", type=Path, required=True,
                        help="WAV paths are absolute or relative to 01compute_features")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--components", action="store_true", help="also write individual model predictions")
    args = parser.parse_args()
    if not 0 <= args.word_weight <= 1:
        parser.error("word weight must be between 0 and 1")
    start = time.monotonic()
    manifest = [line.split(maxsplit=1) for line in args.wav_scp.read_text().splitlines()]
    if not manifest or len({row[0] for row in manifest}) != len(manifest):
        raise ValueError("Missing or duplicate utterance IDs")
    phone = load_decoder("phone", args.phone_model)
    word = load_decoder("word", args.word_model)
    if phone.words != word.words:
        raise ValueError("Phone and word models must predict the same vocabulary in the same order")
    args.output.mkdir(parents=True, exist_ok=False)
    sys.path.insert(0, str(FEATURE_DIR))
    extractor = importlib.import_module("01_compute_mfcc_kr_sc").FeatureExtractor()
    np.random.seed(0)
    predictions = {"result": []}
    if args.components:
        predictions.update(phone=[], word=[])
    feature_seconds, recognition_seconds = 0.0, 0.0
    for utt, path in manifest:
        begin = time.monotonic()
        waveform = read_wave(FEATURE_DIR / path)
        features = apply_steps(extractor.ComputeMFCC(waveform), STEPS)
        feature_seconds += time.monotonic() - begin
        begin = time.monotonic()
        phone_score = phone.score(features) / len(features)
        word_score = word.score(features) / len(features)
        joined = (1 - args.word_weight) * standardize(phone_score[None, :])[0]
        joined += args.word_weight * standardize(word_score[None, :])[0]
        recognition_seconds += time.monotonic() - begin
        predictions["result"].append(f"{utt} {path}\nResult = {phone.words[int(joined.argmax())]}\n")
        if args.components:
            predictions["phone"].append(f"{utt} {path}\nResult = {phone.words[int(phone_score.argmax())]}\n")
            predictions["word"].append(f"{utt} {path}\nResult = {word.words[int(word_score.argmax())]}\n")

    for name, rows in predictions.items():
        (args.output / (name + ".txt")).write_text("".join(rows))
    summary = {
        "utterances": len(manifest),
        "word_weight": args.word_weight,
        "models": {str(path): path.stat().st_size for path in (args.phone_model, args.word_model)},
        "feature_seconds": round(feature_seconds, 2),
        "recognition_seconds": round(recognition_seconds, 2),
        "total_seconds": round(time.monotonic() - start, 2),
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(summary)


if __name__ == "__main__":
    main()
