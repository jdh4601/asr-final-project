"""Decode an unlabeled WAV manifest with frozen PNCC HMMs and 75:25 scores."""

# [AI 도움] OpenAI Codex로 기존 두 HMM 디코더와 PNCC 특징을 연결했다.
import argparse
import json
from pathlib import Path
import time

import numpy as np

from decode_word_hmm_fusion_sc import load_decoder
from prepare_pncc_sc import PNCC
from rerank_word_hmm_sc import standardize
from run_noise_augmentation_sc import FEATURE_DIR, read_wave


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phone-model", type=Path, required=True)
    parser.add_argument("--word-model", type=Path, required=True)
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
    phone = load_decoder("phone", args.phone_model)
    word = load_decoder("word", args.word_model)
    if phone.words != word.words:
        raise ValueError("Phone and word models must predict the same vocabulary order")
    required_frames = max(int(phone.ends.max()), int(word.ends.max())) + 1
    args.output.mkdir(parents=True, exist_ok=False)
    extractor = PNCC()
    predictions = []
    feature_seconds = recognition_seconds = 0.0
    for utt, path in manifest:
        begin = time.monotonic()
        features = extractor.features(read_wave(FEATURE_DIR / path))
        feature_seconds += time.monotonic() - begin
        if len(features) < required_frames:
            raise ValueError(f"Utterance {utt} has fewer than {required_frames} frames")

        begin = time.monotonic()
        phone_score = standardize(phone.score(features)[None, :] / len(features))[0]
        word_score = standardize(word.score(features)[None, :] / len(features))[0]
        chosen = phone.words[int((0.75 * phone_score + 0.25 * word_score).argmax())]
        predictions.append(f"{utt} {path}\nResult = {chosen}\n")
        recognition_seconds += time.monotonic() - begin

    (args.output / "result.txt").write_text("".join(predictions))
    summary = {
        "utterances": len(manifest),
        "word_weight": 0.25,
        "models": {str(path): path.stat().st_size for path in (args.phone_model, args.word_model)},
        "model_bytes": args.phone_model.stat().st_size + args.word_model.stat().st_size,
        "feature_seconds": feature_seconds,
        "recognition_seconds": recognition_seconds,
        "total_seconds": time.monotonic() - start,
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(summary)


if __name__ == "__main__":
    main()
