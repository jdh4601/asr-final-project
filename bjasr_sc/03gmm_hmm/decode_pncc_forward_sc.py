"""Compare PNCC Viterbi and Forward scores with stored HMMs."""

# [AI 도움] OpenAI Codex로 기존 비터비 디코더의 상태 배열을 재사용해
# 같은 상태·천이·방출확률에서 전향 점수를 계산한다.
import argparse
import json
from pathlib import Path
import time

import numpy as np

from decode_word_hmm_fusion_sc import load_decoder
from prepare_pncc_sc import PNCC
from rerank_word_hmm_sc import standardize
from run_noise_augmentation_sc import FEATURE_DIR, read_wave
from run_word_hmm_sc import load_rows


def forward_score(decoder, features):
    emissions = decoder.bank.emissions(features)[:, decoder.states]
    previous = np.full(decoder.states.shape, -np.inf)
    previous[:, 0] = emissions[0, :, 0]
    for frame in emissions[1:]:
        current = previous + decoder.loop
        current[:, 1:] = np.logaddexp(current[:, 1:], previous[:, :-1] + decoder.advance)
        previous = current + frame
    return previous[np.arange(len(decoder.words)), decoder.ends]


def component_scores(decoder, features, mode):
    if mode == "viterbi":
        return decoder.score(features)
    forward = forward_score(decoder, features)
    if mode == "forward":
        return forward
    return 0.5 * (decoder.score(features) + forward)


def extract_rows(manifest):
    extractor = PNCC()
    for line in manifest.read_text().splitlines():
        utt, path = line.split(maxsplit=1)
        yield utt, path, extractor.features(read_wave(FEATURE_DIR / path)).astype(float)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phone-model", type=Path, required=True)
    parser.add_argument("--word-model", type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--wav-scp", type=Path)
    source.add_argument("--features-scp", type=Path)
    parser.add_argument("--mode", choices=("viterbi", "forward", "blend"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    start = time.monotonic()
    phone = load_decoder("phone", args.phone_model)
    word = load_decoder("word", args.word_model)
    if phone.words != word.words:
        raise ValueError("Incompatible vocabularies")
    required_frames = max(int(phone.ends.max()), int(word.ends.max())) + 1
    rows = load_rows(args.features_scp) if args.features_scp else extract_rows(args.wav_scp)
    args.output.mkdir(parents=True, exist_ok=False)
    predictions = {}
    recognition_seconds = 0.0
    for utt, path, features in rows:
        if utt in predictions or len(features) < required_frames:
            raise ValueError(f"Duplicate ID or insufficient frames: {utt}")
        begin = time.monotonic()
        phone_score = standardize(component_scores(phone, features, args.mode)[None, :] / len(features))[0]
        word_score = standardize(component_scores(word, features, args.mode)[None, :] / len(features))[0]
        chosen = phone.words[int((0.75 * phone_score + 0.25 * word_score).argmax())]
        predictions[utt] = f"{utt} {path}\nResult = {chosen}\n"
        recognition_seconds += time.monotonic() - begin
    if not predictions:
        raise ValueError("Empty input")

    (args.output / "result.txt").write_text("".join(predictions.values()))
    summary = {
        "mode": args.mode,
        "utterances": len(predictions),
        "model_bytes": args.phone_model.stat().st_size + args.word_model.stat().st_size,
        "recognition_seconds": recognition_seconds,
        "total_seconds": time.monotonic() - start,
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(summary)


if __name__ == "__main__":
    main()
