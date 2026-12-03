"""Decode PNCC using fixed model and speed-view weights."""

# [AI 도움] OpenAI Codex로 속도별 PNCC 점수를 평균하는 인식기를 작성했다.
import argparse
import hashlib
import json
from pathlib import Path
import time

from decode_word_hmm_fusion_sc import load_decoder
from prepare_pncc_sc import PNCC
from prepare_pncc_speed_sc import speed_waveform
from rerank_word_hmm_sc import standardize
from run_noise_augmentation_sc import FEATURE_DIR, read_wave


VIEW_WEIGHTS = ((1.0, 0.5), (0.9, 0.25), (1.1, 0.25))


class SpeedDecoder:
    def __init__(self, phone_model, word_model):
        self.phone = load_decoder("phone", phone_model)
        self.word = load_decoder("word", word_model)
        if self.phone.words != self.word.words:
            raise ValueError("The models must share a vocabulary order")
        self.words = self.phone.words
        self.minimum = max(int(self.phone.ends.max()), int(self.word.ends.max())) + 1
        self.extractor = PNCC()
        self.feature_seconds = 0.0
        self.recognition_seconds = 0.0

    def score(self, waveform, utt):
        baseline = None
        mean = None
        for rate, weight in VIEW_WEIGHTS:
            start = time.monotonic()
            features = self.extractor.features(speed_waveform(waveform, rate))
            self.feature_seconds += time.monotonic() - start
            if rate != 1 and len(features) < self.minimum:
                # A short input can still be decoded with its original features.
                continue
            if len(features) < self.minimum:
                raise ValueError(f"{utt}: fewer than {self.minimum} frames")
            start = time.monotonic()
            phone = standardize(self.phone.score(features)[None, :] / len(features))[0]
            word = standardize(self.word.score(features)[None, :] / len(features))[0]
            score = 0.75 * phone + 0.25 * word
            if rate == 1:
                baseline = score
                mean = score.copy()
            else:
                mean += weight * (score - baseline)
            self.recognition_seconds += time.monotonic() - start
        return baseline, mean


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phone-model", type=Path, required=True)
    parser.add_argument("--word-model", type=Path, required=True)
    parser.add_argument("--wav-scp", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    start = time.monotonic()
    rows = [line.split(maxsplit=1) for line in args.wav_scp.read_text().splitlines()]
    if not rows or any(len(row) != 2 for row in rows) or len({row[0] for row in rows}) != len(rows):
        raise ValueError("Expected a nonempty WAV manifest with unique IDs")
    decoder = SpeedDecoder(args.phone_model, args.word_model)
    args.output.mkdir(parents=True, exist_ok=False)
    predictions = []
    for utt, path in rows:
        _, scores = decoder.score(read_wave(FEATURE_DIR / path), utt)
        predictions.append(f"{utt} {path}\nResult = {decoder.words[int(scores.argmax())]}\n")
    (args.output / "result.txt").write_text("".join(predictions))
    models = (args.phone_model, args.word_model)
    summary = {
        "utterances": len(rows),
        "view_weights": VIEW_WEIGHTS,
        "model_bytes": sum(path.stat().st_size for path in models),
        "model_sha256": {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in models},
        "feature_seconds": decoder.feature_seconds,
        "recognition_seconds": decoder.recognition_seconds,
        "total_seconds": time.monotonic() - start,
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(summary)


if __name__ == "__main__":
    main()
