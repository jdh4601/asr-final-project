"""Compare shorter and optional phoneme-HMM boundary pauses with fixed PNCC features."""

# [AI 도움] OpenAI Codex로 기존 음소 HMM의 묵음 상태를 부분 경로로 재조합했다.
import argparse
import json
from pathlib import Path
import time

import numpy as np

from decode_pncc_forward_sc import extract_rows
from decode_word_hmm_fusion_sc import load_decoder
from rerank_word_hmm_sc import standardize
from run_word_hmm_sc import load_rows, model_and_lexicon
from word_hmm_math_sc import Decoder


class PauseDecoder(Decoder):
    def __init__(self, hmm, lexicon, mode):
        super().__init__(hmm, lexicon)
        syllable_states = hmm.num_states
        paths = []
        self.choices = {
            "short": ((1, 1),),
            "optional": ((3, 3), (0, 3), (3, 0), (0, 0)),
        }[mode]
        if syllable_states != 3:
            raise ValueError("Expected three states per phoneme")
        words = len(self.words)
        for left, right in self.choices:
            for row, end in zip(self.states, self.ends):
                paths.append(np.concatenate((row[:left], row[syllable_states:end + 1 - syllable_states],
                                             row[end + 1 - right:end + 1])))
        self.ends = np.array([len(path) - 1 for path in paths])
        self.states = np.zeros((len(paths), int(self.ends.max()) + 1), dtype=int)
        for row, path in zip(self.states, paths):
            row[:len(path)] = path
        self.loop = self.bank.transitions[self.states, 0]
        self.advance = self.bank.transitions[self.states[:, :-1], 1]
        self.rows = np.arange(len(paths))
        self.word_count = words

    def score(self, features):
        emissions = self.bank.emissions(features)[:, self.states]
        previous = np.full(self.states.shape, -np.inf)
        previous[:, 0] = emissions[0, :, 0]
        for frame in emissions[1:]:
            current = previous + self.loop
            current[:, 1:] = np.maximum(current[:, 1:], previous[:, :-1] + self.advance)
            previous = current + frame
        return previous[self.rows, self.ends].reshape(-1, self.word_count).max(axis=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phone-model", type=Path, required=True)
    parser.add_argument("--word-model", type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--wav-scp", type=Path)
    source.add_argument("--features-scp", type=Path)
    parser.add_argument("--mode", choices=("short", "optional"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    start = time.monotonic()
    hmm, lexicon = model_and_lexicon("phone", 8)
    expected = hmm.phones
    hmm.load_hmm(args.phone_model)
    if hmm.phones != expected or hmm.num_dims != 39:
        raise ValueError("Incompatible phoneme model")
    phone = PauseDecoder(hmm, lexicon, args.mode)
    word = load_decoder("word", args.word_model)
    if phone.words != word.words:
        raise ValueError("Incompatible vocabularies")
    rows = load_rows(args.features_scp) if args.features_scp else extract_rows(args.wav_scp)
    args.output.mkdir(parents=True, exist_ok=False)
    predictions = {}
    recognition_seconds = 0.0
    required_frames = max(int(phone.ends.max()), int(word.ends.max())) + 1
    for utt, path, features in rows:
        if utt in predictions or len(features) < required_frames:
            raise ValueError(f"Duplicate ID or insufficient frames: {utt}")
        begin = time.monotonic()
        p = standardize(phone.score(features)[None, :] / len(features))[0]
        w = standardize(word.score(features)[None, :] / len(features))[0]
        chosen = phone.words[int((0.75 * p + 0.25 * w).argmax())]
        predictions[utt] = f"{utt} {path}\nResult = {chosen}\n"
        recognition_seconds += time.monotonic() - begin
    if not predictions:
        raise ValueError("Empty input")
    (args.output / "result.txt").write_text("".join(predictions.values()))
    summary = {
        "mode": args.mode, "utterances": len(predictions),
        "model_bytes": args.phone_model.stat().st_size + args.word_model.stat().st_size,
        "recognition_seconds": recognition_seconds, "total_seconds": time.monotonic() - start,
    }
    if args.features_scp:
        summary["hits"] = sum(value.splitlines()[1] == f"Result = {utt.split('/')[0]}"
                              for utt, value in predictions.items())
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(summary)


if __name__ == "__main__":
    main()
