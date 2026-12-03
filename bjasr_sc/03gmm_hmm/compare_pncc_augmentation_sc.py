"""Compare PNCC noise augmentation and clean repetition on held-out speakers."""

# [AI 도움] OpenAI Codex로 검증 점수 정렬, 가중합 및 발화별 변화를 검산했다.
import argparse
import json
from pathlib import Path
import time

import numpy as np

from rerank_word_hmm_sc import standardize


def scores(directory, split, reference):
    with np.load(directory / split / "scores.npz") as data:
        for key in ("words", "utterances", "lengths"):
            if not np.array_equal(data[key], reference[key]):
                raise ValueError(f"{key} differs between models: {directory}/{split}")
        values = data["scores"] / data["lengths"][:, None]
        if not np.isfinite(values).all():
            raise ValueError(f"Non-finite scores: {directory}/{split}")
        return standardize(values)


def compare(args, split):
    with np.load(args.base_phone / split / "scores.npz") as data:
        words = data["words"]
        utterances = data["utterances"]
        truth = np.array([utt.split("/")[0] for utt in utterances])
        if len(set(utterances)) != 210:
            raise ValueError(f"{split} must have 210 unique validation IDs")
        baseline = scores(args.base_phone, split, data)
        word = scores(args.word, split, data)
        repeat = scores(args.repeat, split, data)
        noisy = scores(args.noisy, split, data)
    baseline_correct = words[(0.75 * baseline + 0.25 * word).argmax(axis=1)] == truth

    def measure(values):
        ranked = np.argsort(-values, axis=1, kind="stable")
        correct = words[ranked[:, 0]] == truth
        return dict(
            hits=int(correct.sum()),
            top3=int((words[ranked[:, :3]] == truth[:, None]).any(axis=1).sum()),
            fixed=int((~baseline_correct & correct).sum()),
            lost=int((baseline_correct & ~correct).sum()),
        )

    measurements = {}
    for name, phone in (("base", baseline), ("repeat", repeat), ("esc50", noisy)):
        measurements[f"{name}-phone"] = measure(phone)
        measurements[f"{name}-fusion"] = measure(0.75 * phone + 0.25 * word)
    for fraction in (0.25, 0.5, 0.75):
        fused = 0.75 * ((1 - fraction) * baseline + fraction * noisy) + 0.25 * word
        measurements[f"esc50-blend-{fraction}"] = measure(fused)
    return measurements


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-phone", type=Path, default=Path("exp/pncc-phone-4"))
    parser.add_argument("--word", type=Path, default=Path("exp/pncc-word-1"))
    parser.add_argument("--repeat", type=Path, default=Path("exp/pncc-augmentation-clean-repeat-phone-4"))
    parser.add_argument("--noisy", type=Path, default=Path("exp/pncc-augmentation-esc50-phone-4"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    start = time.monotonic()
    results = {split: compare(args, split) for split in ("valid-clean", "valid-noisy")}
    results["seconds"] = round(time.monotonic() - start, 3)
    with args.output.open("x") as output:
        output.write(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
