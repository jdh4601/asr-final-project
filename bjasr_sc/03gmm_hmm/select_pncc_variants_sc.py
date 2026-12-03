"""Compare fixed auditory feature combinations using only saved validation scores."""

# [AI 도움] OpenAI Codex로 동일 검증 발화·후보 정렬 검산과 조합 비교를 작성했다.
import argparse
import json
from pathlib import Path
import time

import numpy as np

from rerank_word_hmm_sc import standardize


def scores(directory, split):
    with np.load(directory / split / "scores.npz") as saved:
        return (saved["utterances"], saved["words"], saved["lengths"],
                standardize(saved["scores"] / saved["lengths"][:, None]))


def comparisons(root, split, variants, reference_phone_path):
    reference_phone = scores(reference_phone_path, split)
    reference_word = scores(Path("exp/pncc-word-1"), split)
    ids, words, lengths, phone_scores = reference_phone

    def aligned(result):
        if not all(np.array_equal(left, right) for left, right in zip(result[:3], (ids, words, lengths))):
            raise ValueError(f"Validation data or vocabulary differs for {split}")
        return result[3]

    truth = np.array([utt.split("/", 1)[0] for utt in ids])
    word_scores = aligned(reference_word)
    reference = 0.75 * phone_scores + 0.25 * word_scores
    previously_correct = words[reference.argmax(axis=1)] == truth
    result = {}

    def evaluate(name, values):
        ranking = np.argsort(-values, axis=1, kind="stable")
        correct = words[ranking[:, 0]] == truth
        result[name] = {
            "hits": int(correct.sum()),
            "top3": int((words[ranking[:, :3]] == truth[:, None]).any(axis=1).sum()),
            "fixed": int((~previously_correct & correct).sum()),
            "lost": int((previously_correct & ~correct).sum()),
        }

    evaluate("pncc:phone", phone_scores)
    evaluate("pncc:word", word_scores)
    evaluate("pncc:fusion", reference)
    for variant in variants:
        phone = aligned(scores(root / variant / "phone", split))
        word = aligned(scores(root / variant / "word", split))
        fusion = 0.75 * phone + 0.25 * word
        evaluate(f"{variant}:phone", phone)
        evaluate(f"{variant}:word", word)
        evaluate(f"{variant}:fusion", fusion)
        evaluate(f"{variant}:pncc+fusion", 0.5 * reference + 0.5 * fusion)
        evaluate(f"{variant}:pncc+phone", 0.5 * reference + 0.5 * phone)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--base-phone", type=Path, default=Path("exp/pncc-phone-4"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    start = time.monotonic()
    variants = json.loads((args.root / "preparation.json").read_text())["variants"]
    results = {
        name: comparisons(args.root, name, variants, args.base_phone)
        for name in ("valid-clean", "valid-noisy")
    }
    for name, clean in results["valid-clean"].items():
        noisy = results["valid-noisy"][name]
        print(f"{name:22} {clean['hits']:3}/{clean['top3']:3}  {noisy['hits']:3}/{noisy['top3']:3}"
              f"   noisy +{noisy['fixed']} -{noisy['lost']}")
    results["seconds"] = time.monotonic() - start
    output = args.output or args.root / "validation.json"
    output.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
