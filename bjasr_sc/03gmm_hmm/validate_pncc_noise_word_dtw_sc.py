"""Validate one prespecified substitution of an ESC-50 word model in DTW fusion."""

# [AI 도움] OpenAI Codex로 고정한 posterior DTW 결합의 단어 HMM만 교체해 확인했다.
import json
from pathlib import Path
import time

import numpy as np

from rerank_kernel_sc import baseline_scores, changes
from rerank_word_hmm_sc import standardize


def main():
    started = time.monotonic()
    root = Path("exp")
    comparisons = {}
    for split in ("valid-clean", "valid-noisy"):
        with np.load(root / "pncc-augmentation-esc50-phone-4" / split / "scores.npz") as phone, np.load(
            root / "pncc-esc50-word-1" / split / "scores.npz"
        ) as word, np.load(root / f"pncc-dtw-representations-{split}.npz") as dtw:
            words, ids, lengths = phone["words"], phone["utterances"], phone["lengths"]
            np.testing.assert_array_equal(ids, word["utterances"])
            np.testing.assert_array_equal(ids, dtw["ids"])
            np.testing.assert_array_equal(words, word["words"])
            np.testing.assert_array_equal(words, dtw["words"])
            np.testing.assert_array_equal(lengths, word["lengths"])
            augmented = baseline_scores(phone["scores"], word["scores"], lengths)
            original = 0.85 * dtw["esc"] + 0.15 * standardize(dtw["esc_state"])
            mixed = 0.85 * augmented + 0.15 * standardize(dtw["esc_state"])
            truth = np.asarray([utt.split("/", 1)[0] for utt in ids])
        comparisons[split] = {
            "original": changes(words, truth, original.argmax(axis=1), original.argmax(axis=1)),
            "noise-word": changes(words, truth, original.argmax(axis=1), mixed.argmax(axis=1)),
        }
    output = {"seconds": time.monotonic() - started, "validation": comparisons}
    (root / "pncc-noise-word-dtw.json").write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
