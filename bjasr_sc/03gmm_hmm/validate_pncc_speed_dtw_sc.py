"""Test prespecified DTW corrections to speed and speed/noise HMMs on validation."""

# [AI 도움] OpenAI Codex로 기존 DTW와 독립 증강 HMM을 검증 입력에서 결합했다.
import json
from pathlib import Path
import time

import numpy as np

from decode_pncc_posterior_dtw_sc import NEIGHBORS, RADIUS, posterior_grid
from decode_word_hmm_fusion_sc import load_decoder
from dtw_pncc_sc import batch_scores
from rerank_kernel_sc import baseline_scores, changes
from rerank_word_hmm_sc import standardize
from run_word_hmm_sc import load_rows


def main():
    started = time.monotonic()
    root = Path("exp")
    input_dir = root / "pncc-split"
    speed_dir = root / "pncc-speed-augmented/phone-4"
    model = load_decoder("phone", speed_dir / "4mix.hmm")
    train = load_rows(input_dir / "train.scp")
    bank = np.stack([posterior_grid(model, features) for _, _, features in train])
    labels = np.asarray([utt.split("/", 1)[0] for utt, _, _ in train])
    comparisons = {}
    for split in ("valid-clean", "valid-noisy"):
        rows = load_rows(input_dir / f"{split}.scp")
        query = np.stack([posterior_grid(model, features) for _, _, features in rows])
        ids = [utt for utt, _, _ in rows]
        truth = np.asarray([utt.split("/", 1)[0] for utt in ids])
        with np.load(speed_dir / split / "scores.npz") as speed, np.load(
            root / "pncc-word-1" / split / "scores.npz"
        ) as word, np.load(
            root / f"pncc-dtw-representations-{split}.npz"
        ) as dtw, np.load(
            root / "pncc-augmentation-esc50-phone-4" / split / "scores.npz"
        ) as esc:
            words = speed["words"]
            lengths = speed["lengths"]
            for matrix in (speed, word, esc):
                np.testing.assert_array_equal(ids, matrix["utterances"])
                np.testing.assert_array_equal(words, matrix["words"])
                np.testing.assert_array_equal(lengths, matrix["lengths"])
            np.testing.assert_array_equal(ids, dtw["ids"])
            np.testing.assert_array_equal(words, dtw["words"])
            speed_base = baseline_scores(speed["scores"], word["scores"], lengths)
            esc_base = baseline_scores(esc["scores"], word["scores"], lengths)
            raw_dtw = standardize(dtw["raw"])
            esc_posterior = standardize(dtw["esc_state"])
        speed_posterior = standardize(
            batch_scores(query, bank, RADIUS, labels, words, (NEIGHBORS,))[NEIGHBORS]
        )
        both = 0.5 * (speed_base + esc_base)
        options = {
            "speed": speed_base,
            "speed-posterior-15": 0.85 * speed_base + 0.15 * speed_posterior,
            "speed-raw-10": 0.90 * speed_base + 0.10 * raw_dtw,
            "speed-noise": both,
            "speed-noise-shared-posterior-15": 0.85 * both + 0.075 * (speed_posterior + esc_posterior),
            "speed-noise-speed-posterior-15": 0.85 * both + 0.15 * speed_posterior,
            "speed-noise-esc-posterior-15": 0.85 * both + 0.15 * esc_posterior,
        }
        comparisons[split] = {
            name: changes(words, truth, speed_base.argmax(axis=1), scores.argmax(axis=1))
            for name, scores in options.items()
        }
    result = {"seconds": time.monotonic() - started, "validation": comparisons}
    (root / "pncc-speed-dtw.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
