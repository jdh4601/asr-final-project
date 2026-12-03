"""Combine validated DTW representations with independently validated noise HMMs."""

# [AI 도움] OpenAI Codex로 기존 PNCC와 ESC-50 증강 모델의 DTW 결합을 비교했다.
import json
from pathlib import Path
import time

import numpy as np

from decode_pncc_posterior_dtw_sc import posterior_grid
from decode_word_hmm_fusion_sc import load_decoder
from dtw_pncc_sc import batch_scores, temporal_vectors, validation_baseline
from rerank_kernel_sc import baseline_scores, changes
from rerank_word_hmm_sc import standardize
from run_word_hmm_sc import load_rows


def select_grids(rows, phone):
    return np.stack([posterior_grid(phone, features) for _, _, features in rows])


def main():
    started = time.monotonic()
    root = Path("exp")
    esc_directory = root / "pncc-augmentation-esc50-phone-4"
    phone = load_decoder("phone", root / "pncc-phone-4/4mix.hmm")
    esc_phone = load_decoder("phone", esc_directory / "4mix.hmm")
    splits = ("valid-clean", "valid-noisy")
    rows = {name: load_rows(root / "pncc-split" / f"{name}.scp") for name in ("train", *splits)}
    labels = np.asarray([utt.split("/", 1)[0] for utt, _, _ in rows["train"]])
    features = {
        "raw": {name: temporal_vectors(data, 24, 0.25) for name, data in rows.items()},
        "state": {name: select_grids(data, phone) for name, data in rows.items()},
        "esc-state": {name: select_grids(data, esc_phone) for name, data in rows.items()},
    }
    runs = {}
    for name in splits:
        words, baseline = validation_baseline(root, name, rows[name])
        ids = [utt for utt, _, _ in rows[name]]
        truth = np.asarray([utt.split("/", 1)[0] for utt in ids])
        with np.load(esc_directory / name / "scores.npz") as phone_scores, np.load(
            root / "pncc-word-1" / name / "scores.npz"
        ) as word_scores:
            lengths = phone_scores["lengths"]
            for matrix in (phone_scores, word_scores):
                np.testing.assert_array_equal(matrix["words"], words)
                np.testing.assert_array_equal(matrix["utterances"], ids)
                np.testing.assert_array_equal(matrix["lengths"], lengths)
            augmented = baseline_scores(phone_scores["scores"], word_scores["scores"], lengths)
        raw, state, esc_state = [
            batch_scores(data[name], data["train"], 6, labels, words, (k,))[k]
            for data, k in zip(features.values(), (1, 3, 3))
        ]
        options = {"baseline": baseline}
        for view, matrix in (("state", state), ("esc-state", esc_state), ("raw", raw)):
            normalized = standardize(matrix)
            for model, hmm in (("base", baseline), ("esc", augmented)):
                for weight in (0.10, 0.15, 0.30):
                    options[f"{view}/{model}/{weight}"] = (1 - weight) * hmm + weight * normalized
        options["esc"] = augmented
        options["both-dtw/esc"] = 0.70 * augmented + 0.15 * (standardize(state) + standardize(raw))
        options["both-hmm/state"] = 0.425 * (augmented + baseline) + 0.15 * standardize(state)
        for key, scores in options.items():
            runs.setdefault(key, {})[name] = changes(
                words, truth, baseline.argmax(axis=1), scores.argmax(axis=1),
            )
        np.savez_compressed(root / f"pncc-dtw-representations-{name}.npz", words=words, ids=ids,
                            base=baseline, esc=augmented, raw=raw, state=state, esc_state=esc_state)

    ranked = sorted(runs.items(), key=lambda row: (-row[1]["valid-noisy"]["hits"],
                                                  -row[1]["valid-clean"]["hits"]))
    out = {"seconds": time.monotonic() - started, "runs": dict(ranked)}
    (root / "pncc-augmentation-dtw.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(dict(ranked[:10]), indent=2))


if __name__ == "__main__":
    main()
