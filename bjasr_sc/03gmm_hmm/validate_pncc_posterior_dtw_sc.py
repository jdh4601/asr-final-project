"""Validate all-example DTW in phone and phone-state posterior spaces."""

# [AI 도움] OpenAI Codex로 전화소·상태 방출 점수의 템플릿 표현을 비교했다.
import json
from pathlib import Path
import time

import numpy as np

from decode_word_hmm_fusion_sc import load_decoder
from dtw_pncc_sc import batch_scores, frozen_score, validation_baseline
from rerank_kernel_sc import temporal_batch, changes
from run_word_hmm_sc import load_rows


def posterior(emissions, mode, temperature):
    if mode == "phone":
        emissions = np.logaddexp.reduce(emissions.reshape(len(emissions), -1, 3), axis=-1)
    stable = (emissions - emissions.max(axis=1, keepdims=True)) / temperature
    unnormalized = np.exp(stable)
    return np.sqrt(unnormalized / unnormalized.sum(axis=1, keepdims=True))


def trial(outputs, labels, evaluation, mode, temperature, frames, radius):
    grids = {
        name: temporal_batch(
            [(utt, path, posterior(features, mode, temperature)) for utt, path, features in rows],
            frames,
        ).astype(np.float32)
        for name, rows in outputs.items()
    }
    results = {
        name: batch_scores(grids[name], grids["train"], radius, labels, words, (1, 3, 7))
        for name, (words, _, _) in evaluation.items()
    }
    runs = []
    for neighbors in (1, 3, 7):
        for weight in (0.15, 0.30, 0.50, 1.0):
            for top in (3, 35):
                metrics = {
                    name: changes(
                        words, truth, hmm.argmax(axis=1),
                        frozen_score(hmm, results[name][neighbors], weight, top),
                    )
                    for name, (words, truth, hmm) in evaluation.items()
                }
                runs.append(dict(mode=mode, temp=temperature, frames=frames, radius=radius,
                                 k=neighbors, weight=weight, top=top, metrics=metrics))
    return runs


def main():
    started = time.monotonic()
    root = Path("exp")
    phone = load_decoder("phone", root / "pncc-phone-4/4mix.hmm")
    splits = ("valid-clean", "valid-noisy")
    rows = {name: load_rows(root / "pncc-split" / f"{name}.scp") for name in ("train", *splits)}
    outputs = {
        name: [(utt, path, phone.bank.emissions(features)) for utt, path, features in data]
        for name, data in rows.items()
    }
    labels = np.asarray([utt.split("/", 1)[0] for utt, _, _ in rows["train"]])
    evaluation = {}
    for name in splits:
        words, scores = validation_baseline(root, name, rows[name])
        truth = np.asarray([utt.split("/", 1)[0] for utt, _, _ in rows[name]])
        evaluation[name] = (words, truth, scores)

    runs = []
    for mode in ("phone", "state"):
        for temperature in (4, 10, 20):
            for frames, radius in ((24, 6), (32, 8)):
                runs.extend(trial(outputs, labels, evaluation, mode, temperature, frames, radius))
    runs.sort(key=lambda row: (-row["metrics"]["valid-noisy"]["hits"],
                              -row["metrics"]["valid-clean"]["hits"], row["weight"]))
    output = {"seconds": time.monotonic() - started, "runs": runs}
    (root / "pncc-posterior-probe.json").write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(runs[:5], indent=2))


if __name__ == "__main__":
    main()
