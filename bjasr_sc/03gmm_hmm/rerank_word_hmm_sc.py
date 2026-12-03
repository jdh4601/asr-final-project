"""Fuse word and phone HMM scores, or rerank the phone HMM top three with DTW."""

# [AI 도움] OpenAI Codex로 검증용 점수 결합과 DTW 후보 재채점을 작성했다.
import argparse
import json
from pathlib import Path
import time

import numpy as np

import run_feature_experiment_sc as experiment
from run_word_hmm_sc import load_rows

FRAMES = 32


def standardize(matrix):
    return (matrix - matrix.mean(axis=1, keepdims=True)) / np.maximum(
        matrix.std(axis=1, keepdims=True), 1e-12
    )


def resample(features):
    time = np.linspace(0, len(features) - 1, FRAMES)
    return np.stack([np.interp(time, np.arange(len(features)), dim) for dim in features.T], axis=1)


def build_templates(rows):
    by_word = {}
    for utt, _, features in rows:
        by_word.setdefault(utt.split("/")[0], []).append(resample(features))
    templates = {}
    for word, samples in by_word.items():
        if len(samples) < 3:
            raise ValueError(f"Fewer than three training templates for {word}")
        data = np.stack(samples)
        flat = data.reshape(len(data), -1)
        distances = np.mean((flat[:, None] - flat[None, :]) ** 2, axis=2)
        chosen = [int(distances.sum(axis=0).argmin())]
        for _ in range(2):
            chosen.append(int(distances[:, chosen].min(axis=1).argmax()))
        for _ in range(3):
            groups = distances[:, chosen].argmin(axis=1)
            for group in range(3):
                indices = np.flatnonzero(groups == group)
                if len(indices):
                    chosen[group] = int(indices[distances[np.ix_(indices, indices)].sum(axis=1).argmin()])
        templates[word] = data[chosen]
    return templates


def dtw_costs(query, templates, band=7):
    # Unit-length output per template. Frames outside the Sakoe-Chiba band are unreachable.
    distances = np.mean((query[:, None, None, :] - templates[None, :, :, :]) ** 2, axis=-1)
    n, count, m = distances.shape
    dp = np.full((n + 1, m + 1, count), np.inf)
    dp[0, 0] = 0
    for diagonal in range(2, n + m + 1):
        rows = np.arange(max(1, diagonal - m), min(n, diagonal - 1) + 1)
        cols = diagonal - rows
        select = abs(rows - cols) <= band
        rows, cols = rows[select], cols[select]
        previous = np.minimum(np.minimum(dp[rows - 1, cols], dp[rows, cols - 1]), dp[rows - 1, cols - 1])
        dp[rows, cols] = previous + distances[rows - 1, :, cols - 1]
    return dp[-1, -1] / n


def prepare_dtw_ranking(rows, scores, words, templates):
    top3 = np.argsort(-scores, axis=1, kind="stable")[:, :3]
    candidate_bank = np.asarray([[templates[words[index]] for index in order] for order in top3])
    dtw = []
    for (_, _, data), bank in zip(rows, candidate_bank):
        costs = dtw_costs(resample(data), bank.reshape(-1, FRAMES, data.shape[1]))
        dtw.append(-costs.reshape(3, -1).min(axis=1))
    return top3, standardize(np.take_along_axis(scores, top3, axis=1)), standardize(np.asarray(dtw))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phone-scores", required=True, type=Path)
    options = parser.add_mutually_exclusive_group(required=True)
    options.add_argument("--word-scores", type=Path)
    options.add_argument("--templates-scp", type=Path)
    parser.add_argument("--features-scp", required=True, type=Path)
    parser.add_argument("--weights", default="0,0.25,0.5,0.75,1")
    parser.add_argument("--public", action="store_true")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    weights = [float(val) for val in args.weights.split(",")]
    if not weights or any(not 0 <= value <= 1 for value in weights):
        parser.error("Weights must be between 0 and 1")
    if args.public and len(weights) != 1:
        parser.error("Freeze one weight on validation before public evaluation")

    start = time.monotonic()
    args.output.mkdir(parents=True, exist_ok=False)
    rows = load_rows(args.features_scp)
    ids = [row[0] for row in rows]
    phone = np.load(args.phone_scores)
    words = phone["words"]
    np.testing.assert_array_equal(phone["utterances"], ids)
    if args.word_scores:
        word = np.load(args.word_scores)
        np.testing.assert_array_equal(word["utterances"], ids)
        np.testing.assert_array_equal(word["words"], words)
        np.testing.assert_array_equal(word["lengths"], phone["lengths"])
        candidates = np.broadcast_to(np.arange(len(words)), phone["scores"].shape)
        base = standardize(phone["scores"] / phone["lengths"][:, None])
        alternative = standardize(word["scores"] / word["lengths"][:, None])
    else:
        templates = build_templates(load_rows(args.templates_scp))
        candidates, base, alternative = prepare_dtw_ranking(rows, phone["scores"], words, templates)

    predictions = []
    for weight in weights:
        indices = ((1 - weight) * base + weight * alternative).argmax(axis=1)
        selected = words[candidates[np.arange(len(ids)), indices]]
        output = args.output / f"weight-{weight:g}.txt"
        output.write_text("".join(f"{utt} {path}\nResult = {prediction}\n"
                                  for (utt, path, _), prediction in zip(rows, selected)))
        predictions.append((weight, selected))

    if args.public:
        labels = dict(row.split() for row in experiment.TEST_LABEL.read_text().splitlines())
        if set(labels) != set(ids):
            raise ValueError("Public predictions and labels have different utterance IDs")
        truth = [labels[utt] for utt in ids]
    else:
        truth = [utt.split("/")[0] for utt in ids]
    summary = {"total": len(ids), "seconds": round(time.monotonic() - start, 2),
               "hits": {weight: int(sum(selected == truth)) for weight, selected in predictions}}
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(summary)


if __name__ == "__main__":
    main()
