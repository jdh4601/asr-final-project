"""Train a NumPy RBF ridge classifier and rescore the fixed HMM top three."""

# [AI 도움] OpenAI Codex로 RBF 커널 릿지 학습, 검증 탐색 및 재채점을 작성했다.
import argparse
import json
from pathlib import Path
import time

import numpy as np

from rerank_word_hmm_sc import standardize
from run_word_hmm_sc import load_rows


FRAMES = (16, 24, 32)
BANDWIDTH_SCALES = (0.5, 1.0, 2.0)
REGULARIZATION = (0.001, 0.03, 0.3)
RERANK_WEIGHTS = (0.15, 0.3, 0.5, 0.75, 1.0)


def temporal_grid(features, frames):
    positions = np.linspace(0, len(features) - 1, frames)
    left = positions.astype(int)
    right = np.minimum(left + 1, len(features) - 1)
    proportion = (positions - left)[:, None]
    return features[left] + proportion * (features[right] - features[left])


def temporal_batch(rows, frames):
    return np.stack([temporal_grid(features, frames) for _, _, features in rows])


def flatten_features(grids, mean, spread):
    normalized = (grids - mean) / spread
    return normalized.reshape(len(grids), -1)


def squared_distances(left, right):
    return np.maximum(
        np.sum(left ** 2, axis=1)[:, None]
        + np.sum(right ** 2, axis=1)[None, :] - 2 * np.einsum("ik,jk->ij", left, right),
        0,
    )


def training_matrices(rows, words, frames):
    grids = temporal_batch(rows, frames)
    mean = grids.mean(axis=(0, 1))
    spread = np.maximum(grids.std(axis=(0, 1)), 1e-8)
    bank = flatten_features(grids, mean, spread)
    labels = np.array([utt.split("/", 1)[0] for utt, _, _ in rows])
    if set(labels) != set(words):
        raise ValueError("Training rows must cover the HMM vocabulary")
    targets = (labels[:, None] == words[None, :]).astype(float)
    distances = squared_distances(bank, bank)
    median = float(np.median(distances[np.triu_indices(len(bank), k=1)]))
    if not np.isfinite(median) or median <= 0:
        raise ValueError("Training data must have positive median distance")
    return bank, mean, spread, targets, distances, median


def coefficients(distances, targets, bandwidth, regularization):
    kernel = np.exp(-distances / bandwidth)
    kernel.flat[::len(kernel) + 1] += regularization
    return np.linalg.solve(kernel, targets)


def baseline_scores(phones, words, lengths):
    return 0.75 * standardize(phones / lengths[:, None]) + 0.25 * standardize(words / lengths[:, None])


def rerank(hmm_scores, classifier_scores, weight):
    candidates = np.argsort(-hmm_scores, axis=1, kind="stable")[:, :3]
    hmm_top = np.take_along_axis(hmm_scores, candidates, axis=1)
    classifier_top = np.take_along_axis(standardize(classifier_scores), candidates, axis=1)
    blended = (1 - weight) * hmm_top + weight * classifier_top
    return candidates[np.arange(len(candidates)), blended.argmax(axis=1)]


def validation_scores(cache, split, rows):
    ids = [utt for utt, _, _ in rows]
    lengths = [len(features) for _, _, features in rows]
    with np.load(cache / "word-hmm-phone-4" / split / "scores.npz") as phone, np.load(
        cache / "word-hmm-word-1" / split / "scores.npz"
    ) as word:
        vocabulary = phone["words"]
        for source in (phone, word):
            np.testing.assert_array_equal(source["utterances"], ids)
            np.testing.assert_array_equal(source["words"], vocabulary)
            np.testing.assert_array_equal(source["lengths"], lengths)
        return vocabulary, baseline_scores(phone["scores"], word["scores"], np.asarray(lengths))


def changes(words, truth, baseline, predictions):
    old = words[baseline] == truth
    new = words[predictions] == truth
    return {
        "hits": int(new.sum()),
        "fixed": int((new & ~old).sum()),
        "lost": int((old & ~new).sum()),
    }


def fit(args):
    rows = load_rows(args.train_scp)
    configuration = json.loads(args.configuration.read_text())
    frames = configuration["frames"]
    words = np.asarray(configuration["words"])
    started = time.monotonic()
    bank, mean, spread, targets, distances, median = training_matrices(rows, words, frames)
    bandwidth = median * configuration["bandwidth_scale"]
    dual = coefficients(distances, targets, bandwidth, configuration["regularization"])
    np.savez_compressed(
        args.output, bank=bank, mean=mean, spread=spread, dual=dual,
        bandwidth=bandwidth, frames=frames, words=words,
        weight=configuration["weight"],
    )
    print(json.dumps({"seconds": time.monotonic() - started, "training": len(rows), "bandwidth": bandwidth}))


def search(args):
    started = time.monotonic()
    rows = load_rows(args.split / "train.scp")
    splits = ("valid-clean", "valid-noisy")
    validation = {split: load_rows(args.split / f"{split}.scp") for split in splits}
    train_ids = {utt for utt, _, _ in rows}
    train_speakers = {utt.split("/", 1)[1].split("_nohash_", 1)[0] for utt in train_ids}
    validation_ids = {utt for utt, _, _ in validation[splits[0]]}
    validation_speakers = {
        utt.split("/", 1)[1].split("_nohash_", 1)[0] for utt in validation_ids
    }
    if train_speakers & validation_speakers:
        raise ValueError("Training and validation speakers overlap")
    if validation_ids != {utt for utt, _, _ in validation[splits[1]]}:
        raise ValueError("Validation conditions cover different utterances")
    base = {}
    baselines = {}
    for split in splits:
        words, scores = validation_scores(args.cache, split, validation[split])
        truth = np.array([utt.split("/", 1)[0] for utt, _, _ in validation[split]])
        order = np.argsort(-scores, axis=1, kind="stable")
        base[split] = (words, scores, truth, order[:, 0])
        baselines[split] = {
            "top1": int((words[order[:, 0]] == truth).sum()),
            "top3": int(np.any(words[order[:, :3]] == truth[:, None], axis=1).sum()),
            "total": len(truth),
        }

    np.testing.assert_array_equal(base[splits[0]][0], base[splits[1]][0])
    words = base[splits[0]][0]
    runs = []
    for frames in FRAMES:
        bank, mean, spread, targets, distances, median = training_matrices(rows, words, frames)
        evaluation_distances = {
            split: squared_distances(
                flatten_features(temporal_batch(validation[split], frames), mean, spread), bank
            )
            for split in splits
        }
        for scale in BANDWIDTH_SCALES:
            bandwidth = median * scale
            test_kernels = {split: np.exp(-matrix / bandwidth) for split, matrix in evaluation_distances.items()}
            for regularization in REGULARIZATION:
                dual = coefficients(distances, targets, bandwidth, regularization)
                krr = {split: np.einsum("ij,jk->ik", test_kernels[split], dual) for split in splits}
                standalone = {
                    split: changes(words, truth, old, krr[split].argmax(axis=1))
                    for split, (_, _, truth, old) in base.items()
                }
                for weight in RERANK_WEIGHTS:
                    metrics = {
                        split: changes(words, truth, old, rerank(hmm, krr[split], weight))
                        for split, (_, hmm, truth, old) in base.items()
                    }
                    runs.append({
                        "frames": frames, "bandwidth_scale": scale, "regularization": regularization,
                        "weight": weight, "standalone": standalone, "reranked": metrics,
                    })

    def selection_key(row):
        return (
            -row["reranked"]["valid-noisy"]["hits"],
            -row["reranked"]["valid-clean"]["hits"],
            row["weight"],
            row["frames"],
        )

    eligible = [
        row for row in runs
        if row["reranked"]["valid-noisy"]["hits"] > baselines["valid-noisy"]["top1"]
        and row["reranked"]["valid-clean"]["hits"] >= baselines["valid-clean"]["top1"] - 2
    ]
    best = min(eligible, key=selection_key) if eligible else None
    if best is not None:
        best = {**best, "words": words.tolist()}
    summary = {
        "baseline": baselines,
        "training": len(rows),
        "best": best,
        "diagnostic": {**min(runs, key=selection_key), "words": words.tolist()},
        "seconds": time.monotonic() - started,
        "runs": runs,
    }
    args.output.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({key: value for key, value in summary.items() if key != "runs"}, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    tuning = commands.add_parser("search")
    tuning.add_argument("--split", type=Path, default=Path("exp/word-hmm-split"))
    tuning.add_argument("--cache", type=Path, default=Path("exp"))
    tuning.add_argument("--output", type=Path, required=True)
    training = commands.add_parser("fit")
    training.add_argument("--train-scp", type=Path, required=True)
    training.add_argument("--configuration", type=Path, required=True)
    training.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "search":
        search(args)
    else:
        fit(args)


if __name__ == "__main__":
    main()
