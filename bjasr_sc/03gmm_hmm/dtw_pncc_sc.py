"""Train an all-example PNCC DTW template bank and evaluate HMM score fusion."""

# [AI 도움] OpenAI Codex로 NumPy 배치 DTW와 템플릿 분류기를 작성했다.
import argparse
import json
from pathlib import Path
import time

import numpy as np

from decode_word_hmm_fusion_sc import load_decoder
from prepare_pncc_sc import PNCC
from prepare_word_hmm_sc import speaker
from rerank_kernel_sc import baseline_scores, changes, temporal_batch
from rerank_word_hmm_sc import standardize
from run_noise_augmentation_sc import FEATURE_DIR, read_wave
from run_word_hmm_sc import load_rows


FRAMES = 24
RADIUS = 6
DELTA_WEIGHT = 0.25
DTW_WEIGHT = 0.30


def temporal_vectors(rows, frames, delta_weight):
    grids = temporal_batch(rows, frames).astype(np.float32)
    grids[:, :, 13:] *= np.sqrt(delta_weight)
    return grids


def template_distances(query, bank, radius):
    """Compare a batch of queries to the full bank with a Sakoe-Chiba band."""
    count, frames, dims = query.shape
    distance = -2 * (np.einsum("id,jd->ij", query.reshape(-1, dims), bank.reshape(-1, dims)))
    distance = distance.reshape(count, frames, len(bank), frames).transpose(1, 3, 0, 2)
    distance += np.sum(query ** 2, axis=2).T[:, None, :, None]
    distance += np.sum(bank ** 2, axis=2).T[None, :, None, :]
    np.maximum(distance, 0, out=distance)
    previous = np.full((frames + 1, count, len(bank)), np.inf, np.float32)
    current = previous.copy()
    previous[0] = 0
    for i in range(1, frames + 1):
        start, end = max(1, i - radius), min(frames, i + radius)
        current[start - 1] = np.inf
        for j in range(start, end + 1):
            # Softly penalize extra alignment steps by weighting a diagonal twice.
            local = distance[i - 1, j - 1]
            current[j] = np.minimum(
                np.minimum(previous[j], current[j - 1]) + local,
                previous[j - 1] + 2 * local,
            )
        if end < frames:
            current[end + 1] = np.inf
        current, previous = previous, current
    return previous[frames] / (2 * frames)


def class_scores(distances, labels, words, neighbors):
    return -np.stack([
        np.partition(distances[:, labels == word], neighbors - 1, axis=1)[:, :neighbors].mean(axis=1)
        for word in words
    ], axis=1)


def batch_scores(query, bank, radius, labels, words, neighbors):
    scores = {k: [] for k in neighbors}
    for start in range(0, len(query), 12):
        distances = template_distances(query[start:start + 12], bank, radius)
        for k in neighbors:
            scores[k].append(class_scores(distances, labels, words, k))
    return {k: np.concatenate(rows) for k, rows in scores.items()}


def validation_baseline(root, split, rows):
    ids = [utt for utt, _, _ in rows]
    lengths = np.asarray([len(feature) for _, _, feature in rows])
    with np.load(root / "pncc-phone-4" / split / "scores.npz") as phone, np.load(
            root / "pncc-word-1" / split / "scores.npz") as word:
        words = phone["words"]
        for data in (phone, word):
            np.testing.assert_array_equal(data["utterances"], ids)
            np.testing.assert_array_equal(data["lengths"], lengths)
            np.testing.assert_array_equal(data["words"], words)
        return words, baseline_scores(phone["scores"], word["scores"], lengths)


def frozen_score(scores, templates, weight, top):
    candidates = np.argsort(-scores, axis=1, kind="stable")[:, :top]
    combined = (1 - weight) * scores + weight * standardize(templates)
    return candidates[
        np.arange(len(scores)), np.take_along_axis(combined, candidates, axis=1).argmax(axis=1)
    ]


def search(args):
    started = time.monotonic()
    split_dir = args.exp / "pncc-split"
    train = load_rows(split_dir / "train.scp")
    labels = np.asarray([utt.split("/", 1)[0] for utt, _, _ in train])
    splits = ("valid-clean", "valid-noisy")
    valid = {name: load_rows(split_dir / f"{name}.scp") for name in splits}
    train_speakers = {speaker(utt) for utt, _, _ in train}
    for rows in valid.values():
        if train_speakers & {speaker(utt) for utt, _, _ in rows}:
            raise ValueError("Training and validation speakers overlap")
    validation_ids = [[utt for utt, _, _ in valid[name]] for name in splits]
    np.testing.assert_array_equal(*validation_ids)
    evaluation = {}
    for name in splits:
        words, scores = validation_baseline(args.exp, name, valid[name])
        truth = np.asarray([utt.split("/", 1)[0] for utt, _, _ in valid[name]])
        evaluation[name] = (scores, truth, scores.argmax(axis=1))
    if set(words) != set(labels):
        raise ValueError("Vocabulary mismatch between training and validation scores")

    runs = []
    stage_seconds = []
    for frames, radius, delta_weight in ((FRAMES, RADIUS, DELTA_WEIGHT), (32, 8, 0.25), (24, 6, 1.0), (24, 10, 0.0)):
        stage = time.monotonic()
        bank = temporal_vectors(train, frames, delta_weight)
        scores = {
            name: batch_scores(
                temporal_vectors(valid[name], frames, delta_weight), bank, radius, labels, words, (1, 3, 7)
            ) for name in splits
        }
        for k in (1, 3, 7):
            for top in (3, 35):
                for weight in (0.15, 0.30, 0.50, 1.0):
                    metrics = {
                        name: changes(words, truth, old, frozen_score(hmm, scores[name][k], weight, top))
                        for name, (hmm, truth, old) in evaluation.items()
                    }
                    runs.append(dict(frames=frames, radius=radius, delta_weight=delta_weight,
                                     neighbors=k, weight=weight, top=top, metrics=metrics))
        stage_seconds.append(dict(frames=frames, radius=radius, delta_weight=delta_weight,
                                  seconds=round(time.monotonic() - stage, 3)))
    baseline = {name: int((words[old] == truth).sum()) for name, (_, truth, old) in evaluation.items()}
    ranked = sorted(runs, key=lambda item: (-item["metrics"]["valid-noisy"]["hits"],
                                          -item["metrics"]["valid-clean"]["hits"], item["weight"]))
    summary = {"training": len(train), "baseline": baseline, "best": ranked[0],
               "stage_seconds": stage_seconds, "seconds": time.monotonic() - started, "runs": ranked}
    args.output.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({key: value for key, value in summary.items() if key != "runs"}, indent=2))


def fit(args):
    started = time.monotonic()
    train = load_rows(args.train_scp)
    bank = temporal_vectors(train, FRAMES, DELTA_WEIGHT)
    labels = np.asarray([utt.split("/", 1)[0] for utt, _, _ in train])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, bank=bank, labels=labels)
    print(json.dumps({"training": len(train), "model_bytes": args.output.stat().st_size,
                      "seconds": time.monotonic() - started}))


def decode(args):
    started = time.monotonic()
    manifest = [line.split(maxsplit=1) for line in args.wav_scp.read_text().splitlines()]
    if not manifest or any(len(row) != 2 for row in manifest):
        raise ValueError("Expected a nonempty WAV manifest with ID and path")
    if len({utt for utt, _ in manifest}) != len(manifest):
        raise ValueError("Duplicate utterance IDs")
    with np.load(args.templates) as model:
        bank, labels = model["bank"], model["labels"]
    phone = load_decoder("phone", args.phone_model)
    word = load_decoder("word", args.word_model)
    if phone.words != word.words or set(phone.words) != set(labels):
        raise ValueError("Model vocabularies must match")
    if bank.shape != (len(labels), FRAMES, 39):
        raise ValueError("Template bank shape does not match the frozen configuration")
    args.output.mkdir(parents=True, exist_ok=False)
    extractor = PNCC()
    feature_start = time.monotonic()
    rows = [(utt, path, extractor.features(read_wave(FEATURE_DIR / path))) for utt, path in manifest]
    query = temporal_vectors(rows, FRAMES, DELTA_WEIGHT)
    feature_seconds = time.monotonic() - feature_start
    hmm_start = time.monotonic()
    required_frames = max(int(phone.ends.max()), int(word.ends.max())) + 1
    if any(len(features) < required_frames for _, _, features in rows):
        raise ValueError(f"Waveforms must have at least {required_frames} frames")
    lengths = np.asarray([len(features) for _, _, features in rows])
    hmm = baseline_scores(
        np.stack([phone.score(features) for _, _, features in rows]),
        np.stack([word.score(features) for _, _, features in rows]), lengths,
    )
    hmm_seconds = time.monotonic() - hmm_start
    dtw_start = time.monotonic()
    template = batch_scores(query, bank, RADIUS, labels, phone.words, (1,))[1]
    chosen = frozen_score(hmm, template, DTW_WEIGHT, len(phone.words))
    dtw_seconds = time.monotonic() - dtw_start
    result = "".join(f"{utt} {path}\nResult = {phone.words[index]}\n"
                     for (utt, path), index in zip(manifest, chosen))
    (args.output / "result.txt").write_text(result)
    models = {str(path): path.stat().st_size for path in (args.phone_model, args.word_model, args.templates)}
    summary = {"utterances": len(manifest), "frames": FRAMES, "radius": RADIUS,
               "delta_weight": DELTA_WEIGHT, "dtw_weight": DTW_WEIGHT, "models": models,
               "model_bytes": sum(models.values()), "feature_seconds": feature_seconds,
               "hmm_seconds": hmm_seconds, "dtw_seconds": dtw_seconds,
               "total_seconds": time.monotonic() - started}
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    validation = commands.add_parser("search")
    validation.add_argument("--exp", type=Path, default=Path("exp"))
    validation.add_argument("--output", type=Path, required=True)
    validation.set_defaults(run=search)
    training = commands.add_parser("fit")
    training.add_argument("--train-scp", type=Path, required=True)
    training.add_argument("--output", type=Path, required=True)
    training.set_defaults(run=fit)
    inference = commands.add_parser("decode")
    inference.add_argument("--phone-model", type=Path, required=True)
    inference.add_argument("--word-model", type=Path, required=True)
    inference.add_argument("--templates", type=Path, required=True)
    inference.add_argument("--wav-scp", type=Path, required=True)
    inference.add_argument("--output", type=Path, required=True)
    inference.set_defaults(run=decode)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
