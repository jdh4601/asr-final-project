"""Fit a phonetic-state LDA projection on training PNCC features."""

# [AI 도움] OpenAI Codex로 훈련 발화의 강제 정렬과 정규화된 LDA 계산을 추가했다.
# Reference: https://kaldi-asr.org/doc/transform.html
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from decode_word_hmm_fusion_sc import load_decoder
from prepare_endpoint_sc import write_feature
from prepare_word_hmm_sc import speaker, write_scp
from run_word_hmm_sc import load_rows
from word_hmm_math_sc import states_for


CONTEXT = 4
STATIC_DIMENSIONS = 13
OUTPUT_DIMENSIONS = 39
SHRINKAGE = 0.01
PHONE_STATES = 3


def splice(features):
    static = features[:, :STATIC_DIMENSIONS]
    padded = np.pad(static, ((CONTEXT, CONTEXT), (0, 0)), mode="edge")
    return np.concatenate(
        [padded[offset:offset + len(static)] for offset in range(2 * CONTEXT + 1)],
        axis=1,
    )


def align(bank, features, label):
    """Return the flat phone-state index assigned to each frame."""
    states = states_for(label, PHONE_STATES)
    if len(features) < len(states):
        raise ValueError("Training utterance cannot reach the final phone state")
    emission = bank.emissions(features)[:, states]
    transitions = bank.transitions[states]
    previous = np.full(len(states), -np.inf)
    previous[0] = emission[0, 0]
    advance = np.zeros(emission.shape, dtype=bool)
    for frame in range(1, len(emission)):
        current = previous + transitions[:, 0]
        from_left = previous[:-1] + transitions[:-1, 1]
        advance[frame, 1:] = from_left > current[1:]
        current[1:] = np.maximum(current[1:], from_left)
        previous = current + emission[frame]
    state = len(states) - 1
    alignment = np.empty(len(emission), dtype=int)
    for frame in range(len(emission) - 1, -1, -1):
        alignment[frame] = states[state]
        state -= int(advance[frame, state])
    if state != 0 or not np.isfinite(previous[-1]):
        raise ValueError("Invalid forced alignment")
    return alignment


def fit_projection(training, bank, labels):
    frames = np.concatenate([splice(features) for _, _, features in training])
    states = np.concatenate([align(bank, features, labels[utt]) for utt, _, features in training])
    center = frames.mean(axis=0)
    frames -= center
    counts = np.bincount(states)
    sums = np.zeros((len(counts), frames.shape[1]))
    np.add.at(sums, states, frames)
    scaled_sums = sums[counts > 0] / np.sqrt(counts[counts > 0])[:, None]
    between = np.einsum("ni,nj->ij", scaled_sums, scaled_sums) / len(frames)
    within = np.einsum("ni,nj->ij", frames, frames) / len(frames) - between
    diagonal = np.trace(within) / len(within)
    within = (1 - SHRINKAGE) * within + SHRINKAGE * diagonal * np.eye(len(within))
    eigenvalues, eigenvectors = np.linalg.eigh(within)
    if eigenvalues[0] <= 0 or np.count_nonzero(counts) <= OUTPUT_DIMENSIONS:
        raise ValueError("Insufficient within-state variation or occupied states")
    whitening = eigenvectors / np.sqrt(eigenvalues)
    projected_between = np.einsum("ij,ik->jk", whitening, between)
    _, directions = np.linalg.eigh(np.einsum("ji,ik->jk", projected_between, whitening))
    projection = np.einsum("ij,jk->ik", whitening, directions[:, -OUTPUT_DIMENSIONS:][:, ::-1])
    return center, projection


def project(features, center, projection):
    transformed = np.einsum("ni,ij->nj", splice(features) - center, projection)
    if not np.isfinite(transformed).all():
        raise ValueError("Non-finite PNCC LDA features")
    return transformed.astype(np.float32)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", type=Path, default=Path("exp/pncc-split"))
    parser.add_argument("--phone-model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--full", action="store_true", help="Fit on all 1,050 training utterances")
    args = parser.parse_args()

    start = time.monotonic()
    splits = ["train-all"] if args.full else ["train", "valid-clean", "valid-noisy"]
    rows = {name: load_rows(args.split / (name + ".scp")) for name in splits}
    if not args.full:
        training_speakers = {speaker(utt) for utt, _, _ in rows["train"]}
        for name in splits[1:]:
            if training_speakers & {speaker(utt) for utt, _, _ in rows[name]}:
                raise ValueError(f"Speaker overlap in {name}")
    labels = {
        fields[0]: [int(value) for value in fields[1:]]
        for line in Path("exp/data/train/text_int").read_text().splitlines()
        if (fields := line.split())
    }
    bank = load_decoder("phone", args.phone_model).bank
    center, projection = fit_projection(rows[splits[0]], bank, labels)
    fit_seconds = time.monotonic() - start
    args.output.mkdir(parents=True, exist_ok=False)
    np.savez(args.output / "projection.npz", center=center, projection=projection)
    for name in splits:
        paths = [
            write_feature(args.output, name, utt, project(features, center, projection))
            for utt, _, features in rows[name]
        ]
        write_scp(args.output / (name + ".scp"), paths)
    summary = {
        "frame_context": CONTEXT,
        "dimensions": OUTPUT_DIMENSIONS,
        "shrinkage": SHRINKAGE,
        "alignment_model_sha256": hashlib.sha256(args.phone_model.read_bytes()).hexdigest(),
        "utterances": {name: len(rows[name]) for name in splits},
        "fit_seconds": fit_seconds,
        "total_seconds": time.monotonic() - start,
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(summary)


if __name__ == "__main__":
    main()
