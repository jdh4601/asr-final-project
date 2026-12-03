"""Prepare clean features and fixed, speaker-disjoint validation views."""

# [AI 도움] OpenAI Codex로 화자 단위 분리와 고정 잡음 검증 데이터를 구성했다.
import argparse
from collections import Counter
import hashlib
import importlib
import json
from pathlib import Path
import sys
import time

import numpy as np

import run_feature_experiment_sc as experiment
from feature_postprocess_sc import apply_steps
from run_noise_augmentation_sc import FEATURE_DIR, mix_at_snr, noise_clip, read_wave

STEPS = ("delta2", "cmvn")


def speaker(utterance):
    stem = Path(utterance).name
    person, marker, _ = stem.partition("_nohash_")
    if not person or not marker:
        raise ValueError(f"No Speech Commands speaker ID: {utterance}")
    return person


def split_speakers(ids, seed):
    target = round(len(ids) * 0.2)
    rng = np.random.default_rng(seed)
    groups = {}
    totals = Counter()
    for utt in ids:
        word = utt.split("/")[0]
        groups.setdefault(speaker(utt), []).append(utt)
        totals[word] += 1
    group_ids = sorted(groups)
    best = None
    for _ in range(500):
        shuffled = rng.permutation(group_ids)
        sizes = np.cumsum([len(groups[person]) for person in shuffled])
        count = int(np.argmin(abs(sizes - target))) + 1
        selected = set(shuffled[:count])
        val_ids = [utt for person in selected for utt in groups[person]]
        counts = Counter(utt.split("/")[0] for utt in val_ids)
        if min(counts[word] for word in totals) < 3 or any(totals[word] - counts[word] < 15 for word in totals):
            continue
        score = (abs(len(val_ids) - target), sum((counts[word] - 0.2 * totals[word]) ** 2 for word in totals))
        if best is None or score < best[0]:
            best = score, selected
    if best is None:
        raise ValueError("Could not cover all words in both speaker groups")
    return best[1]


def write_scp(path, rows):
    path.write_text("".join(" ".join(row) + "\n" for row in rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--noise-wav", type=Path, action="append", required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    source = Path("../data/label/train/wav.scp")
    wavs = dict(line.split(maxsplit=1) for line in source.read_text().splitlines())
    start = time.monotonic()
    args.output.mkdir(parents=True, exist_ok=False)
    clean = experiment.process_split("train", STEPS, args.output)
    if len(clean) != len(wavs) or {row[0] for row in clean} != wavs.keys():
        raise ValueError("WAV and MFCC manifests must cover the same utterances")
    heldout = split_speakers(list(wavs), args.seed)
    train = [row for row in clean if speaker(row[0]) not in heldout]
    valid = [row for row in clean if speaker(row[0]) in heldout]
    train_speakers = {speaker(row[0]) for row in train}
    assert train_speakers.isdisjoint(heldout)
    for name, rows in (("train-all", clean), ("train", train), ("valid-clean", valid)):
        write_scp(args.output / (name + ".scp"), rows)

    rng = np.random.default_rng(args.seed)
    np.random.seed(args.seed)
    sys.path.insert(0, str(FEATURE_DIR))
    extractor = importlib.import_module("01_compute_mfcc_kr_sc").FeatureExtractor()
    sources = [(path, read_wave(path)) for path in sorted(args.noise_wav)]
    noisy = []
    audit = []
    for utt, _, frames, dims in valid:
        path, noise = sources[int(rng.integers(len(sources)))]
        waveform = read_wave(FEATURE_DIR / wavs[utt])
        clip, offset = noise_clip(noise, len(waveform), rng)
        features = apply_steps(extractor.ComputeMFCC(mix_at_snr(waveform, clip, 20)), STEPS)
        assert features.shape == (int(frames), int(dims)) and np.isfinite(features).all()
        destination = args.output / "feats" / "valid-noisy" / (utt + ".bin")
        destination.parent.mkdir(parents=True, exist_ok=True)
        features.tofile(destination)
        noisy.append([utt, str(destination.resolve()), frames, dims])
        audit.append([utt, path.name, offset])
    write_scp(args.output / "valid-noisy.scp", noisy)
    report = {
        "seed": args.seed,
        "snr_db": 20,
        "train": len(train),
        "validation": len(valid),
        "train_speakers": len(train_speakers),
        "validation_speakers": len(heldout),
        "train_per_word": dict(Counter(row[0].split("/")[0] for row in train)),
        "validation_per_word": dict(Counter(row[0].split("/")[0] for row in valid)),
        "validation_speaker_ids": sorted(heldout),
        "noise_sha256": {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path, _ in sources},
        "noise_segments": audit,
        "preparation_seconds": round(time.monotonic() - start, 2),
    }
    (args.output / "split.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"{len(train)} train / {len(valid)} validation, {len(train_speakers)} / {len(heldout)} speakers")


if __name__ == "__main__":
    main()
