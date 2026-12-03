"""Prepare PNCC training with one ESC-50 mixture or clean copy per utterance."""

# [AI 도움] OpenAI Codex로 기존 화자 분리, PNCC 및 ESC-50 혼합을 연결했다.
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from prepare_endpoint_sc import write_feature
from prepare_pncc_sc import PNCC, checked_feature
from prepare_word_hmm_sc import speaker, write_scp
from run_augmented_fusion_sc import recording_id
from run_noise_augmentation_sc import FEATURE_DIR, mix_at_snr, noise_clip, read_wave


SEED = 42
SNRS = (15, 20, 25)


def read_manifest(path):
    rows = []
    for line in path.read_text().splitlines():
        entry, frames, dims = line.rsplit(maxsplit=2)
        utt, name = entry.split(maxsplit=1)
        rows.append((utt, name, frames, dims))
    if not rows or len({row[0] for row in rows}) != len(rows):
        raise ValueError(f"Empty manifest or duplicate IDs: {path}")
    return rows


def speech_noise(utterance, size, waveform_bank, rng):
    candidates = [
        other for other in waveform_bank
        if speaker(other) != speaker(utterance) and other.split("/")[0] != utterance.split("/")[0]
    ]
    distractors = rng.choice(candidates, size=2, replace=False)
    noises = []
    shifts = []
    for other in distractors:
        waveform = waveform_bank[other]
        shifted = np.resize(waveform, size)
        offset = int(rng.integers(size))
        clip = np.roll(shifted, offset) - shifted.mean()
        rms = np.sqrt(np.mean(clip ** 2))
        if rms == 0:
            raise ValueError(f"Speech noise is silent: {other}")
        noises.append(clip / rms)
        shifts.append(offset)
    return sum(noises), "+".join(distractors), "+".join(map(str, shifts))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pncc-split", type=Path, default=Path("exp/pncc-split"))
    parser.add_argument("--source-split", type=Path, default=Path("exp/word-hmm-split/split.json"))
    parser.add_argument("--noise-root", type=Path, default=Path("exp/esc50-noise/pcm16"))
    parser.add_argument("--control", action="store_true", help="repeat the clean features")
    parser.add_argument("--babble", action="store_true", help="replace half of the ESC-50 copies with two training voices")
    parser.add_argument("--full", action="store_true", help="use all 1050 training utterances")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.control and args.babble:
        parser.error("--control and --babble are mutually exclusive")
    start = time.monotonic()

    train_scp = args.pncc_split / ("train-all.scp" if args.full else "train.scp")
    rows = read_manifest(train_scp)
    valid = {speaker(row[0]) for row in read_manifest(args.pncc_split / "valid-clean.scp")}
    training = {speaker(row[0]) for row in rows}
    if not args.full and training & valid:
        raise ValueError("Training and validation speakers overlap")
    split_sha256 = hashlib.sha256(args.source_split.read_bytes()).hexdigest()
    pncc_metadata = json.loads((args.pncc_split / "preparation.json").read_text())
    if pncc_metadata["source_split_sha256"] != split_sha256:
        raise ValueError("Validation noise metadata does not match the PNCC feature set")

    sources = {}
    source_hashes = {}
    if not args.control:
        paths = sorted(args.noise_root.glob("*.wav"))
        train_recordings = {recording_id(path, 1) for path in paths}
        metadata = json.loads(args.source_split.read_text())
        valid_recordings = {recording_id(name, 2) for name in metadata["noise_sha256"]}
        if len(paths) != 16 or len(train_recordings) != 16 or train_recordings & valid_recordings:
            raise ValueError("Expected 16 distinct fold 1 recordings disjoint from validation")
        sources = {path.name: read_wave(path) for path in paths}
        source_hashes = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}

    labels = dict(line.split(maxsplit=1) for line in Path("exp/data/train/text_int").read_text().splitlines())
    wavs = dict(line.split(maxsplit=1) for line in Path("../data/label/train/wav.scp").read_text().splitlines())
    waveform_bank = {utt: read_wave(FEATURE_DIR / wavs[utt]) for utt, *_ in rows} if args.babble else {}
    args.output.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(SEED)
    extractor = PNCC()
    augmented = []
    snr_counts = Counter()
    noise_counts = Counter()
    with (args.output / "augmentation.tsv").open("w", newline="") as handle:
        audit = csv.writer(handle, delimiter="\t")
        audit.writerow(("id", "original_id", "source", "start_sample", "snr_db"))
        for utt, path, frames, dims in rows:
            variant = utt + "__aug"
            if variant in labels:
                raise ValueError(f"Duplicate derived ID: {variant}")
            labels[variant] = labels[utt]
            if args.control:
                augmented.append((variant, path, frames, dims))
                audit.writerow((variant, utt, "clean-repeat", "", ""))
                continue
            clean = waveform_bank[utt] if args.babble else read_wave(FEATURE_DIR / wavs[utt])
            snr = int(rng.choice(SNRS))
            if args.babble and rng.random() < 0.5:
                noise, name, offset = speech_noise(utt, len(clean), waveform_bank, rng)
                noise_counts["speech"] += 1
            else:
                name = tuple(sources)[rng.integers(len(sources))]
                noise, offset = noise_clip(sources[name], len(clean), rng)
                noise_counts["esc50"] += 1
            waveform = mix_at_snr(clean, noise, snr)
            features = checked_feature(extractor, utt, waveform, (int(frames), int(dims)))
            augmented.append(write_feature(args.output, "train", variant, features))
            snr_counts[snr] += 1
            audit.writerow((variant, utt, name, offset, snr))

    expanded = rows + augmented
    features = args.output / "feats/train"
    features.mkdir(parents=True, exist_ok=True)
    write_scp(features / "feats.scp", expanded)
    (args.output / "text_int").write_text("".join(f"{utt} {labels[utt]}\n" for utt, *_ in expanded))
    summary = dict(
        seed=SEED,
        clean_repeat=args.control,
        babble=args.babble,
        source_split_sha256=split_sha256,
        clean=len(rows),
        copies=len(augmented),
        source_sha256=source_hashes,
        snr_counts=snr_counts,
        noise_counts=noise_counts,
        training_speakers=len(training),
        validation_speakers=len(valid),
        overlapping_speakers=len(training & valid),
        seconds=round(time.monotonic() - start, 3),
    )
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
