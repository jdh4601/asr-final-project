"""Prepare conservative speech-boundary crops on the fixed validation split."""

# [AI 도움] OpenAI Codex로 로그 파워 기반 경계 검출과 동일 검증 음성 복원을 작성했다.
import argparse
from collections import Counter
import hashlib
import importlib
import json
from pathlib import Path
import sys
import time

import numpy as np

from feature_postprocess_sc import apply_steps
from prepare_word_hmm_sc import STEPS, speaker, write_scp
from run_feature_experiment_sc import read_feats_scp
from run_noise_augmentation_sc import FEATURE_DIR, mix_at_snr, read_wave
from run_word_hmm_sc import load_rows


MIN_FRAMES = 32
MARGIN = 8
DB_TO_LOG_POWER = np.log(10) / 10


def endpoint_slice(log_power):
    """Return an exclusive slice and the outcome of conservative boundary detection."""
    n = len(log_power)
    if not np.isfinite(log_power).all():
        raise ValueError("Non-finite log power")
    if n <= MIN_FRAMES:
        return slice(0, n), "short"

    window = np.lib.stride_tricks.sliding_window_view(np.pad(log_power, 2, mode="edge"), 5)
    envelope = np.median(window, axis=1)
    floor, peak = np.percentile(envelope, [20, 90])
    if peak - floor < 8 * DB_TO_LOG_POWER:
        return slice(0, n), "low_contrast"

    threshold = max(floor + 6 * DB_TO_LOG_POWER, peak - 20 * DB_TO_LOG_POWER)
    consecutive = np.lib.stride_tricks.sliding_window_view(envelope >= threshold, 3)
    speech = np.flatnonzero(consecutive.all(axis=1))
    if speech.size == 0:
        return slice(0, n), "no_sustained_speech"
    start = max(0, int(speech[0]) - MARGIN)
    stop = min(n, int(speech[-1]) + 3 + MARGIN)
    if stop - start < MIN_FRAMES:
        return slice(0, n), "insufficient_frames"
    return slice(start, stop), "full" if start == 0 and stop == n else "trimmed"


def endpoint_features(raw):
    interval, reason = endpoint_slice(raw[:, 0])
    return apply_steps(raw[interval], STEPS), interval, reason


def write_feature(output, split, utterance, feature):
    destination = output / "feats" / split / (utterance + ".bin")
    destination.parent.mkdir(parents=True, exist_ok=True)
    feature.tofile(destination)
    rows, dimensions = feature.shape
    return utterance, str(destination.resolve()), str(rows), str(dimensions)


def summarize(audit):
    before = np.array([row[1] for row in audit])
    after = np.array([row[3] - row[2] for row in audit])
    return {
        "utterances": len(audit),
        "trimmed": int(np.count_nonzero(after < before)),
        "mean_before": float(before.mean()),
        "mean_after": float(after.mean()),
        "min_before": int(before.min()),
        "min_after": int(after.min()),
        "removed_frames": int(np.sum(before - after)),
        "reasons": dict(Counter(row[4] for row in audit)),
    }


def restore_noisy_raw(noisy_rows, original_wav, metadata, noise_root):
    sys.path.insert(0, str(FEATURE_DIR))
    extractor = importlib.import_module("01_compute_mfcc_kr_sc").FeatureExtractor()
    np.random.seed(metadata["seed"])
    noises = {}
    for name, expected_sha in metadata["noise_sha256"].items():
        path = noise_root / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected_sha:
            raise ValueError(f"Noise checksum mismatch: {path}")
        noises[name] = read_wave(path)

    audit = metadata["noise_segments"]
    if [row[0] for row in noisy_rows] != [row[0] for row in audit]:
        raise ValueError("Noise audit and validation manifest have different ordering")
    for (utt, _, old_features), (_, name, offset) in zip(noisy_rows, audit):
        clean = read_wave(FEATURE_DIR / original_wav[utt])
        noise = noises[name]
        if len(noise) < len(clean):
            if offset != 0:
                raise ValueError(f"Invalid offset for repeated noise: {utt}")
            clip = np.resize(noise, len(clean))
        else:
            clip = noise[offset:offset + len(clean)]
        if len(clip) != len(clean):
            raise ValueError(f"Invalid noise segment for {utt}")
        raw = extractor.ComputeMFCC(mix_at_snr(clean, clip, metadata["snr_db"]))
        recreated = apply_steps(raw, STEPS)
        if recreated.shape != old_features.shape or not np.array_equal(recreated, old_features):
            raise ValueError(f"Validation features did not reproduce: {utt}")
        yield utt, raw


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", type=Path, default=Path("exp/word-hmm-split"))
    parser.add_argument("--noise-root", type=Path, default=Path("exp/esc50-validation"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    began = time.monotonic()

    source_splits = ("train-all", "train", "valid-clean")
    rows = {split: load_rows(args.split / f"{split}.scp") for split in source_splits}
    ids = {split: [row[0] for row in manifest] for split, manifest in rows.items()}
    noisy_rows = load_rows(args.split / "valid-noisy.scp")
    train_ids = set(ids["train"])
    valid_ids = set(ids["valid-clean"])
    if ({speaker(utt) for utt in train_ids} & {speaker(utt) for utt in valid_ids}
            or train_ids | valid_ids != set(ids["train-all"])
            or ids["valid-clean"] != [row[0] for row in noisy_rows]):
        raise ValueError("Original train and validation manifests do not match")
    original = {utt: (path, frames, dims) for utt, path, frames, dims in read_feats_scp("train")}
    if set(original) != set(ids["train-all"]):
        raise ValueError("Original MFCC manifest and train-all contain different utterances")

    args.output.mkdir(parents=True, exist_ok=False)
    converted = {}
    statistics = {}
    audit = []
    for utt, _, old_features in rows["train-all"]:
        path, frames, dims = original[utt]
        raw = np.fromfile(path, dtype=np.float32).reshape(frames, dims)
        if not np.array_equal(apply_steps(raw, STEPS), old_features):
            raise ValueError(f"Clean features did not reproduce: {utt}")
        feat, interval, reason = endpoint_features(raw)
        converted[utt] = write_feature(args.output, "train-all", utt, feat)
        audit.append((utt, len(raw), interval.start, interval.stop, reason))
    for split in source_splits:
        write_scp(args.output / f"{split}.scp", [converted[utt] for utt in ids[split]])
        allowed = set(ids[split])
        statistics[split] = summarize([line for line in audit if line[0] in allowed])

    metadata = json.loads((args.split / "split.json").read_text())
    original_wav = dict(line.split(maxsplit=1) for line in Path("../data/label/train/wav.scp").read_text().splitlines())
    noise_audit = []
    noisy_output = []
    for utt, raw in restore_noisy_raw(noisy_rows, original_wav, metadata, args.noise_root):
        feat, interval, reason = endpoint_features(raw)
        noisy_output.append(write_feature(args.output, "valid-noisy", utt, feat))
        noise_audit.append((utt, len(raw), interval.start, interval.stop, reason))
    write_scp(args.output / "valid-noisy.scp", noisy_output)
    statistics["valid-noisy"] = summarize(noise_audit)
    for name, entries in (("clean", audit), ("noisy", noise_audit)):
        (args.output / f"{name}-audit.tsv").write_text(
            "utterance\tbefore\tstart\tstop\treason\n"
            + "".join("\t".join(map(str, line)) + "\n" for line in entries)
        )
    report = {"preparation_seconds": time.monotonic() - began, "splits": statistics}
    (args.output / "preparation.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
