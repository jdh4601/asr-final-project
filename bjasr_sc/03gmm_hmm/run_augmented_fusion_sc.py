"""Prepare and fit a noise-augmented phone model on the fixed speaker split."""

# [AI 도움] OpenAI Codex로 기존 증강 코드와 단일 워커 HMM 학습기를
# 화자 분리 매니페스트에 연결했다.
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import run_feature_experiment_sc as baseline
from prepare_word_hmm_sc import STEPS, speaker
from run_noise_augmentation_sc import prepare_train

SCRIPT_DIR = Path(__file__).resolve().parent


def read_scp(path):
    rows = [row.split() for row in path.read_text().splitlines()]
    ids = {row[0] for row in rows}
    if not rows or len(ids) != len(rows):
        raise ValueError(f"Empty manifest or duplicate utterance IDs: {path}")
    return rows, ids


def recording_id(filename, fold):
    parts = Path(filename).stem.split("-")
    if len(parts) != 4 or parts[0] != str(fold):
        raise ValueError(f"Expected ESC-50 fold {fold}: {filename}")
    return parts[1]


def prepare(args):
    start = time.monotonic()
    train_file = args.split / ("train-all.scp" if args.full else "train.scp")
    clean, clean_ids = read_scp(train_file)
    _, validation_ids = read_scp(args.split / "valid-clean.scp")
    _, noisy_ids = read_scp(args.split / "valid-noisy.scp")
    split_info = json.loads((args.split / "split.json").read_text())
    clean_speakers = {speaker(utt) for utt in clean_ids}
    heldout_speakers = {speaker(utt) for utt in validation_ids}
    if validation_ids != noisy_ids or (not args.full and not clean_speakers.isdisjoint(heldout_speakers)):
        raise ValueError("Validation views or training speaker split do not match")

    args.noise_wav = sorted(args.noise_wav)
    train_recordings = {recording_id(path, 1) for path in args.noise_wav}
    valid_recordings = {recording_id(name, 2) for name in split_info["noise_sha256"]}
    if len(args.noise_wav) != 16 or len(train_recordings) != 16 or train_recordings & valid_recordings:
        raise ValueError("Expected 16 distinct fold-1 recordings disjoint from validation noise")

    source = baseline.LABEL_DIR / "text_int"
    original_labels = dict(row.split(maxsplit=1) for row in source.read_text().splitlines())
    args.output.mkdir(parents=True, exist_ok=False)
    args.labels = args.output / "source_text_int"
    args.labels.write_text("".join(f"{utt} {original_labels[utt]}\n" for utt, *_ in clean))
    args.control = False
    args.snr = (15, 20, 25)
    label_path = args.output / "text_int"
    expanded = prepare_train(clean, STEPS, args.output, args, label_path)
    ids = {row[0] for row in expanded}
    labels = dict(row.split(maxsplit=1) for row in label_path.read_text().splitlines())
    expected_ids = clean_ids | {utt + "__aug" for utt in clean_ids}
    if len(expanded) != 2 * len(clean) or ids != expected_ids or ids != labels.keys():
        raise ValueError("Augmented features and phone labels do not match")
    if any(labels[utt] != labels[utt + "__aug"] for utt in clean_ids):
        raise ValueError("The noise copy changed the original phone sequence")
    result = {
        "clean": len(clean),
        "augmented": len(expanded) - len(clean),
        "training_speakers": len(clean_speakers),
        "validation_speakers": len(heldout_speakers),
        "overlapping_speakers": len(clean_speakers & heldout_speakers),
        "training_recording_ids": sorted(train_recordings),
        "validation_recording_ids": sorted(valid_recordings),
        "split_sha256": hashlib.sha256((args.split / "split.json").read_bytes()).hexdigest(),
        "preparation_seconds": round(time.monotonic() - start, 2),
    }
    (args.output / "prepared.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


def fit(args):
    source = args.prepared.resolve()
    # Give the existing trainer a private working directory with explicit labels.
    # The checkpoint and feature paths are absolute across the directory change.
    with tempfile.TemporaryDirectory(prefix="asr-augmented-phone-") as temp:
        overlay = Path(temp)
        labels = overlay / "exp/data/train"
        labels.mkdir(parents=True)
        (labels / "text_int").symlink_to(source / "text_int")
        (labels / "phone_list").symlink_to(baseline.LABEL_DIR.resolve() / "phone_list")
        (overlay / "sc35.dic").symlink_to(baseline.LEXICON.resolve())
        cmd = [
            sys.executable, "-u", str(SCRIPT_DIR / "run_word_hmm_sc.py"),
            "--unit", "phone", "--mixtures", "4", "--train-scp",
            str(source / "feats/train/feats.scp"), "--output", str(args.output.resolve()),
        ]
        if args.validation:
            cmd.extend(("--validation", str(args.validation.resolve())))
        subprocess.run(cmd, cwd=overlay, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare")
    prep.add_argument("--split", type=Path, required=True)
    prep.add_argument("--noise-wav", type=Path, action="append", required=True)
    prep.add_argument("--seed", type=int, default=42)
    prep.add_argument("--full", action="store_true")
    prep.add_argument("--output", type=Path, required=True)
    train = commands.add_parser("fit")
    train.add_argument("--prepared", type=Path, required=True)
    train.add_argument("--validation", type=Path)
    train.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args)
    else:
        fit(args)


if __name__ == "__main__":
    main()
