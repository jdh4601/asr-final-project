"""Prepare equivalent-size PNCC manifests for speed perturbation and clean repetition."""

# [AI 도움] OpenAI Codex로 속도 변형과 기존 PNCC·HMM 학습 목록을 연결했다.
import argparse
import json
from pathlib import Path
import shutil
import time

import numpy as np

from prepare_endpoint_sc import write_feature
from prepare_pncc_sc import PNCC
from prepare_word_hmm_sc import speaker, write_scp
from run_noise_augmentation_sc import FEATURE_DIR, read_wave


SPEED_RATES = (0.9, 1.1)


def speed_waveform(waveform, rate):
    """Change speaking rate and pitch with linear resampling."""
    if not len(waveform):
        raise ValueError("Empty waveform")
    if rate == 1:
        return waveform
    source_indices = np.arange(len(waveform))
    positions = np.arange(0, len(waveform) - 1, rate)
    return np.interp(positions, source_indices, waveform) if len(positions) else waveform.copy()


def manifest(path):
    rows = {}
    for line in path.read_text().splitlines():
        identification, frames, dims = line.rsplit(maxsplit=2)
        utt, features = identification.split(maxsplit=1)
        if utt in rows:
            raise ValueError(f"Duplicate ID in {path}: {utt}")
        rows[utt] = [str(Path(features).resolve()), frames, dims]
    return rows


def prepare(args):
    start = time.monotonic()
    training = manifest(args.split / ("train-all.scp" if args.full else "train.scp"))
    heldout = manifest(args.split / "valid-clean.scp")
    if not args.full and {speaker(utt) for utt in training} & {speaker(utt) for utt in heldout}:
        raise ValueError("Training and validation speakers overlap")
    labels = dict(line.split(maxsplit=1) for line in Path("exp/data/train/text_int").read_text().splitlines())
    wavs = dict(line.split(maxsplit=1) for line in
                (FEATURE_DIR / "../data/label/train/wav.scp").read_text().splitlines())
    if not training.keys() <= (labels.keys() & wavs.keys()):
        raise ValueError("Missing training labels or audio")

    data = args.output / "exp/data/train"
    data.mkdir(parents=True, exist_ok=False)
    shutil.copyfile("exp/data/train/phone_list", data / "phone_list")
    shutil.copyfile("sc35.dic", args.output / "sc35.dic")
    extractor = PNCC()
    rows = [[utt, *features] for utt, features in training.items()]
    label_rows = [[utt, labels[utt]] for utt in training]
    for utt, features in training.items():
        waveform = read_wave(FEATURE_DIR / wavs[utt]) if not args.control else None
        for rate in SPEED_RATES:
            new_id = f"{utt}_speed{round(rate * 100)}"
            if args.control:
                rows.append([new_id, *features])
            else:
                transformed = extractor.features(speed_waveform(waveform, rate))
                if not np.isfinite(transformed).all():
                    raise ValueError(f"Nonfinite PNCC features for {new_id}")
                if len(transformed) < 3 * len(labels[utt].split()):
                    raise ValueError(f"Too few frames for the phoneme sequence: {new_id}")
                rows.append(write_feature(args.output, "speed", new_id, transformed))
            label_rows.append([new_id, labels[utt]])

    write_scp(args.output / "train.scp", rows)
    write_scp(data / "text_int", label_rows)
    summary = {"base_utterances": len(training), "training_rows": len(rows),
               "control": args.control, "full": args.full, "speed_rates": SPEED_RATES,
               "seconds": time.monotonic() - start}
    (args.output / "preparation.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", type=Path, default=Path("exp/pncc-split"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--control", action="store_true", help="Repeat clean features for both added copies")
    parser.add_argument("--full", action="store_true", help="Use the complete 1,050-utterance training set")
    prepare(parser.parse_args())


if __name__ == "__main__":
    main()
