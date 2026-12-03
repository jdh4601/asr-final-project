"""Join clean, noise-augmented, and speed-perturbed PNCC manifests."""

# [AI 도움] OpenAI Codex로 증강 경로를 병합하고 발화 및 음소 라벨을 검산했다.
import argparse
import hashlib
import json
from pathlib import Path
import time

from prepare_pncc_augmentation_sc import read_manifest
from prepare_word_hmm_sc import write_scp


def read_labels(path):
    rows = [line.split(maxsplit=1) for line in path.read_text().splitlines()]
    labels = dict(rows)
    if len(labels) != len(rows):
        raise ValueError(f"Duplicate label IDs: {path}")
    return labels


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--noise", type=Path, required=True)
    parser.add_argument("--speed", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    start = time.monotonic()
    noise_scp = args.noise / "feats/train/feats.scp"
    speed_scp = args.speed / "train.scp"
    noise = read_manifest(noise_scp)
    speed = read_manifest(speed_scp)
    noise_labels = read_labels(args.noise / "text_int")
    speed_labels = read_labels(args.speed / "exp/data/train/text_int")
    clean_count = len(noise) // 2
    if len(noise) != 2 * clean_count or len(speed) != 3 * clean_count:
        raise ValueError("Expected one noise and two speed variants per clean utterance")
    if noise[:clean_count] != speed[:clean_count]:
        raise ValueError("Noise and speed datasets have different clean manifests")
    clean_ids = {row[0] for row in noise[:clean_count]}
    if (
        {row[0] for row in noise[clean_count:]} != {utt + "__aug" for utt in clean_ids}
        or {row[0] for row in speed[clean_count:]} != {
            utt + suffix for utt in clean_ids for suffix in ("_speed90", "_speed110")
        }
    ):
        raise ValueError("Missing or unexpected augmentation IDs")
    if any(noise_labels[utt] != speed_labels[utt] for utt in clean_ids):
        raise ValueError("Clean phoneme labels differ between datasets")
    labels = noise_labels | speed_labels
    rows = noise + speed[clean_count:]
    ids = {utt for utt, *_ in rows}
    if len(ids) != len(rows) or not ids <= labels.keys():
        raise ValueError("Duplicate utterances or missing phoneme labels in merged data")
    features = args.output / "feats/train"
    features.mkdir(parents=True, exist_ok=False)
    write_scp(features / "feats.scp", rows)
    (args.output / "text_int").write_text("".join(f"{utt} {labels[utt]}\n" for utt, *_ in rows))
    summary = {
        "clean": clean_count,
        "noise": clean_count,
        "speed": 2 * clean_count,
        "source_manifests": {
            str(path): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (noise_scp, speed_scp)
        },
        "seconds": round(time.monotonic() - start, 3),
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(summary)


if __name__ == "__main__":
    main()
