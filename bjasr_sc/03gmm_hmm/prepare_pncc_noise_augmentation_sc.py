"""Add one noisy copy per training utterance with any noise files (e.g. TV-like speech noise)."""

# [AI 도움] Claude(Anthropic)로 작성. 기존 ESC-50 증강(prepare_pncc_augmentation_sc.py)과
# 같은 혼합 규칙(시드 42, 발화 전체 RMS 기준 SNR)을 쓰되, 잡음 파일·SNR·특징 종류를 고를 수 있게 했다.
import argparse
import json
from pathlib import Path

import numpy as np

from prepare_endpoint_sc import write_feature
from prepare_pncc_augmentation_sc import read_manifest
from prepare_pncc_sc import PNCC
from prepare_pncc_variants_sc import AuditoryVariants
from prepare_word_hmm_sc import write_scp
from run_noise_augmentation_sc import FEATURE_DIR, mix_at_snr, noise_clip, read_wave


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pncc-split", type=Path, required=True
    )  # 깨끗한 학습 특징 목록이 있는 폴더
    parser.add_argument(
        "--noise-wav", type=Path, nargs="+", required=True
    )  # 섞을 잡음 파일들
    parser.add_argument(
        "--snrs", type=int, nargs="+", default=[15, 20, 25]
    )  # 무작위로 고를 SNR(dB)
    parser.add_argument(
        "--variant", choices=("standard", "delta-four"), default="standard"
    )
    parser.add_argument("--full", action="store_true")  # 1,050개 전체로 학습할 때
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--labels", type=Path, default=Path("exp/data/train/text_int")
    )  # 음소 라벨 목록
    parser.add_argument(
        "--wav-scp", type=Path, default=Path("../data/label/train/wav.scp")
    )  # WAV 위치 목록
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    # 1) 깨끗한 학습 목록과 라벨, WAV 위치를 읽는다.
    rows = read_manifest(
        args.pncc_split / ("train-all.scp" if args.full else "train.scp")
    )
    labels = dict(
        line.split(maxsplit=1) for line in args.labels.read_text().splitlines()
    )
    wavs = dict(
        line.split(maxsplit=1) for line in args.wav_scp.read_text().splitlines()
    )
    noises = {path.name: read_wave(path) for path in sorted(args.noise_wav)}
    names = sorted(noises)

    # 2) 특징 추출기: 표준 PNCC(Δ 창 2) 또는 변형 PNCC(Δ 창 4)
    if args.variant == "standard":
        extract = PNCC().features
    else:
        variants = AuditoryVariants()
        extract = lambda waveform: variants.features_for(waveform, "delta-four")

    # 3) 발화마다 잡음 하나, SNR 하나를 무작위로 골라 섞고 특징을 저장한다.
    args.output.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(args.seed)
    augmented, audit = [], []
    for utt, path, frames, dims in rows:
        clean = read_wave(FEATURE_DIR / wavs[utt])
        snr = int(rng.choice(args.snrs))
        name = names[rng.integers(len(names))]
        noise, offset = noise_clip(noises[name], len(clean), rng)
        features = extract(mix_at_snr(clean, noise, snr))
        if (
            features.shape != (int(frames), int(dims))
            or not np.isfinite(features).all()
        ):
            raise ValueError(f"Feature shape or value problem: {utt}")
        variant_id = utt + "__aug"
        labels[variant_id] = labels[utt]
        augmented.append(write_feature(args.output, "train", variant_id, features))
        audit.append(f"{variant_id}\t{name}\t{offset}\t{snr}")

    # 4) 깨끗한 원본 + 잡음 복사본 목록, 라벨, 기록을 저장한다.
    expanded = rows + augmented
    (args.output / "feats/train").mkdir(parents=True, exist_ok=True)
    write_scp(args.output / "feats/train/feats.scp", expanded)
    (args.output / "text_int").write_text(
        "".join(f"{utt} {labels[utt]}\n" for utt, *_ in expanded)
    )
    (args.output / "augmentation.tsv").write_text(
        "id\tnoise\tstart\tsnr_db\n" + "\n".join(audit) + "\n"
    )
    counts = {
        snr: sum(line.endswith(f"\t{snr}") for line in audit) for snr in args.snrs
    }
    summary = {
        "clean": len(rows),
        "copies": len(augmented),
        "noise_files": names,
        "snr_counts": counts,
        "variant": args.variant,
        "seed": args.seed,
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(summary)


if __name__ == "__main__":
    main()
