"""Add extra Speech Commands v2 utterances to the training lists (PNCC standard and delta-four)."""

# [AI 도움] Claude(Anthropic)로 작성. 원본 데이터셋에서 고른 발화 중 검증 화자와 기존 학습 파일을
# 빼고, 표준 PNCC(Δ 창 2)와 변형 PNCC(Δ 창 4) 특징을 만들어 학습 목록에 덧붙인다.
# 원본 패키지 파일(wav.scp, text_int)은 바꾸지 않고, 합친 목록을 출력 폴더에 따로 저장한다.
import argparse
import json
import shutil
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

from prepare_endpoint_sc import write_feature
from prepare_pncc_sc import PNCC
from prepare_pncc_variants_sc import AuditoryVariants
from prepare_word_hmm_sc import speaker, write_scp
from run_noise_augmentation_sc import read_wave

STANDARD, VARIANTS = PNCC(), AuditoryVariants()


def first_column(path):
    return [line.split()[0] for line in Path(path).read_text().splitlines()]


def extract(job):
    # 발화 하나의 두 가지 특징을 계산해 저장한다.
    utt, wav, output = job
    waveform = read_wave(wav)
    standard = write_feature(output / "std", "train", utt, STANDARD.features(waveform))
    variant = write_feature(
        output / "d4", "train", utt, VARIANTS.features_for(waveform, "delta-four")
    )
    return standard, variant


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source", type=Path, required=True
    )  # 압축을 푼 Speech Commands 폴더
    parser.add_argument(
        "--pick", type=Path, required=True
    )  # 고른 파일 목록 (단어/파일명.wav)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    # 1) 검증 화자와 이미 있는 1,050개는 뺀다. 검증 점수를 믿을 수 있게 하기 위해서다.
    valid_speakers = {
        speaker(utt) for utt in first_column("exp/pncc-split/valid-clean.scp")
    }
    provided = set(first_column("../data/label/train/wav.scp"))
    jobs = []
    for line in args.pick.read_text().split():
        utt = line[: -len(".wav")]
        if utt in provided or speaker(utt) in valid_speakers:
            continue
        jobs.append((utt, (args.source / line).resolve(), args.output))
    args.output.mkdir(parents=True, exist_ok=False)
    with Pool() as pool:
        rows = pool.map(extract, jobs, chunksize=64)

    # 2) 기존 목록 + 추가 발화로 새 분할 폴더를 만든다 (검증 목록은 그대로).
    for name, base, index in (
        ("split-std", Path("exp/pncc-split"), 0),
        ("split-d4", Path("exp/pncc-feature-refinements/delta-four"), 1),
    ):
        folder = args.output / name
        folder.mkdir()
        for part in ("train", "train-all", "valid-clean", "valid-noisy"):
            lines = (base / f"{part}.scp").read_text().splitlines()
            if part.startswith("train"):
                lines += [" ".join(row[index]) for row in rows]
            (folder / f"{part}.scp").write_text("\n".join(lines) + "\n")
        shutil.copy("exp/pncc-split/preparation.json", folder / "preparation.json")

    # 3) 라벨(음소 번호열)과 WAV 위치를 합친 목록을 따로 저장한다.
    lexicon = {
        row.split()[0]: row.split()[1:]
        for row in Path("sc35.dic").read_text().splitlines()
    }
    phones = dict(
        row.split()
        for row in Path("exp/data/train/phone_list").read_text().splitlines()
    )
    labels = Path("exp/data/train/text_int").read_text()
    wavs = Path("../data/label/train/wav.scp").read_text()
    for utt, wav, _ in jobs:
        ids = ["0"] + [phones[p] for p in lexicon[utt.split("/")[0]]] + ["0"]
        labels += f"{utt} {' '.join(ids)}\n"
        wavs += f"{utt} {wav}\n"
    (args.output / "text_int").write_text(labels)
    (args.output / "wav.scp").write_text(wavs)
    per_word = Counter(utt.split("/")[0] for utt, _, _ in jobs)
    summary = {
        "extra": len(jobs),
        "min_per_word": min(per_word.values()),
        "max_per_word": max(per_word.values()),
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(summary)


if __name__ == "__main__":
    main()
