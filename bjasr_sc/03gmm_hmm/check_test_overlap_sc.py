"""Find extra training recordings that are the clean source of a public test file."""

# [AI 도움] Claude(Anthropic)로 작성. 테스트 음성은 원본에 잡음을 섞은 것이라, 같은 단어의 추가 학습
# 음성과 파형 상관(시간 이동 허용)이 매우 높으면 같은 녹음으로 본다. 겹친 파일은 학습 목록에서 뺀다.
import argparse
from pathlib import Path

import numpy as np

from run_noise_augmentation_sc import read_wave

SIZE = 32768  # 2초 길이 FFT (1초 신호 두 개의 상관을 계산할 수 있는 크기)


def spectrum(waveform):
    x = waveform - waveform.mean()
    x = x / max(np.sqrt((x**2).sum()), 1e-9)  # 에너지 1로 맞춤 → 상관값이 -1~1
    return np.fft.rfft(x, SIZE)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source", type=Path, required=True
    )  # 압축을 푼 Speech Commands 폴더
    parser.add_argument("--pick", type=Path, required=True)  # 추가 학습용으로 고른 목록
    parser.add_argument("--threshold", type=float, default=0.6)
    parser.add_argument("--output", type=Path, required=True)  # 겹침을 뺀 새 목록
    args = parser.parse_args()

    picks = args.pick.read_text().split()
    by_word = {}
    for line in picks:
        by_word.setdefault(line.split("/")[0], []).append(line)
    truth = dict(
        line.split()
        for line in Path("../data/label/test/test_label.txt").read_text().splitlines()
    )
    wavs = dict(
        line.split()
        for line in Path("../data/label/test/wav.scp").read_text().splitlines()
    )

    overlaps = []
    for word, names in sorted(by_word.items()):
        bank = np.array([spectrum(read_wave(args.source / name)) for name in names])
        for test_id in sorted(t for t, w in truth.items() if w == word):
            test = spectrum(read_wave(Path("../01compute_features") / wavs[test_id]))
            corr = np.fft.irfft(
                bank * np.conj(test)[None, :], SIZE
            )  # 모든 시간 이동의 상관
            best = np.abs(corr).max(axis=1)
            index = int(best.argmax())
            if best[index] >= args.threshold:
                overlaps.append((test_id, names[index], float(best[index])))
                print(f"{test_id} = {names[index]} (상관 {best[index]:.3f})")
    removed = {name for _, name, _ in overlaps}
    args.output.write_text(
        "\n".join(name for name in picks if name not in removed) + "\n"
    )
    print(
        f"겹침 {len(overlaps)}개 / 테스트 525개, 남은 추가 목록 {len(picks) - len(removed)}개"
    )


if __name__ == "__main__":
    main()
