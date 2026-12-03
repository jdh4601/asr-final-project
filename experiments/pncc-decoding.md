# PNCC 전향 점수와 경계 묵음 경로 비교

2026-12-03 · [PNCC 기준](pncc.md)

화자가 겹치지 않게 나눈 840개로 이미 학습한 PNCC 음소 4혼합 및 단어 1혼합 HMM을 사용했다. 깨끗한 검증과 잡음 검증은 각각 같은 210개다. 잡음은 기존 ESC-50 fold 2의 20 dB 조건이다. 모델과 39차원 특징을 그대로 사용했으며 신규 학습이나 증강은 없다. 모든 조건에서 프레임 수로 나눈 모델별 로그 점수를 발화 안에서 표준화하고 음소·단어 점수를 75:25로 합했다.

| 디코딩 | 깨끗한 / 210 | 잡음 / 210 | 인식(초), 깨끗한 / 잡음 | 전체(초), 깨끗한 / 잡음 |
| --- | ---: | ---: | ---: | ---: |
| Viterbi | 169 | 159 | 0.507 / 0.508 | 0.528 / 0.530 |
| Forward | 169 | 159 | 0.728 / 0.735 | 0.748 / 0.755 |
| Viterbi와 Forward 로그 점수 평균 | 169 | 159 | 1.216 / 1.234 | 1.235 / 1.255 |
| 양 끝 묵음을 각각 한 상태로 단축 | 165 | 158 | 0.517 / 0.514 | 0.541 / 0.536 |
| 시작·끝의 각 묵음 3상태 구간을 생략 가능하게 함 | 169 | 159 | 0.660 / 0.672 | 0.683 / 0.695 |

Forward는 자기·전진 전이의 최적 경로 점수 대신 `logaddexp`로 모든 정렬 경로의 확률을 더한다. 가장 짧은 검산 단위로 실제 검증 음성 한 개를 골라 기존 단일 경로배열 `forward_backward`의 단어별 전향 점수 70개와 비교했다. 절대 오차 허용치 `1e-10`에서 일치했고, 각 Forward 점수는 Viterbi 점수 이상이었다. 세 전향 관련 조건에서 검증의 정답 발화 집합이 모두 같았다.

한 상태 묵음 경로는 시작 묵음의 첫 상태와 끝 묵음의 마지막 상태를 사용했다. 생략 가능 경로에서는 유지·생략을 독립적으로 조합한 4개 경로 중 Viterbi 점수가 가장 높은 것을 택했다. 단어 HMM의 경로는 그대로 두었다. 두 모델의 실제 파일 크기 합계는 3,485,573바이트다. 어느 변경도 검증 정답 수를 높이지 않아 공개 채점은 하지 않았다.

`bjasr_sc/03gmm_hmm`에서 `/usr/bin/python3` 3.9.6과 NumPy 2.0.2, 한 프로세스 및 BLAS 계열 스레드 제한 1로 실행했다. 로컬 결과와 시간은 `exp/pncc-forward-study`, `exp/pncc-pause-study`에 있다.

```sh
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
for split in valid-clean valid-noisy; do
    for mode in viterbi forward blend; do
        /usr/bin/python3 -W error decode_pncc_forward_sc.py --phone-model exp/pncc-phone-4/4mix.hmm --word-model exp/pncc-word-1/1mix.hmm --features-scp "exp/pncc-split/$split.scp" --mode "$mode" --output "exp/pncc-forward-study/$split-$mode"
    done
    for mode in short optional; do
        /usr/bin/python3 -W error decode_pncc_pause_sc.py --phone-model exp/pncc-phone-4/4mix.hmm --word-model exp/pncc-word-1/1mix.hmm --features-scp "exp/pncc-split/$split.scp" --mode "$mode" --output "exp/pncc-pause-study/$split-$mode"
    done
done
```

OpenAI Codex 도움으로 새 디코더 두 개를 추가하고 수업 HMM 모델 및 기존 PNCC 구현을 재사용했다. [Rabiner의 HMM 튜토리얼 §III-A, III-B](https://www.cs.cmu.edu/~durand/03-711/Readings/Rabiner89.pdf)
