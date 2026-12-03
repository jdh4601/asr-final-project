# 잡음·속도 증강 PNCC 음소 점수 결합

2026-12-03 · [잡음 증강](pncc-noise-augmentation.md) · [속도 증강](pncc-speed.md)

같은 화자 분리와 39차원 PNCC + Δ·ΔΔ + CMVN을 쓴 모델의 검증 점수를 재계산했다. 학습 840개에서 각각 잡음 음소는 원본에 ESC-50 fold 1을 섞은 840개를, 속도 음소는 원본에 0.9배·1.1배 변형 1,680개를 더해 학습했다. 깨끗한 PNCC 음소와 공통 단어 모델은 원본 840개로 학습했다. 잡음 검증 210개에는 기존 ESC-50 fold 2의 20 dB 음성을 재사용했다. 두 실험의 원본·잡음·속도 전처리 세부값은 위 기록에 있다.

후보 35개에 대한 발화당 프레임 정규화 Viterbi 점수를 모델별로 표준화했다. 전체 단어 모델의 가중치는 25%로 유지했다. 잡음 정답을 우선했고 같은 수에서는 깨끗한 검증을 비교했다.

| 원본 음소 / 잡음 음소 / 속도 음소 / 단어 가중치 | 깨끗한 / 210 | 잡음 / 210 |
| --- | ---: | ---: |
| 75 / 0 / 0 / 25 | 169 | 159 |
| 0 / 75 / 0 / 25 | 173 | 166 |
| 0 / 0 / 75 / 25 | 176 | 164 |
| 0 / 37.5 / 37.5 / 25 | 176 | 167 |
| **0 / 50 / 25 / 25** | **173** | **168** |
| 0 / 25 / 50 / 25 | 177 | 167 |
| 18.75 / 28.125 / 28.125 / 25 | 174 | 165 |

잡음 168개로 선정한 설정을 고정하고 전체 1,050개에서 앞선 실험으로 이미 학습한 세 최종 모델을 썼다. 추가 학습과 외부 데이터 추가는 없었다. 공개 테스트는 **414/525(78.86%)**였다. 원본 결합보다 6개 많으며, 원본 오답 20개를 맞히고 원본 정답 14개를 놓쳤다. 61개 발화의 예측이 바뀌었다. 독립 발화 ID 검산과 원본 `eval.py`가 일치했다.

| 공개 모델 | 크기(B) | SHA-256 |
| --- | ---: | --- |
| 잡음 음소 4혼합 | 2,166,991 | `2a40b566f94056f8f518b71a4b3450fc870882992b8ea02220a2297308b6e876` |
| 속도 음소 4혼합 | 2,168,076 | `b7942966084db622c8e14d60700ee0c58f05cca0baa97071bf2fa96126a1274e` |
| 원본 단어 1혼합 | 1,318,051 | `fe09e314f938cf4e2d47ce222fe643699b36a64e598ddca13597c3bee6d5aa2f` |
| 합계 | 5,653,118 | |

Python 3.9.6, NumPy 2.0.2, macOS arm64 환경에서 프로세스와 BLAS 계열 스레드를 각각 1개로 실행했다. 인식 2.25초, 특징 준비 포함 전체 3.16초였다. 정답 파일이 없는 격리 복사본의 전체 3.10초 재실행 결과는 525개 모두 바이트 단위로 일치했다. 결과 SHA-256은 `910c4e7acee1fa73853bfc0e15777558e2ec3270c18561c9e53d65d2f6c49533`이다.

`bjasr_sc/03gmm_hmm`에서 실행한다. OpenAI Codex가 기존 PNCC·HMM 점수 구현을 재사용해 `decode_pncc_phone_ensemble_sc.py`를 작성했다. 검증 점수, 모델과 코드 해시는 `exp/pncc-phone-ensemble`에, 공개 결과·채점·재현 요약은 `exp/pncc-phone-ensemble-public`에 있다.

```sh
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
for split in valid-clean valid-noisy; do
    /usr/bin/python3 -W error decode_pncc_phone_ensemble_sc.py validate "exp/pncc-phone-4/$split/scores.npz" "exp/pncc-augmentation-esc50-phone-4/$split/scores.npz" "exp/pncc-speed-augmented/phone-4/$split/scores.npz" "exp/pncc-word-1/$split/scores.npz"
done
/usr/bin/python3 -W error decode_pncc_phone_ensemble_sc.py decode --noise-phone-model exp/pncc-augmentation-esc50-full-phone-4/4mix.hmm --speed-phone-model exp/pncc-speed-full/phone-4/4mix.hmm --word-model exp/pncc-full-word-1/1mix.hmm --wav-scp ../data/label/test/wav.scp --mode noise-major --output exp/pncc-phone-ensemble-public
```
