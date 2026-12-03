# PNCC 음소 HMM의 ESC-50 잡음 증강

2026-12-03 · [기존 PNCC 기준](pncc.md) · [MFCC 증강 선행 실험](noise-augmented-fusion.md)

## 조건과 공개 평가 후보 선정

기존 화자 분리의 학습 840개·617명과 검증 210개·169명을 사용했다. 잡음 검증은 동일한 210개 발화에 기존 ESC-50 fold 2의 20 dB 소리를 섞은 것이다. 학습과 검증 화자 교집합은 비었다. 학습만 원본 840개, 원본에 같은 특징 행렬을 한 번씩 더한 1,680개, 원본에 ESC-50을 혼합한 음성의 특징을 한 번씩 더한 1,680개로 바꿨다. 39차원 PNCC + Δ·ΔΔ + CMVN, 음소당 3상태, 1→2→4혼합 단계별 10회 학습은 같았다.

학습 잡음 16개는 기존 ESC-50 fold 1 청소기·시계 초침·키보드·비 소리를 분류별 4개 사용했다. 이전 실험에서 FFmpeg 8.1로 변환한 16 kHz 모노 PCM16 파일을 재사용했다. fold 2 검증 소리와 원본 녹음 ID가 겹치지 않았고, 16개 파일 해시와 840개 발화의 잡음 파일·창 오프셋·SNR은 기존 MFCC 증강과 일치했다. 시드 42로 발화 전체 AC RMS 기준 SNR을 15 dB 299개, 20 dB 269개, 25 dB 272개로 배정했다. 최종 모델의 재학습에서도 같은 시드·혼합 규칙을 적용했다. [잡음 파일과 변환 명령](noise-augmentation.md) · [ESC-50 라이선스와 출처](https://github.com/karolpiczak/ESC-50/blob/33c8ce9eb2cf0b1c2f8bcf322eb349b6be34dbb6/LICENSE)

검증 전에 공개 테스트 후보의 기준을 깨끗한 검증 167/210 이상과 잡음 검증 161/210 이상으로 고정했다. 기준을 통과하는 증강 조합 중 잡음 정답 수를 우선했다. 점수는 프레임당 Viterbi 로그 점수를 후보 35개 안에서 발화별·모델별로 표준화해 결합했다. 표의 음소 교체 비율은 기존 PNCC 결합의 음소 지분 75% 중 증강 음소에 배분한 비율이다. 기존 단어 1혼합의 지분은 25%다.

## 검증 결과

| 설정 | 깨끗한 정답 / 210 | 잡음 정답 / 210 | 깨끗한·잡음 상위 3개 / 210 |
| --- | ---: | ---: | ---: |
| 원본 음소 | 165 | 153 | 187 / 186 |
| 원본 음소 + 단어 | 169 | 159 | 191 / 184 |
| 깨끗한 반복 음소 | 165 | 153 | 187 / 186 |
| 깨끗한 반복 음소 + 단어 | 169 | 159 | 191 / 184 |
| ESC-50 증강 음소 | 170 | 158 | 190 / 188 |
| 증강 음소 25% 교체 + 단어 | 167 | 162 | 191 / 185 |
| 증강 음소 50% 교체 + 단어 | 173 | 165 | 190 / 189 |
| 증강 음소 75% 교체 + 단어 | 171 | 164 | 189 / 190 |
| **증강 음소 100% 교체 + 단어** | **173** | **166** | **189 / 189** |

동일한 음성 반복 후 음소 단독과 결합 각각에서 검증 420개 예측이 모두 일치했다. 증강 음소로 교체한 결합은 기존 PNCC 결합 대비 깨끗한 검증에서 10개를 새로 맞히고 6개를 놓쳤으며, 잡음 검증에서 9개를 새로 맞히고 2개를 놓쳤다. 잡음 검증 순증 7개와 기존 두 모델 구조를 근거로 **증강 음소 75% + 기존 PNCC 단어 25%**를 고정했다. 제공 학습 1,050개 전체와 잡음 복사본 1,050개로 음소 모델만 다시 학습했다.

## 실행과 근거

Python 3.9.6, NumPy 2.0.2, macOS 26.7.3 arm64에서 실험별 Python 워커 1개와 BLAS 계열 스레드 제한 1을 사용했다. 두 재학습 조건은 별도 프로세스로 병렬 실행했다.

| 검증 학습 조건 | 음소 모델 크기(B) | 특징 준비(초) | 학습(초) | 검증 인식 깨끗한·잡음(초) |
| --- | ---: | ---: | ---: | ---: |
| 원본 840, 기존 실험 기록 | 2,167,758 | 기존 PNCC 특징 재사용 | 13.68 | 0.34 / 0.33 |
| 깨끗한 반복 1,680 | 2,168,069 | 0.014 | 30.12 | 0.37 / 0.37 |
| ESC-50 증강 1,680 | 2,167,582 | 1.490 | 29.65 | 0.37 / 0.36 |

재사용한 검증 단어 모델은 1,317,815바이트다. 각 후보가 쓰는 모델은 음소 단독일 때 위 표의 파일 하나, 결합일 때 해당 음소 모델과 단어 모델, 음소 부분 교체일 때 원본·증강 음소 모델과 단어 모델이다. 검증 점수 가중합과 검산은 두 검증셋을 합해 0.014초였다.

전체 재학습은 15 dB 352개, 20 dB 347개, 25 dB 351개를 섞었다. 준비 1.987초, 학습 37.96초였다. 음소 모델은 2,166,991바이트이며 SHA-256은 `2a40b566f94056f8f518b71a4b3450fc870882992b8ea02220a2297308b6e876`이다. 기존 단어 모델 1,318,051바이트를 합쳐 3,485,042바이트다.

## 공개 테스트

고정한 **증강 PNCC 음소 75% + 기존 PNCC 단어 25%**의 원본 `eval.py` 채점 결과는 **413/525(78.67%)**였다. 기존 PNCC 결합 408/525보다 5개(+0.95%p) 늘었다. 기존 오답 22개를 새로 맞혔고 기존 정답 17개를 놓쳤다. 인식 단어는 68개 발화에서 바뀌었다. 80%까지 7개가 남았다. WAV에서 특징 추출 0.888초, 인식 1.984초, 전체 2.891초였다.

코드·두 최종 모델·발음 사전·음소 목록을 별도 임시 디렉터리에 복사했다. 상대 경로는 같은 방식으로 유지하고 WAV 입력은 디렉터리 심볼릭 링크로 연결했다. 정답 파일이 없는 상태에서 아래 인식기로 2.894초 만에 525개 예측을 다시 생성했다. 발화 ID의 중복·누락은 0개였으며 최초 파일과 바이트 단위로 일치했다. 결과 파일 SHA-256은 `66486516ca731a214f509b7056058c163d4802cf1e64a11625175f2c3f236253`이다. `exp/pncc-augmentation-public`에 인식 결과, 실행 요약, 무라벨 재실행 요약을 남겼다.

## 재현 명령

`bjasr_sc/03gmm_hmm`에서 기존 PNCC 및 화자 분리 데이터를 [이전 명령](pncc.md#재현)으로 준비한 뒤 실행한다.

```sh
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
/usr/bin/python3 -W error prepare_pncc_augmentation_sc.py --control --output exp/pncc-augmentation-clean-repeat
/usr/bin/python3 -W error prepare_pncc_augmentation_sc.py --output exp/pncc-augmentation-esc50
/usr/bin/python3 -W error run_augmented_fusion_sc.py fit --prepared exp/pncc-augmentation-clean-repeat --validation exp/pncc-split --output exp/pncc-augmentation-clean-repeat-phone-4
/usr/bin/python3 -W error run_augmented_fusion_sc.py fit --prepared exp/pncc-augmentation-esc50 --validation exp/pncc-split --output exp/pncc-augmentation-esc50-phone-4
/usr/bin/python3 -W error compare_pncc_augmentation_sc.py --output exp/pncc-augmentation-comparison.json
/usr/bin/python3 -W error prepare_pncc_augmentation_sc.py --full --output exp/pncc-augmentation-esc50-full
/usr/bin/python3 -W error run_augmented_fusion_sc.py fit --prepared exp/pncc-augmentation-esc50-full --output exp/pncc-augmentation-esc50-full-phone-4
```

설정 고정 후 공개 인식 명령은 다음과 같다. 채점은 추론이 끝난 뒤 별도 작업 폴더에서 `eval.py`로 실행한다.

```sh
/usr/bin/python3 -W error decode_pncc_fusion_sc.py --phone-model exp/pncc-augmentation-esc50-full-phone-4/4mix.hmm --word-model exp/pncc-full-word-1/1mix.hmm --wav-scp ../data/label/test/wav.scp --output exp/pncc-augmentation-public
```

증강 셋별 `summary.json`과 `augmentation.tsv`에 크기, 준비 시간, 음원 해시, 발화별 혼합 위치와 SNR을 남겼다. 검증 음소 모델의 SHA-256은 원본 `264dd52e049e6528f81c890606ca8e3e28d78e3792c679d60a093bd7e445cb23`, 깨끗한 반복 `7aa3e20aa2053ddca4029beee8e97bc069d98cc2d82cc600398c3811aab7465c`, 증강 `ad7181b334cbbea7dcfe9c1b2157432aac603ae48a402a4bb8c47741aaad79d9`이다.

코드 출처는 OpenAI Codex가 작성한 준비기 `prepare_pncc_augmentation_sc.py`와 비교기 `compare_pncc_augmentation_sc.py`다. 기존 PNCC, 파형 혼합·추출, 단일 워커 HMM 학습기, 점수 표준화와 무라벨 인식기를 재사용했다. 이 실험의 외부 데이터는 위의 ESC-50 녹음이며, 잡음 혼합은 학습·검증에서 따로 수행했다.

## 잡음과 속도 증강을 같이 학습

원본 840개, ESC-50 혼합 840개, 0.9배와 1.1배 속도 변형 각각 840개를 병합해 하나의 음소 4혼합 HMM을 학습했다. 원본을 한 번 포함하고, 각 변형의 음소 라벨은 원래 실험에서 준비한 것을 사용했다. 잡음 및 속도 변형은 원본에서 각각 만들었다. PNCC 특징과 화자 분리는 앞 실험의 방식을 사용했다. OpenAI Codex 도움으로 작성한 `merge_pncc_augmentation_sc.py`에서 두 매니페스트의 깨끗한 음성, 변형 ID, 음소 라벨을 대조했다. [속도 증강 기록](pncc-speed.md)

비교 기준은 ESC-50 증강 음소와 기존 단어 모델의 75:25 결합이다. 기본 판정 기준을 최신 검증 수치에 적용해 깨끗한 검증 171/210 이상과 잡음 검증 168/210 이상을 전체 후보의 진출 조건으로 고정했다. 음소 모델만 바뀌는 75:25 결합과 기존 음소 점수 중 25%·50%·75%를 교체한 조합을 함께 비교한다.

```sh
/usr/bin/python3 -W error merge_pncc_augmentation_sc.py --noise exp/pncc-augmentation-esc50 --speed exp/pncc-speed-augmented --output exp/pncc-augmentation-noise-speed
/usr/bin/python3 -W error run_augmented_fusion_sc.py fit --prepared exp/pncc-augmentation-noise-speed --validation exp/pncc-split --output exp/pncc-augmentation-noise-speed-phone-4
/usr/bin/python3 -W error compare_pncc_augmentation_sc.py --base-phone exp/pncc-augmentation-esc50-phone-4 --noisy exp/pncc-augmentation-noise-speed-phone-4 --output exp/pncc-augmentation-noise-speed-comparison.json
```

| 혼합 학습 비교 | 깨끗한 정답 / 210 | 잡음 정답 / 210 | 깨끗한·잡음 상위 3개 / 210 |
| --- | ---: | ---: | ---: |
| ESC-50 음소 + 기존 단어 | 173 | 166 | 189 / 189 |
| 잡음·속도 음소 단독 | 171 | 162 | 188 / 186 |
| 잡음·속도 음소 25% 교체 + 단어 | 172 | 166 | 190 / 189 |
| 잡음·속도 음소 50% 교체 + 단어 | 173 | 165 | 190 / 190 |
| 잡음·속도 음소 75% 교체 + 단어 | 173 | 166 | 191 / 187 |
| 잡음·속도 음소 100% 교체 + 단어 | 172 | 167 | 192 / 188 |

음소 전체 교체 시 기존 ESC-50 결합이 놓친 잡음 검증 5개를 맞히고 기존 정답 4개를 놓쳤다. 잡음 검증 167/210으로 사전 기준에 미달해 공개 테스트를 실행하지 않았다. 준비한 특징의 병합 0.006초, 3,360개 학습 61.55초, 깨끗한·잡음 인식 0.38초·0.37초, 점수 비교 0.014초였다. 음소 모델은 2,167,958바이트이며 기존 단어 모델을 합하면 3,485,773바이트다. 검증 모델 SHA-256은 `c95ad7f8cbcb2e84beb3f35f2f27816d1eb79a297f4c864e2575fe2de2deea18`이다. 세 모델을 사용한 부분 교체 조건의 합계는 5,653,355바이트다.

## 혼합 잡음에 학습 음성 추가

기존 ESC-50 네 범주와 별개로 겹친 말소리에 대한 일반화를 확인했다. 공개 데이터의 생활 잡음에 해당 말소리가 포함되었는지는 확인하지 않았다. 원본 학습 840개에 증강 복사본을 발화당 하나씩 만들었다. 시드 42로 절반 확률에 기존 fold 1 환경음을 사용하고, 나머지는 같은 화자 분리의 학습 목록에서 목표 발화의 화자 및 단어와 모두 다른 발화 두 개를 뽑아 사용했다. 두 발화를 각각 무작위로 원형 이동하고 AC RMS를 맞춘 뒤 합했으며, 합친 잡음을 전체 발화 AC RMS 기준 15·20·25 dB 중 하나로 섞었다. 검증에 사용한 음성과 공개 데이터 모두 혼합 재료에 들어있지 않다. 같은 PNCC 음소 4혼합 모델과 검증, 기존 단어 지분 25%를 사용했다. 깨끗한 171/210 및 잡음 168/210 이상의 진출 기준은 이전 단계와 같았다.

```sh
/usr/bin/python3 -W error prepare_pncc_augmentation_sc.py --babble --output exp/pncc-augmentation-babble
/usr/bin/python3 -W error run_augmented_fusion_sc.py fit --prepared exp/pncc-augmentation-babble --validation exp/pncc-split --output exp/pncc-augmentation-babble-phone-4
/usr/bin/python3 -W error compare_pncc_augmentation_sc.py --base-phone exp/pncc-augmentation-esc50-phone-4 --noisy exp/pncc-augmentation-babble-phone-4 --output exp/pncc-augmentation-babble-comparison.json
```

| 학습 음성을 섞은 조건 | 깨끗한 정답 / 210 | 잡음 정답 / 210 | 깨끗한·잡음 상위 3개 / 210 |
| --- | ---: | ---: | ---: |
| ESC-50 음소 + 기존 단어 | 173 | 166 | 189 / 189 |
| 혼합 잡음 음소 단독 | 162 | 159 | 188 / 185 |
| 혼합 잡음 음소 25% 교체 + 단어 | 171 | 164 | 189 / 189 |
| 혼합 잡음 음소 50% 교체 + 단어 | 169 | 164 | 189 / 189 |
| 혼합 잡음 음소 75% 교체 + 단어 | 167 | 163 | 191 / 188 |
| 혼합 잡음 음소 100% 교체 + 단어 | 166 | 160 | 191 / 187 |

증강 복사본은 학습 말소리 혼합 412개와 ESC-50 혼합 428개였다. 전체 SNR 개수는 15 dB 272개, 20 dB 277개, 25 dB 291개였다. 별도 검산에서 발화별 혼합 재료 840개가 fold 1 환경음 또는 화자 분리의 학습 음성임을 확인했다. 기존 단어 모델과 결합한 잡음 검증은 160/210으로 6개 줄었다. 진출 기준을 충족한 조건이 없어 공개 테스트를 실행하지 않았다.

준비 2.716초, 학습 30.04초, 깨끗한·잡음 인식 각각 0.36초, 점수 결합 검산 0.013초였다. 음소 모델은 2,167,919바이트이고 SHA-256은 `26f90e7e00403c6f7a50b02c07da1593da36b1191a517a2e41275d987a859418`이다. 전체 교체 결합으로 총 3,485,734바이트, 부분 교체 결합으로 총 5,653,316바이트를 사용했다. 말소리 혼합은 Codex 도움으로 `prepare_pncc_augmentation_sc.py`에 추가했으며, 추가한 말소리의 출처는 제공 학습 음성이다.
