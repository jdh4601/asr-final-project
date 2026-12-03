# PNCC 음소 모델의 속도 변형 실험

2026-12-03 · [PNCC 기준 실험](pncc.md) · [Ko 외 속도 변형 논문](https://www.isca-archive.org/interspeech_2015/ko15_interspeech.html)

## 사전 설정

화자 분리 학습 840개, 깨끗한 검증 210개와 ESC-50 fold 2의 20dB 잡음 검증 210개를 사용한다. 원본마다 발화의 속도와 피치를 0.9배와 1.1배 바꾼 음성을 16kHz에서 NumPy 선형 보간으로 생성한다. 두 변형과 원본을 합친 2,520개를 학습하고, 같은 순서에서 원본 특징을 3번 사용하는 대조군에도 2,520개를 사용한다. 입력 신호의 길이는 속도 비율에 맞게 달라지며 새 WAV를 기록하지 않고 PNCC를 추출한다. 대조군과 증강군은 모두 39차원 PNCC, Δ·ΔΔ, CMVN, 음소당 3상태, 최대 4혼합, 혼합 단계별 10회 학습을 사용한다.

음소 점수에 기존 단어 모델 점수를 75:25로 결합한다. 해당 조합이 잡음 검증 161/210 이상, 깨끗한 검증 167/210 이상을 기록하면 동일 설정을 전체 학습 1,050개의 원본과 변형 2,100개에 적용할 수 있다. 기준 결합은 깨끗한 검증 169/210, 잡음 검증 159/210이다. 모델·가중치 선택은 검증 점수만 사용한다.

속도 변형에 추가 외부 음원을 쓰지 않는다. 잡음 검증은 기존 [ESC-50 fold 2 혼합에서 사용한 음원과 분할](word-hmm.md)을 재사용한다. arm64 macOS의 `/usr/bin/python3` 3.9.6 및 NumPy 2.0.2로 실행했다. 변형 및 기존 학습기 연결 코드인 `prepare_pncc_speed_sc.py`는 OpenAI Codex 도움으로 작성했다.

별도로 기존 PNCC 음소·단어 모델에 원본 50%, 0.9배 25%, 1.1배 25%의 고정 추론 가중치를 적용한다. 각 속도에서 음소·단어의 발화별 표준화 점수를 종전의 75:25로 합친 뒤 속도별 점수를 가중합한다. 학습 증강과 동일한 검증 기준을 적용한다.

속도 변형 학습을 통과한 조건에는 학습과 같은 변형을 추론에도 적용하는 보조 실험을 진행한다. 속도 변형 학습 후 원본 입력만 처리했을 때보다 잡음 검증을 2개 이상 개선하고 깨끗한 검증에서 2개 이내 감소한 경우에만 이 추가 추론을 공개 테스트 후보로 검토한다.

같은 2,520개 학습 특징으로 4혼합 속도 변형 모델을 8혼합으로 확장해 10회 추가 학습하는 용량 비교도 진행한다. 음소·단어 75:25 조합에서 4혼합보다 잡음 검증을 2개 이상 개선하고 깨끗한 검증에서 2개 이내 감소할 때만 전체 훈련을 진행한다.

## 검증 결과

| 학습 조건 | 행 수 | 음소 깨끗한 / 잡음 | 결합 깨끗한 / 잡음 | 음소 모델(B) | 특징 준비(초) | 학습(초) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 기존 PNCC 원본 | 840 | 165 / 153 | 169 / 159 | 2,167,362 | [기존 기록](pncc.md) | 13.68 |
| PNCC 원본 3회 반복 | 2,520 | 165 / 153 | 169 / 159 | 2,167,754 | 0.03 | 44.98 |
| PNCC 원본 + 두 속도 변형 | 2,520 | **168 / 162** | **176 / 164** | 2,168,477 | 3.02 | 45.75 |

속도 변형 학습은 깨끗한 검증에서 12개를 새로 맞히고 5개를 놓쳤고 잡음 검증에서는 8개를 새로 맞히고 3개를 놓쳤다. 두 검증의 음소 디코딩은 조건별 0.37–0.38초, 결합 재채점은 각각 0.04초였다. 대조군과 증강군 학습을 병렬로 실행했으며, 각 작업의 Python 프로세스와 BLAS 계열 스레드 제한은 1개였다. 학습 검증 기준을 통과해 속도 변형으로 전체 학습을 진행한다. 디코딩은 기존 `decode_pncc_fusion_sc.py`로 고정하며, 기존 전체 단어 모델과 75:25 비율을 사용한다.

기존 학습 모델에만 속도별 추론 가중합을 적용하면 깨끗한 검증 168/210과 잡음 검증 160/210이었다. 깨끗한 검증에서 2개를 새로 맞히고 3개를 놓쳤고, 잡음 검증에서는 2개를 새로 맞히고 1개를 놓쳤다. 두 모델 합계는 3,485,573바이트이며 깨끗한·잡음 검증 전체 처리 시간은 7.59초, 그중 특징 계산 2.06초와 인식 4.80초였다. 원본 속도만 사용한 분기의 169/159는 기존 기준과 일치했다. 잡음 검증 기준 161에 미달한 이 추가 추론은 공개 평가에 사용하지 않는다. `decode_pncc_speed_sc.py`와 `validate_pncc_speed_sc.py`는 OpenAI Codex 도움으로 작성했다.

속도 변형 학습 모델의 추론에도 같은 기법을 적용하면 깨끗한 검증은 172/210(1개 수정·5개 손실), 잡음 검증은 163/210(2개 수정·3개 손실)로 원본 입력만 사용한 176/164보다 낮았다. 모델 합계는 3,486,292바이트, 특징 계산은 1.99초, 인식은 4.73초, 전체 두 조건은 7.40초였다. 통과 조건에 미달했다.

8혼합 용량 비교의 음소 정확도는 깨끗한 169/210과 잡음 159/210, 75:25 결합은 174/210과 164/210이었다. 4혼합의 결합 176/164 대비 잡음 검증 개선이 없었다. 음소 모델은 4,294,892바이트, 추가 학습 34.21초, 두 검증 인식 각각 0.72초와 0.71초, 결합 재채점은 각각 0.04초였다. 8혼합 모델 SHA-256은 `9f6a963f1833c3674c5cbec494c414f5e789252cd1358832821b29fe2eee5e3d`다. 공개 테스트 진행 기준에 미달했다.

## 재현 명령

`bjasr_sc/03gmm_hmm`에서 기존 화자 분리, PNCC 특징, 기존 검증 학습 모델과 전체 PNCC 단어 모델을 준비한 뒤 실행한다.

```sh
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
speed_root="$PWD"
for mode in repeat augmented; do
  if [ "$mode" = repeat ]; then
    /usr/bin/python3 -W error prepare_pncc_speed_sc.py --control --output "exp/pncc-speed-$mode"
  else
    /usr/bin/python3 -W error prepare_pncc_speed_sc.py --output "exp/pncc-speed-$mode"
  fi
  (
    cd "exp/pncc-speed-$mode"
    /usr/bin/python3 -W error "$speed_root/run_word_hmm_sc.py" --unit phone --mixtures 4 \
      --train-scp train.scp --validation "$speed_root/exp/pncc-split" --output phone-4 > training.log
  )
  for split in valid-clean valid-noisy; do
    /usr/bin/python3 -W error rerank_word_hmm_sc.py \
      --phone-scores "exp/pncc-speed-$mode/phone-4/$split/scores.npz" \
      --word-scores "exp/pncc-word-1/$split/scores.npz" --features-scp "exp/pncc-split/$split.scp" \
      --weights .25 --output "exp/pncc-speed-$mode/fusion-$split"
  done
done
/usr/bin/python3 -W error validate_pncc_speed_sc.py --phone-model exp/pncc-phone-4/4mix.hmm \
  --word-model exp/pncc-word-1/1mix.hmm --output exp/pncc-speed-decode
/usr/bin/python3 -W error validate_pncc_speed_sc.py --phone-model exp/pncc-speed-augmented/phone-4/4mix.hmm \
  --word-model exp/pncc-word-1/1mix.hmm --output exp/pncc-speed-augmented-decode
(
  cd exp/pncc-speed-augmented
  /usr/bin/python3 -W error "$speed_root/run_word_hmm_sc.py" --unit phone --mixtures 8 --model phone-4/4mix.hmm \
    --train-scp train.scp --validation "$speed_root/exp/pncc-split" --output phone-8 > training-8.log
)
for split in valid-clean valid-noisy; do
  /usr/bin/python3 -W error rerank_word_hmm_sc.py \
    --phone-scores "exp/pncc-speed-augmented/phone-8/$split/scores.npz" \
    --word-scores "exp/pncc-word-1/$split/scores.npz" --features-scp "exp/pncc-split/$split.scp" \
    --weights .25 --output "exp/pncc-speed-augmented/fusion-8-$split"
done
/usr/bin/python3 -W error prepare_pncc_speed_sc.py --full --output exp/pncc-speed-full
(
  cd exp/pncc-speed-full
  /usr/bin/python3 -W error "$speed_root/run_word_hmm_sc.py" --unit phone --mixtures 4 \
    --train-scp train.scp --output phone-4 > training.log
)
```

검증 모델 및 점수는 `exp/pncc-speed-{repeat,augmented,decode}`에 저장했다. 원본 반복 4혼합 모델 SHA-256은 `8fe0d9943ac81ddd34f7408414011ca7753f1a568f50b67fcf99931cb135a38f`이며, 속도 변형 4혼합 검증 모델은 `f8a10d68ccd14f563da7db21d82fc2fa6df7f37e26034863ac881f85495e20f7`이다.

## 설정 고정과 공개 입력 재현

제공 원본 1,050개와 0.9배·1.1배 변형 2,100개를 합친 3,150개로 음소 모델을 학습했다. 특징 준비 3.87초, 학습 56.75초였다. 전체 단어 모델은 [기존 PNCC 실험](pncc.md)에서 학습한 모델을 사용했다. 정답을 읽기 전에 모델·디코더를 고정했다.

| 고정 파일 | 바이트 | SHA-256 |
| --- | ---: | --- |
| 속도 변형 음소 4혼합 | 2,168,076 | `b7942966084db622c8e14d60700ee0c58f05cca0baa97071bf2fa96126a1274e` |
| 기존 단어 1혼합 | 1,318,051 | `fe09e314f938cf4e2d47ce222fe643699b36a64e598ddca13597c3bee6d5aa2f` |
| 합계 | 3,486,127 | |
| 디코더 `decode_pncc_fusion_sc.py` | | `8d937a71e52ac8e17971b8fd8e5ecb58a08f830baa9fb7f4f8c789e436ad2932` |

```sh
/usr/bin/python3 -W error decode_pncc_fusion_sc.py \
  --phone-model exp/pncc-speed-full/phone-4/4mix.hmm --word-model exp/pncc-full-word-1/1mix.hmm \
  --wav-scp ../data/label/test/wav.scp --output exp/pncc-speed-public
```

공개 525개 WAV의 특징 계산 0.89초, 인식 2.04초, 전체 2.94초였다. 코드·발음 사전·음소 목록·모델과 같은 상대 경로의 WAV 입력 목록만 포함한 별도 실행 폴더에는 정답 파일이 없었다. 같은 WAV에 대한 두 번째 실행은 2.86초였으며 결과 파일을 바이트 단위로 재현했다. 결과 파일과 입력 목록의 발화 ID 525개가 순서까지 일치했고 중복은 0개였다. `exp/pncc-speed-public`에 `result.txt`, `summary.json`, `replay-summary.json`이 있다. 결과 파일 SHA-256은 `af57473ab67ffa966d83b502e57c3e5f6b12f69fd956397913759f86a32ded11`이다.

원본 `eval.py` 채점 결과는 **415/525(79.05%)**였다. 기존 PNCC 결합 408/525(77.71%)보다 7개(1.33%p) 더 맞혔고 80% 목표까지 5개다. 바뀐 예측은 55개였고, 기존 오답 17개가 정답으로 바뀌었으며 기존 정답 10개에서 오답이 나왔다.

## 에너지 기반 발화 길이 사전분포 실험 설정

발화의 에너지 중심 구간 길이가 단어에 따라 달라지는지 확인한다. 25ms 창과 10ms 이동의 평균 제곱 파워에서 발화 안의 하위 20% 분위값을 빼고 양수 구간의 제곱근을 누적한다. 누적 가중치 상의 10%–90% 시간차를 대표 길이로 사용한다. 화자 분리 학습 840개에서 단어별 로그 길이의 가우시안 분포를 추정하고, 분포 추정의 흔들림을 줄이려고 전체 분포에서 가져온 4개 가상 관측치를 더한다. 속도 변형 학습 HMM 결합의 점수에 길이 로그 우도(최고 후보 대비 하한 -4)를 0.025·0.05·0.1·0.2 중 하나의 가중치로 더한다. 잡음 검증 166/210 이상, 깨끗한 검증 174/210 이상을 동시에 만족할 때만 공개 평가 후보로 검토한다.

| 길이 점수 가중치 | 깨끗한 검증 / 210 | 잡음 검증 / 210 |
| ---: | ---: | ---: |
| 0 | 176 | 164 |
| 0.025 | 176 | 163 |
| 0.05 | 176 | 162 |
| 0.1 | 176 | 162 |
| 0.2 | 177 | 161 |

각 양수 가중치의 잡음 검증에서 기존 오답을 1개 새로 맞혔고 기존 정답은 각각 2·3·3·4개를 놓쳤다. 모델은 기존 PNCC 음소·단어 모델 3,486,292바이트와 길이 파라미터 2,191바이트다. 전체 추정 및 검증은 0.75초였다. 공개 테스트 진행 기준에 미달했다. OpenAI Codex 도움으로 작성한 `probe_pncc_duration_sc.py`가 기존 학습 WAV 및 검증 음원을 읽는다.

```sh
/usr/bin/python3 -W error probe_pncc_duration_sc.py \
  --phone exp/pncc-speed-augmented/phone-4 --word exp/pncc-word-1 --output exp/pncc-speed-duration
```

## 잠재 발화 속도 디코딩 설정

세 속도 1.0·0.9·1.1의 HMM 점수 평균 대신, 모델이 선호하는 속도를 발화마다 또는 후보 단어마다 고르는 방식을 비교한다. 한 발화의 원본 뷰의 점수 평균·표준편차를 각 모델의 세 속도에 공동 적용한다. 비교 방식은 공동 표준화 점수에서 찾은 최상위 속도 하나, 단어별 최고 속도 점수, 속도별로 따로 표준화한 점수의 1·2위 격차가 가장 큰 속도 하나, 속도별 점수에 softmax를 적용한 뒤 세 분포의 50:25:25 가중평균이다. 마지막에는 역온도 2와 4를 사용한다. 모든 처리에서 기존 속도 학습 음소 모델과 기존 단어 모델의 비율은 75:25다. 추가 추론이 잡음 검증 166/210 이상 및 깨끗한 검증 174/210 이상일 때 공개 평가 후보로 검토한다.

| 처리 | 깨끗한 검증 / 210 | 잡음 검증 / 210 |
| --- | ---: | ---: |
| 원본 속도 | 176 | 164 |
| 고정 50:25:25 점수 평균 | 172 | 163 |
| 공동 표준화 점수의 최고 후보 속도 | 173 | 158 |
| 공동 표준화 점수의 단어별 최대 | 173 | 158 |
| 속도별 정규화 점수의 최대 격차 | 171 | 162 |
| 속도별 Softmax 평균, 역온도 2 | 173 | 165 |
| 속도별 Softmax 평균, 역온도 4 | 175 | 164 |

공동 표준화 점수의 최고 후보 속도와 단어별 최대의 최상위 예측은 수학적으로 동일하다. 두 순서 모두 속도·단어의 동일한 점수 배열에서 최댓값을 고른다. 역온도 2는 잡음 검증에서 4개를 새로 맞히고 3개를 놓쳤으며, 깨끗한 검증에서 1개를 새로 맞히고 4개를 놓쳤다. 어느 조건도 공개 테스트 진행 기준을 충족하지 못했다. 모델 크기는 3,486,292바이트이고, 특징 추출과 인식은 깨끗한 검증 3.30초, 잡음 검증 3.26초였다. 검산과 출력까지 포함한 전체 실행은 7.26초였다. `probe_pncc_tempo_sc.py`는 OpenAI Codex 도움으로 작성했다.

```sh
/usr/bin/python3 -W error probe_pncc_tempo_sc.py \
  --phone-model exp/pncc-speed-augmented/phone-4/4mix.hmm \
  --word-model exp/pncc-word-1/1mix.hmm --output exp/pncc-speed-tempo
```
