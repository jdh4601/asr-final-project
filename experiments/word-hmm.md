# 음소 HMM과 단어 단위 HMM의 비교

2026-12-03 · [80% 계획](target-80-plan.md) · 시작 커밋 `ad77b7e`

## 데이터와 설정

- macOS 26.7.3, Apple M4 Pro, Python 3.9.6, NumPy 2.0.2. 외부 패키지 설치 없이 각 실행을 한 번에 하나씩 처리했다. Python 프로세스 1개를 사용했고, BLAS 계열 스레드 제한을 1로 지정했다.
- 제공 학습 1,050개를 `_nohash_` 앞 화자 ID 기준으로 분리했다. 시드 42에서 학습 840개·617명과 검증 210개·169명이 나왔고, 화자 교집합은 비었다. 두 쪽에 35단어가 모두 있고 검증의 단어별 표본은 4~10개다.
- 동일한 검증 210개에 대해 깨끗한 음성과 20 dB 잡음을 섞은 음성을 만들었다. 잡음은 [ESC-50의 이 리비전](https://github.com/karolpiczak/ESC-50/tree/33c8ce9eb2cf0b1c2f8bcf322eb349b6be34dbb6) fold 2의 청소기·시계·키보드·비 소리를 각 2개 사용했다. 파일명순으로 원본 클립 ID가 서로 다른 앞 2개를 선택했다. 원 녹음을 FFmpeg 8.1로 16 kHz 모노 PCM16으로 변환했다. 이전 학습 증강은 fold 1이었다. 이번 학습에는 잡음 음원을 넣지 않았다.
- 검증 잡음 파일은 `2-101676-A-10.wav`, `2-104168-A-32.wav`, `2-106072-A-36.wav`, `2-106073-A-36.wav`, `2-109316-A-32.wav`, `2-117625-A-10.wav`, `2-119748-A-38.wav`, `2-127108-A-38.wav`다. [원본 라이선스·저자 표시](https://github.com/karolpiczak/ESC-50/blob/33c8ce9eb2cf0b1c2f8bcf322eb349b6be34dbb6/LICENSE)
- 음소 모델은 음소당 3상태·각 혼합 단계 10회, 단어 모델은 단어당 8상태·1혼합 10회다. 단어 모델은 각 발화를 균등 분할해 상태별 평균과 분산을 초기화했다. 두 모델 모두 같은 39차원 Δ·ΔΔ + CMVN을 썼다.
- 검산에서 기존 코드와 새 코드의 비터비 점수를 9개 발화의 35개 후보에서 비교했다. 35단어에서 1개씩 뽑은 학습 샘플로 한 회차를 계산해 전이 확률·평균·분산·혼합 가중치도 비교했다. 검사 허용 오차 내에서 일치했다.
- 신규 실행기와 배열 계산을 OpenAI Codex 도움으로 작성했다. 수업 HMM의 모델 포맷과 M-step, 팀의 특징 후처리와 잡음 혼합 로직을 재사용했다.

## 검증 결과와 설정 고정

| 840개로 학습한 검증 조건 | 깨끗한 음성 / 210 | 잡음 음성 / 210 | 모델 크기(B) | 학습(초) |
| --- | ---: | ---: | ---: | ---: |
| 음소 4혼합 | 155 | 150 | 2,167,362 | 13.83 |
| 음소 8혼합 | 155 | 149 | 4,293,311 | 추가 10.24 |
| 단어 1혼합 | 132 | 125 | 1,317,584 | 2.84 |
| 음소 4혼합 + 단어 1혼합, 75:25 | 161 | **157** | 3,484,946 | 개별 모델 참조 |
| 음소 8혼합 + 단어 1혼합, 50:50 | 159 | 153 | 개별 모델 합 | 개별 모델 참조 |
| 음소 4혼합 상위 3개 + DTW, 75:25 | 157 | 151 | 음소 모델 및 학습 템플릿 | 개별 모델 참조 |

음소 4혼합의 잡음 검증 top-3 포함률은 175/210이었다. DTW는 단어별 3개 대표 템플릿과 32프레임·폭 7의 시간 정렬을 사용했다. 점수 정규화 후 추가 모델/DTW 가중치 0·0.25·0.5·0.75·1을 검증했다. 잡음 검증 정답을 우선하고 깨끗한 검증을 보조 지표로 삼아 **음소 4혼합 + 단어 1혼합의 75:25**로 고정했다. 공개 테스트 정답으로 설정을 조정하지 않았다.

## 고정 설정 공개 테스트 결과

| 전체 1,050개로 학습한 모델 | 정답 / 525 | 정확도 | 실제 모델 크기(B) | 학습(초) |
| --- | ---: | ---: | ---: | ---: |
| 음소 4혼합 | 364 | 69.33% | 2,167,453 | 17.20 |
| 단어 1혼합 | 323 | 61.52% | 1,317,685 | 3.52 |
| 음소 4혼합 + 단어 1혼합, 75:25 | **382** | **72.76%** | **3,485,138** | 20.72 (합계) |

같은 실행의 음소 모델보다 18개 더 맞혔다. 음소 모델만 맞힌 발화는 7개, 결합 모델만 맞힌 발화는 25개다. 이번 음소 모델의 예측은 과거 365/525를 기록한 공통 기준 예측과 522개 일치했다. 결합 모델은 기존 전체 최고인 8혼합 378/525보다 4개 더 맞혔고, 80%까지는 38개가 남았다.

결합 모델로 525개의 WAV를 처리하는 데 특징 계산 1.29초와 디코딩 1.77초가 걸렸고 전체는 3.09초였다. 신규 모델 학습 시간이 포함되지 않는다. 원본 `eval.py`와 독립 검산에서 382/525가 일치했다. 제출 패키지 구성과 별개로, 코드·두 모델·발음 사전·음소 목록만 담은 별도 복사본에서 파일 목록을 교체하고 정답 파일 없이 525개 결과를 동일하게 재현했다.

## 재현 명령

기본 MFCC와 `exp/data/train/text_int` 및 `phone_list`를 준비한 뒤 `bjasr_sc/03gmm_hmm`에서 순서대로 실행한다. 위 검증 잡음 8개를 `exp/esc50-validation`에 지정된 형식으로 둔다.

```sh
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
set --
for noise_file in exp/esc50-validation/*.wav; do set -- "$@" --noise-wav "$noise_file"; done
/usr/bin/python3 prepare_word_hmm_sc.py --output exp/word-hmm-split "$@"
/usr/bin/python3 run_word_hmm_sc.py --unit phone --mixtures 4 --train-scp exp/word-hmm-split/train.scp --validation exp/word-hmm-split --output exp/word-hmm-phone-4
/usr/bin/python3 run_word_hmm_sc.py --unit word --states 8 --mixtures 1 --train-scp exp/word-hmm-split/train.scp --validation exp/word-hmm-split --output exp/word-hmm-word-1
/usr/bin/python3 run_word_hmm_sc.py --unit phone --mixtures 8 --model exp/word-hmm-phone-4/4mix.hmm --train-scp exp/word-hmm-split/train.scp --validation exp/word-hmm-split --output exp/word-hmm-phone-8
```

검증의 `valid-clean`과 `valid-noisy` 각각에서 아래 명령의 `$split`을 바꿔 실행한다. 8혼합 결합 비교에는 점수 입력의 `phone-4`와 출력의 `fusion-4`를 `phone-8`과 `fusion-8`로 바꾼다.

```sh
/usr/bin/python3 rerank_word_hmm_sc.py --phone-scores "exp/word-hmm-phone-4/$split/scores.npz" --word-scores "exp/word-hmm-word-1/$split/scores.npz" --features-scp "exp/word-hmm-split/$split.scp" --output "exp/word-hmm-fusion-4-$split"
/usr/bin/python3 rerank_word_hmm_sc.py --phone-scores "exp/word-hmm-phone-4/$split/scores.npz" --templates-scp exp/word-hmm-split/train.scp --features-scp "exp/word-hmm-split/$split.scp" --output "exp/word-hmm-dtw-4-$split"
```

```sh
/usr/bin/python3 run_word_hmm_sc.py --unit phone --mixtures 4 --train-scp exp/word-hmm-split/train-all.scp --output exp/word-hmm-full-phone-4
/usr/bin/python3 run_word_hmm_sc.py --unit word --states 8 --mixtures 1 --train-scp exp/word-hmm-split/train-all.scp --output exp/word-hmm-full-word-1
/usr/bin/python3 decode_word_hmm_fusion_sc.py --phone-model exp/word-hmm-full-phone-4/4mix.hmm --word-model exp/word-hmm-full-word-1/1mix.hmm --word-weight 0.25 --wav-scp ../data/label/test/wav.scp --output exp/word-hmm-public --components
```

실험 결과와 `evaluation.log`는 `exp/word-hmm-public`, 화자·잡음 해시 및 고정 분리 목록은 `exp/word-hmm-split`에 보존했다. 최종 후보의 모델 해시는 아래와 같다.

| 모델 | SHA-256 |
| --- | --- |
| 음소 4혼합 | `68aea269b89500c97c6a0322d95048bd54be9c2c9953c0c93ab7ae2d7fcdbaf3` |
| 단어 1혼합 | `fe519a2579a2cb76b57861fb1d872705919373a37d1b834db0d6e972350f3c6d` |
