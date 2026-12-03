# PNCC·MFCC 음소 점수 결합

2026-12-03 · [PNCC 기준](pncc.md) · [MFCC 모델 출처](word-hmm.md)

## 설정과 결과

35개 후보의 Viterbi 로그 점수를 발화의 프레임 수로 나누고, 같은 발화 안에서 모델별로 평균 0과 표준편차 1이 되도록 표준화했다. PNCC 음소 4혼합 37.5%, PNCC 단어 1혼합 12.5%, MFCC 음소 4혼합 50%로 가중합했다. MFCC는 기존 추출기의 디더링 시드 0을 재사용했다. 두 특징 모두 39차원 Δ·ΔΔ + CMVN이다. 공개 정답 파일을 열기 전에 가중치와 기존 전체 학습 모델 3개를 고정했다.

| 조합 | 깨끗한 검증 / 210 | 잡음 검증 / 210 | 공개 테스트 / 525 |
| --- | ---: | ---: | ---: |
| PNCC 음소·단어 75:25 | 169 | 159 | 408 (77.71%) |
| PNCC 결합 50% + MFCC 음소 50% | 175 | 164 | 400 (76.19%) |
| PNCC 결합 50% + MFCC 음소·단어 결합 50% | 173 | 163 | 미실행 |

검증은 840개로 학습한 모델의 저장 점수를 재계산했다. 깨끗한 검증에서 10개를 새로 맞히고 4개를 놓쳤고, 잡음 검증에서는 8개를 새로 맞히고 3개를 놓쳤다. 잡음 검증의 ESC-50 fold 2와 20 dB 혼합은 기존 [화자 분리 검증](word-hmm.md)을 그대로 사용했다. 공개 추론 모델은 제공 학습 1,050개로 학습한 저장 모델을 사용했다. 이번 실행의 추가 학습, 외부 데이터 추가, 신규 증강은 0건이다.

공개 테스트에서는 기존 오답 중 19개를 맞혔고 기존 정답 중 27개를 놓쳤다. 예측이 바뀐 발화는 70개였으며 정답은 8개(1.52%p) 줄었다. 원본 `eval.py`와 발화 ID별 독립 계산은 모두 400/525였다. 제출 후보는 공개 408/525(77.71%)의 PNCC 음소·단어 결합을 유지한다.

## 모델 크기와 실행 시간

| 모델 | 바이트 | SHA-256 |
| --- | ---: | --- |
| PNCC 음소 | 2,167,714 | `c37d4d063ecac418c4789c6f126fb7fd88711fd1be2a1d1247f9614b1a8ddc33` |
| PNCC 단어 | 1,318,051 | `fe09e314f938cf4e2d47ce222fe643699b36a64e598ddca13597c3bee6d5aa2f` |
| MFCC 음소 | 2,167,453 | `68aea269b89500c97c6a0322d95048bd54be9c2c9953c0c93ab7ae2d7fcdbaf3` |
| 합계 | 5,653,218 | |

arm64 macOS, `/usr/bin/python3` 3.9.6, NumPy 2.0.2, Python 워커 1개와 BLAS 계열 스레드 제한 1로 실행했다. 특징 추출 2.09초, 인식 2.93초, 전체 5.06초였다. 기존 PNCC 결합의 기록은 전체 2.53초, 모델 3,485,765바이트다.

## 실행과 재현

`bjasr_sc/03gmm_hmm`에서 실행한다. 고정한 디코더 파일 SHA-256은 `9d4a6b13db526c7e181a5d19979b6b333cf13c46feb1c24b54520016db3ff480`이다. OpenAI Codex 도움으로 기존 특징 추출기, HMM 디코더, 점수 표준화를 연결했다.

```sh
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
/usr/bin/python3 -W error decode_pncc_mfcc_fusion_sc.py \
  --pncc-phone-model exp/pncc-full-phone-4/4mix.hmm \
  --pncc-word-model exp/pncc-full-word-1/1mix.hmm \
  --mfcc-phone-model exp/word-hmm-full-phone-4/4mix.hmm \
  --wav-scp ../data/label/test/wav.scp --output exp/pncc-mfcc-public
```

정답 파일이 없는 별도 복사본에 같은 스크립트와 의존 스크립트(간접 의존성 `prepare_endpoint_sc.py` 포함), `sc35.dic`, `exp/data/train/phone_list`, 세 모델을 복사했다. 위 명령에 복사한 모델의 경로, 절대 WAV 경로를 담은 목록, 새 출력 경로를 주어 실행했다. 4.97초 만에 발화 ID와 예측 525쌍을 같은 순서로 재현했으며 누락과 중복은 0개였다. 첫 행의 WAV 경로 표기가 달라 비교는 발화 ID와 인식 단어로 했다. 두 실행이 끝난 뒤 별도 채점 폴더의 `exp/data/test/result.txt`에 최초 결과를 복사해 원본 `/usr/bin/python3 -W error eval.py`를 실행했다.

로컬 근거는 `bjasr_sc/03gmm_hmm/exp/pncc-mfcc-public/{result.txt,evaluation.log,summary.json,replay-summary.json,paired-decision.json}`에 있다. 최초 결과 파일 SHA-256은 `f43f9f16d0d185f55fe8b82b41a13c7318f7b4f9c3d5177dc899f970c2ddae52`다.
