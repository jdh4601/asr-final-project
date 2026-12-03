# PNCC 전체 템플릿 DTW와 HMM 결합

2026-12-03 · [PNCC 기준](pncc.md) · [이전 3개 대표 템플릿과 MFCC 커널 비교](word-hmm.md) · [커널 릿지 재채점](kernel-reranking.md)

## 데이터와 조건

840개 깨끗한 학습 발화와 화자 분리 검증 210개에 저장된 PNCC+Δ·ΔΔ+CMVN 특징을 재사용했다. 깨끗한 검증과 기존 ESC-50 fold 2의 20 dB 잡음 검증이 같은 발화 집합인지 확인했다. 새 음원·증강·패키지를 사용하지 않았다. 실행은 Apple Silicon, Python 3.9.6, NumPy 2.0.2, 워커와 BLAS 계열 제한 각각 1이다.

PNCC 특징을 같은 프레임 수로 보간하고 각 질의·템플릿 프레임의 제곱 유클리드 거리를 구했다. 대각선 비용을 2배로 두고 Sakoe–Chiba 대역 안에서 DTW 최소 비용을 계산한 뒤 경로 가중치 합인 프레임 수의 두 배로 나눴다. 단어별로 최단거리 템플릿 1·3·7개의 평균 거리 부호를 뒤집어 점수로 썼다. 35개 후보에서 표준화한 DTW 점수를 기존 PNCC 75:25 결합과 다시 가중합했다. OpenAI Codex 도움으로 배치 DTW를 추가하고 기존 HMM 디코더와 리샘플링·표준화 함수를 재사용했다.

## 검증과 공개 결과

| 조건 | 깨끗한 / 210 | 잡음 / 210 | 공개 / 525 |
| --- | ---: | ---: | ---: |
| PNCC HMM 결합 기준 | 169 | 159 | 408 (77.71%) |
| 24프레임·대역 ±6·Δ 계열 0.25·1최근접·DTW 30%·전체 후보 | 167 | 164 | **410 (78.10%)** |
| 같은 설정, DTW 15% | 171 | 163 | 미실행 |
| 24프레임·대역 ±6·Δ 계열 1.0·3최근접·DTW 15%·전체 후보 | 175 | 162 | 미실행 |
| DTW 단독 잡음 최고: 32프레임·대역 ±8·Δ 계열 0.25·3최근접 | 141 | 132 | 미실행 |

4가지 DTW 특징/대역 조건에 템플릿 개수 3종, 상위 3개/전체 후보, DTW 가중치 15·30·50·100%를 조합해 96개를 검증했다. 전체 설정과 점수는 `exp/pncc-dtw-validation.json`의 `runs`에 남겼다. 잡음 점수, 깨끗한 점수, 낮은 DTW 가중치 순으로 정렬해 24프레임·DTW 30% 결합 설정을 선정했다. 이 설정은 기준 모델의 잡음 검증 오답 11개를 정답으로 바꾸고 정답 6개를 놓쳤다. 같은 조건의 깨끗한 검증에서는 각각 8개와 10개였다.

공개 채점 전에 고정한 설정으로 제공 학습 전체 1,050개를 템플릿으로 저장했다. 공개 테스트는 410/525로 기준보다 2개(+0.38%p) 늘었다. 82개 예측이 바뀌었고 기준 오답 29개를 정답으로 바꿨으며 정답 27개를 놓쳤다. 피처 계산을 포함해 4.60초(특징 0.83초, HMM 1.94초, DTW 1.80초)가 걸렸다. 정답 파일이 없는 별도 복사본에서 같은 코드와 모델로 4.65초 만에 발화 ID와 예측 단어 525쌍을 순서까지 재현했다. WAV 목록에 절대 경로를 사용해 결과 파일의 경로 문자열은 달라졌다. 배치 DTW는 140쌍을 독립 스칼라 구현과 비교해 상대오차 1e-6 안에서 일치했다. 최초 프로브의 행렬곱에서 런타임 경고가 발생해 점수 산출 전에 중단했고, 거리 공식은 그대로 두고 내적 구현을 기존 코드와 같은 `np.einsum`으로 바꿔 해결했다.

| 모델 | 크기(B) | SHA-256 |
| --- | ---: | --- |
| 기존 PNCC 음소 | 2,167,714 | `c37d4d063ecac418c4789c6f126fb7fd88711fd1be2a1d1247f9614b1a8ddc33` |
| 기존 PNCC 단어 | 1,318,051 | `fe09e314f938cf4e2d47ce222fe643699b36a64e598ddca13597c3bee6d5aa2f` |
| 전체 DTW 템플릿 | 3,662,316 | `00dfbab61fd69f0896b23c616fce68bf5edaa75f57ab721d062d14d1a0f8e6b2` |
| 합계 | 7,148,081 | |

## 재현 명령

기존 [PNCC 실험](pncc.md)의 특징과 모델을 준비한 뒤 `bjasr_sc/03gmm_hmm`에서 실행한다. 검증 탐색 5.95초, 학습 템플릿 저장 0.15초다.

```sh
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
/usr/bin/python3 -W error dtw_pncc_sc.py search --output exp/pncc-dtw-validation.json
/usr/bin/python3 -W error dtw_pncc_sc.py fit --train-scp exp/pncc-split/train-all.scp --output exp/pncc-dtw-model/templates.npz
/usr/bin/python3 -W error dtw_pncc_sc.py decode --phone-model exp/pncc-full-phone-4/4mix.hmm --word-model exp/pncc-full-word-1/1mix.hmm --templates exp/pncc-dtw-model/templates.npz --wav-scp ../data/label/test/wav.scp --output exp/pncc-dtw-public
```

고정 실행 코드 SHA-256은 `d43a8803c08cde83c7181e7559a5a6b1faf769c041bf670d5390978a82316947`이다. 출력 명령에는 공개 정답 인수가 없다. 최초 공개 결과 `exp/pncc-dtw-public/result.txt`의 SHA-256은 `5100ee1bba3f9e6137e91e4116a742d1dbf4375d273d16d1180c458ef26f86c8`이다. 실행·재현 시간은 같은 디렉터리의 `summary.json` 및 `replay-summary.json`에 있다.

## 음소·상태 방출 분포로 템플릿 표현 바꾸기

PNCC 프레임의 39차원 특징을 직접 비교하는 조건과 달리, 기존 음소 HMM을 통과해 나온 상태별 로그 방출 밀도 벡터를 비교했다. 프레임마다 최대를 빼고 온도로 나눈 뒤 softmax를 취한다. 각 값을 제곱근 변환해 거리의 영향을 특정 음소·상태에 집중시키지 않는다. 여기서 posterior는 동일 상태 사전을 가정해 방출 밀도를 정규화한 값이다. Viterbi 경로나 상태 점유율을 사용하지 않는다. 음소 수준 조건은 음소당 3상태를 log-sum-exp로 먼저 합쳤다.

기존 음소 모델의 상태/음소 표현 2종, 온도 4·10·20, (프레임, 대역) (24, ±6)·(32, ±8), 최근접 1·3·7개, 가중치 15·30·50·100%, 상위 3개/전체 후보의 288개 설정을 검증했다. 가장 높은 잡음 점수에서 깨끗한 점수가 높은 조건은 상태 수준·온도 20·24프레임·±6·3최근접·15%·전체 후보로 **173/164**였고, 잡음 검증에서 5개를 바로잡고 기존 정답을 모두 유지했다. 전체 결과는 `exp/pncc-posterior-probe.json`에 있다.

그다음 세 가지 표현(원래 PNCC, 기존 모델 posterior, ESC-50 증강 모델 posterior)을 기존 또는 ESC-50 음소 HMM 결합과 비교했다. 10·15·30% 가중치와 대조·보조 조합을 합해 22개를 8.79초 동안 검증했다. 전체 결과는 `exp/pncc-augmentation-dtw.json`에서 확인할 수 있다. 아래 값은 깨끗한/잡음 검증 정답 수다.

| 조건 | 깨끗한 / 잡음 | 공개 / 525 |
| --- | ---: | ---: |
| 기존 음소·단어 HMM + 기존 상태 posterior 15% | 173 / 164 | 미실행 |
| ESC-50 음소·기존 단어 HMM, DTW 없음 | 173 / 166 | [독립 실험](pncc-noise-augmentation.md) |
| ESC-50 음소·기존 단어 HMM + 원래 PNCC DTW 10% | 172 / 168 | 미실행 |
| ESC-50 음소·기존 단어 HMM + ESC-50 상태 posterior 10% | 174 / 169 | 미실행 |
| **ESC-50 음소·기존 단어 HMM + ESC-50 상태 posterior 15%** | **171 / 170** | **416 (79.24%)** |
| 같은 조건에서 단어 HMM만 ESC-50 학습으로 교체 | 171 / 170 | 미실행 |

잡음 점수가 가장 높은 15% 조건을 고정했다. 최종 점수 비율은 ESC-50 음소 63.75%, 기존 단어 21.25%, posterior DTW 15%다. 템플릿에는 증강 발화를 넣지 않았고, 학습한 ESC-50 음소 모델로 제공 학습 1,050개 원본 발화의 템플릿을 만들었다. 모델 자체의 잡음원은 [기존 ESC-50 fold 1 증강](pncc-noise-augmentation.md)을 사용했다. 공개 테스트는 기준 408개와 비교해 23개를 새로 맞히고 15개를 놓쳐 416개였다. 67개 발화의 예측이 달라졌다. 전체 7.04초, 특징 0.82초, HMM 1.93초, posterior 및 DTW 4.24초였다. 정답이 없는 별도 복사본에서 발화 ID·단어 525쌍을 7.02초에 재현했고 누락·중복은 0개였다.

| 모델 | 크기(B) | SHA-256 |
| --- | ---: | --- |
| ESC-50 PNCC 음소 | 2,166,991 | `2a40b566f94056f8f518b71a4b3450fc870882992b8ea02220a2297308b6e876` |
| 기존 PNCC 단어 | 1,318,051 | `fe09e314f938cf4e2d47ce222fe643699b36a64e598ddca13597c3bee6d5aa2f` |
| 전체 상태 posterior 템플릿 | 9,211,958 | `50ce70939d2ebd1615310c84f12d69ed5849aaea8b8cadef5fa8430f5b54aa85` |
| 합계 | 12,697,000 | |

고정 디코더 SHA-256은 `87f63bf8b8b76b1e57ee77b3f88e7a45a03dcd78d4553166aec2c36dbde56b88`이다. 공개 결과의 SHA-256은 `9b8589c5a72695086d41b1aed246a137f1055a00dcf8deeba8c0315399a7a7a9`이다. `exp/pncc-posterior-dtw-public`에서 평가, 결과, 재현 로그를 확인할 수 있다. 단어 HMM 교체 검증에서는 같은 정답 수를 냈으나 깨끗한 검증에서 1개, 잡음 검증에서 2개를 서로 새로 맞히고 놓쳤다. 비교 시간은 0.04초였고 `exp/pncc-noise-word-dtw.json`에 저장했다.

기존 [PNCC](pncc.md), [ESC-50 음소 모델](pncc-noise-augmentation.md)을 준비한 뒤 `bjasr_sc/03gmm_hmm`에서 실행한다. 기존 환경에서 posterior 단독 검증 탐색은 약 30초, 전체 템플릿의 저장에는 1.84초가 걸렸다.

```sh
/usr/bin/python3 -W error validate_pncc_posterior_dtw_sc.py
/usr/bin/python3 -W error compare_pncc_dtw_augmentation_sc.py
/usr/bin/python3 -W error validate_pncc_noise_word_dtw_sc.py
/usr/bin/python3 -W error decode_pncc_posterior_dtw_sc.py fit --phone-model exp/pncc-augmentation-esc50-full-phone-4/4mix.hmm --train-scp exp/pncc-split/train-all.scp --output exp/pncc-posterior-dtw-model/templates.npz
/usr/bin/python3 -W error decode_pncc_posterior_dtw_sc.py decode --phone-model exp/pncc-augmentation-esc50-full-phone-4/4mix.hmm --word-model exp/pncc-full-word-1/1mix.hmm --templates exp/pncc-posterior-dtw-model/templates.npz --wav-scp ../data/label/test/wav.scp --output exp/pncc-posterior-dtw-public
```

## 속도 증강 모델이 만든 posterior DTW

[속도 증강](pncc-speed.md)의 4혼합 음소 모델로 같은 상태 posterior를 계산하고 깨끗한 원본 템플릿과 비교했다. 기존 단어 HMM을 유지하고, 속도·ESC-50 증강 음소 HMM을 같은 비율로 결합한 조건을 대조군에 포함했다. 보고된 공개 결과를 가중치 탐색에 사용하지 않았다. 이 검증에서 DTW 가중치는 posterior 15%, 원래 PNCC 템플릿 10%로 미리 고정했다.

| 조건 | 깨끗한 / 잡음 |
| --- | ---: |
| 속도 음소 + 기존 단어 | 176 / 164 |
| 속도 음소 + 기존 단어 + 속도 posterior DTW | 175 / 167 |
| 속도 음소 + 기존 단어 + 원래 PNCC DTW | 175 / 166 |
| 속도·ESC-50 음소 동률 + 기존 단어 | 176 / 167 |
| 같은 음소 결합 + 속도·ESC-50 posterior DTW 동률 | 177 / 169 |
| 같은 음소 결합 + ESC-50 posterior DTW | 177 / 169 |
| 같은 음소 결합 + **속도 posterior DTW** | **178 / 169** |

고정 후보의 최종 점수 비율은 속도 음소 31.875%, ESC-50 음소 31.875%, 기존 단어 21.25%, 속도 posterior DTW 15%다. 동일한 두 음소 모델의 DTW 없는 조건보다 깨끗한·잡음 검증에서 각각 2개 늘었다. 속도 음소·기존 단어 조건과 비교하면 잡음 검증에서 6개를 새로 맞히고 1개를 놓쳤다. 전체 검증 3.88초, 템플릿 준비 1.83초, 공개 특징 계산 0.81초, HMM 3.14초, posterior·DTW 4.22초, 전체 8.22초였다.

공개 결과 **416/525(79.24%)**는 기준 PNCC의 오답 21개를 고쳤고 기존 정답 13개를 놓쳤다. 예측은 61개 바뀌었다. 정답이 없는 별도 복사본에서 발화 ID·단어 525쌍을 7.84초에 재현했다. 누락·중복은 0개였다. 평가·결과·시간은 `exp/pncc-speed-noise-dtw-public`에 기록했고, 최초 결과 SHA-256은 `719cf7aed1f613ca725286f9afc841da95198a541025276321c179260f8bd73b`다.

| 모델 | 크기(B) | SHA-256 |
| --- | ---: | --- |
| 속도 PNCC 음소 | 2,168,076 | `b7942966084db622c8e14d60700ee0c58f05cca0baa97071bf2fa96126a1274e` |
| ESC-50 PNCC 음소 | 2,166,991 | `2a40b566f94056f8f518b71a4b3450fc870882992b8ea02220a2297308b6e876` |
| 기존 PNCC 단어 | 1,318,051 | `fe09e314f938cf4e2d47ce222fe643699b36a64e598ddca13597c3bee6d5aa2f` |
| 전체 속도 모델 posterior 템플릿 | 9,251,704 | `53123ea9bc0b9d6249aa0fac6a25851ff507688af1a3e76e3b0edc683a4ba504` |
| 합계 | 14,904,822 | |

고정 디코더 SHA-256은 `c4bd02c34be3f57a60d3a79f1cfa35e3ce4f4b5ac1b9704cfe62af004798084b`이다.

```sh
/usr/bin/python3 -W error validate_pncc_speed_dtw_sc.py
/usr/bin/python3 -W error decode_pncc_posterior_dtw_sc.py fit --phone-model exp/pncc-speed-full/phone-4/4mix.hmm --train-scp exp/pncc-split/train-all.scp --output exp/pncc-speed-dtw-model/templates.npz
/usr/bin/python3 -W error decode_pncc_speed_noise_dtw_sc.py --speed-model exp/pncc-speed-full/phone-4/4mix.hmm --noise-model exp/pncc-augmentation-esc50-full-phone-4/4mix.hmm --word-model exp/pncc-full-word-1/1mix.hmm --templates exp/pncc-speed-dtw-model/templates.npz --wav-scp ../data/label/test/wav.scp --output exp/pncc-speed-noise-dtw-public
```
