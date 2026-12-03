# 잡음 증강과 음소·단어 HMM 결합 결과

2026-12-03 · [사전 계획](noise-augmented-fusion-plan.md) · 시작 커밋 `0a6ba5a`

## 실험 조건

- Apple M4 Pro, macOS 26.7.3, Python 3.9.6, NumPy 2.0.2. 순차 실행, Python 단일 워커 및 BLAS 계열 스레드 제한 1.
- 기존 화자 분리를 재사용했다. 학습 840개·617명과 검증 210개·169명 사이 화자 교집합은 비었다. 검증의 깨끗한 음성과 잡음 음성은 동일한 210개 발화다. [화자 분리 및 검증 데이터](word-hmm.md)
- 학습에서만 ESC-50 fold 1의 환경음 16개를 섞어 원본 840개와 복사본 840개를 사용했다. 시드 42, 15 dB 299개·20 dB 269개·25 dB 272개였다. 녹음 16개의 SHA-256은 지난 증강 실험과 일치했다. 검증용 fold 2의 원본 녹음 ID와 학습용 fold 1의 교집합은 비었다. [음원 목록과 출처](noise-augmentation.md)
- 39차원 Δ·ΔΔ + CMVN, 음소당 3상태, 1→2→4혼합에서 단계별 10회를 유지했다. 기존 8상태 단어 1혼합은 저장된 검증 점수를 재사용했고, 결합 가중치는 75:25로 고정했다.
- 증강 어댑터 `run_augmented_fusion_sc.py`는 OpenAI Codex 도움으로 작성했다. 기존 잡음 혼합·특징 추출과 단일 워커 학습기를 재사용했고, 실험 전용 음소 라벨을 별도 작업 경로에 연결했다.

## 검증 결과

| 조건 | 깨끗한 음성 / 210 | 잡음 음성 / 210 | 모델 크기(B) |
| --- | ---: | ---: | ---: |
| 기존 음소 4혼합 | 155 (73.81%) | 150 (71.43%) | 2,167,362 |
| 기존 음소 4혼합 + 단어 1혼합 | 161 (76.67%) | **157 (74.76%)** | 3,484,946 |
| 증강 음소 4혼합 | 158 (75.24%) | 155 (73.81%) | 2,167,528 |
| 증강 음소 4혼합 + 기존 단어 1혼합 | **162 (77.14%)** | 155 (73.81%) | 3,485,112 |

- 증강 후 음소 모델은 기존 음소 모델에 비해 깨끗한 검증에서 11개를 새로 맞히고 8개를 놓쳐 3개 개선됐다. 잡음 검증에서는 14개를 새로 맞히고 9개를 놓쳐 5개 개선됐다.
- 증강 음소 모델에 단어 점수를 더하면 깨끗한 검증에서 5개를 새로 맞히고 1개를 놓쳤다. 잡음 검증에서는 5개씩 바뀌어 총 정답 수가 같았다. 기존 결합 모델보다 새 결합 모델의 잡음 정답은 2개 줄었다.
- 증강 조건은 깨끗한 음성 반복 대조군을 이 화자 분리에서 다시 학습하지 않았으므로, 음소 모델의 차이에는 발화 항목 수 증가 효과가 함께 들어 있을 수 있다.
- **새 조건 둘 다 잡음 검증 기준 158/210에 미달했다.** 기존 결합 모델을 유지한다. 신규 모델의 전체 재학습과 공개 테스트 평가는 생략했으며, 프로젝트 공개 테스트 최고 기록은 기존 382/525(72.76%)다.

증강 특징 준비 2.33초, 새 음소 모델의 학습 27.52초, 깨끗한 검증 인식 0.34초, 잡음 검증 인식 0.33초였다. 저장된 점수를 이용한 결합·검산 명령은 각 검증 조건에서 0.04초씩 걸렸다. 검증 두 조건 각각 210개 ID의 순서와 누락·중복을 확인했다.

## 재현 명령과 산출물

`bjasr_sc/03gmm_hmm`에서 [기존 화자 분리 및 점수](word-hmm.md)를 준비한 뒤 아래 명령을 순서대로 실행한다.

```sh
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
set --
for noise_file in exp/esc50-noise/pcm16/*.wav; do set -- "$@" --noise-wav "$noise_file"; done
/usr/bin/python3 run_augmented_fusion_sc.py prepare --split exp/word-hmm-split --output exp/augmented-fusion-train "$@"
/usr/bin/python3 run_augmented_fusion_sc.py fit --prepared exp/augmented-fusion-train --validation exp/word-hmm-split --output exp/augmented-fusion-phone-4
for split in valid-clean valid-noisy; do
    /usr/bin/python3 rerank_word_hmm_sc.py --phone-scores "exp/augmented-fusion-phone-4/$split/scores.npz" --word-scores "exp/word-hmm-word-1/$split/scores.npz" --features-scp "exp/word-hmm-split/$split.scp" --weights 0,0.25 --output "exp/augmented-fusion-compare-$split"
done
```

- 준비 기록과 발화별 잡음 위치 및 SNR은 `exp/augmented-fusion-train/{prepared.json,augmentation.json,augmentation.tsv}`에 있다.
- 음소 모델과 검산 결과는 `exp/augmented-fusion-phone-4/{4mix.hmm,summary.json,comparison.json}`에 있다.
- 음소 4혼합 SHA-256은 `f12cf6da3071396a4bb966de9c87b5f5e4248518235379d73a9cf64343eb384c`다.
