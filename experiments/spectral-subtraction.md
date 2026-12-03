# 영어 35단어 HMM 스펙트럼 차감 실험

2026-12-03 · 공통 코드 기준 `7b5ba44` · macOS 26.7.3 (Apple M4 Pro), Python 3.9.6, NumPy 2.0.2

## 실험 조건

- 수업용 학습 음성 1,050개와 공개 테스트 525개. 외부 데이터와 증강은 사용하지 않았다. 음소당 3상태, 각 혼합 단계(1→2→4) 10회, 기존 발음 사전을 사용했다.
- 발화에서 총 스펙트럼 에너지가 가장 낮은 15% 프레임의 주파수별 중앙값을 잡음 파워로 추정한다. 멜 필터뱅크에 넣기 전 파워 스펙트럼에서 이 값의 1.0배를 빼고 원래 파워의 10%를 하한으로 삼았다. MFCC 0차원에는 기존 파형 로그 에너지를 유지했다. 결과에 기존 Δ·ΔΔ 및 발화별 CMVN을 적용했다.
- 무처리 재학습 기준과, 그 기준 체크포인트로 테스트 음성만 차감한 경우, 학습·테스트에 모두 차감하여 재학습한 경우를 비교한다. 공개 테스트의 정답은 예측 생성 뒤 채점에 사용했다.

## 실행 명령

`bjasr_sc/03gmm_hmm`에서 기본 MFCC와 `exp/data/train/text_int`를 준비한 뒤 실행한다.

```sh
OPENBLAS_NUM_THREADS=1 /usr/bin/python3 -u run_feature_experiment_sc.py --name common-4mix --steps delta2,cmvn --mixtures 4 --workers 4
OPENBLAS_NUM_THREADS=1 /usr/bin/python3 -u run_spectral_subtraction_sc.py --name spectral-test-only --model exp/feature-experiments/common-4mix/model_3state_4mix/10.hmm --workers 3
OPENBLAS_NUM_THREADS=1 /usr/bin/python3 -u run_spectral_subtraction_sc.py --name spectral-retrained --workers 3
```

어댑터 `run_spectral_subtraction_sc.py`는 강의 `2602-ASR-14-261119.pdf` p.20을 참고해 OpenAI Codex 도움으로 작성했다. 기본 MFCC의 윈도잉·멜 필터·DCT와 팀의 특징 후처리·학습·인식 코드에 연결했다.

## 측정 결과

| 조건 (4혼합) | 이번 학습 발화 | 정답 | 정확도 | 모델 크기(B) | 특징 처리(초) | 인식(초) | 전체(초) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 차감 없음 | 1,050 | 365/525 | 69.52% | 2,167,330 | 0.47 | 97.55 | 499.21 |
| 테스트만 차감 | 0 | 354/525 | 67.43% | 2,167,330 | 1.52 | 120.09 | 121.62 |
| 학습·테스트 차감 | 1,050 | 353/525 | 67.24% | 2,169,734 | 3.46 | 94.14 | 715.23 |

기본 학습 대비 테스트에만 차감하면 -11개, 학습과 테스트에 모두 적용하면 -12개 차이였다. 테스트만 차감한 조건의 학습 0개는 공통 4혼합 모델을 그대로 불러 재학습이 없었다는 의미다. 전체 525개 발화 ID의 누락·중복이 없고 원본 `eval.py`와 독립 검산의 정답 수가 일치했다. 이번 시간은 여러 실험이 실행되는 동안의 경과 시간이다. 후속 측정은 한 번에 한 실험을 워커 1개로 실행한다.

로컬 보관 위치는 `bjasr_sc/03gmm_hmm/exp/robustness-dec03/<실험명>/`이다. `final.hmm`, `result.txt`, `evaluation.log`, `run.log`, 실행 요약을 보관했다.

| 실험 ID | 최종 모델 SHA-256 |
| --- | --- |
| `common-4mix` | `06d85c875f82169a29730c200fb3d75061603f14f55fea53ed3e3c8c37ff5b2f` |
| `spectral-test-only` | `06d85c875f82169a29730c200fb3d75061603f14f55fea53ed3e3c8c37ff5b2f` |
| `spectral-retrained` | `abf643940b1688657e54fa1447f503ac082e2c37e0f16555a9a0b5d4bb03a273` |
