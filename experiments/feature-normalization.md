# MFCC 정규화·델타 특징 실험

2026-12-01 · 이주은 · 기준 커밋 `ca6d158`

## 설정

- 환경: MacBook Air (Apple Silicon), Python 3.11.14 (pyenv), NumPy 2.4.6. 새 패키지 설치 없음.
- 데이터: 수업 제공 학습 1,050개, 공개 테스트 525개. 외부 데이터·증강 사용 안 함.
- 기존 MFCC(13차원)를 읽어 후처리한 뒤 flat start → 1혼합 10회 → (mixup) 2·4·8혼합 각 10회 학습. 음소당 3상태, 원래 발음 사전.
- 학습 E-step은 `03_train_parallel_sc.py`의 `accumulate_shard`, `merge_shard`를 그대로 사용 (4 workers).
- 검증: 후처리 없이 실행해 1혼합 179/525(34.10%), 2혼합 187/525(35.62%)로 기존 결과와 동일함을 확인.

## 결과 (공개 테스트 525개)

| 특징 | 혼합 | 정답 | 정확도 | 모델 크기(B) | 인식 시간(초) |
|---|---:|---:|---:|---:|---:|
| MFCC | 1 | 179 | 34.10% | 235,728 | |
| MFCC | 2 | 187 | 35.62% | 440,340 | |
| MFCC + CMN | 1 | 248 | 47.24% | 236,582 | |
| MFCC + CMN | 2 | 253 | 48.19% | 440,270 | |
| MFCC + CMVN | 1 | 266 | 50.67% | 238,437 | |
| MFCC + CMVN | 2 | 288 | 54.86% | 444,456 | |
| 39차원(Δ, ΔΔ) + CMVN | 1 | 290 | 55.24% | 567,332 | 24.90 |
| 39차원(Δ, ΔΔ) + CMVN | 2 | 333 | 63.43% | 1,099,351 | 34.24 |
| 39차원(Δ, ΔΔ) + CMVN | 4 | 365 | 69.52% | 2,167,330 | 50.31 |
| 39차원(Δ, ΔΔ) + CMVN | 8 | 378 | 72.00% | 4,293,066 | 93.94 |

- CMN·CMVN 실험과 델타 2혼합까지는 두 실험을 동시에 실행해 인식 시간을 적지 않음.
- 4혼합 vs 8혼합: 4혼합만 정답 25개, 8혼합만 정답 38개, McNemar p=0.13 (유의하지 않음).
- 추가 실험: 사전·학습 라벨의 `one`을 `hh w ah n` → `w ah n`으로 바꾸면 4혼합 352/525(67.05%)로 하락. 원래 사전 유지.

## 재현 명령 (bjasr_sc/03gmm_hmm에서, 기본 1~3단계 실행 후)

```sh
python3 run_feature_experiment_sc.py --name cmvn --steps cmvn --workers 4
python3 run_feature_experiment_sc.py --name delta2-cmvn-8mix --steps delta2,cmvn --mixtures 1,2,4,8 --workers 4
```

결과는 `exp/feature-experiments/<이름>/summary.json`과 `<혼합>mix/exp/data/test/result.txt`에 저장된다.

## 코드 출처

- `feature_postprocess_sc.py`, `run_feature_experiment_sc.py`: Claude(Anthropic)로 초안 작성, 이주은이 검토하고 4혼합 이상 학습·사전/라벨 옵션을 직접 추가.
- 원본 bjasr_sc 코드는 수정하지 않음.
