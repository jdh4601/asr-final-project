# HMM 상위 3개 커널 릿지 재채점 결과

2026-12-03 · [사전 계획](kernel-reranking-plan.md)

## 검증 결과

| 조건 | 깨끗한 음성 | 잡음 음성 |
| --- | ---: | ---: |
| 기존 75:25 음소·단어 HMM 결합 | 161/210 (76.67%) | **157/210 (74.76%)** |
| 최고 잡음 점수의 KRR 재채점 | 159/210 (75.71%) | 156/210 (74.29%) |
| 같은 설정의 KRR 단독 | 29/210 (13.81%) | 29/210 (13.81%) |

- HMM의 상위 3개에 정답이 들어 있는 발화는 두 조건 모두 181/210(86.19%)이었다. 이 수치는 재채점으로 도달할 수 있는 검증셋의 상한이다.
- 135개 조합에서 잡음 점수가 가장 높은 조건은 32프레임, 학습 제곱거리 중앙값 1배, 릿지 계수 0.001, 결합 가중치 0.15였다. `λ=0.03`도 두 검증 점수가 같았다. 잡음 검증에서 오답 5개가 정답이 됐고 정답 6개가 오답이 됐다. 깨끗한 검증에서는 6개가 개선되고 8개가 악화됐다.
- 모든 조합 중 KRR 단독의 최고 잡음 점수는 35/210이었다. 24프레임, 중앙거리 0.5배, 릿지 계수 0.001의 탐색값이다. 발화 전체를 고정 길이로 보간한 이번 표현만으로는 충분한 분류 성능을 얻지 못했다.
- 사전에 정한 개선 기준을 충족한 조합은 0개다. 전체 데이터 재학습과 공개 테스트 재평가는 건너뛰었다. 기존 두 HMM 결합 모델의 공개 테스트 382/525(72.76%)를 유지했다.

## 실행 조건과 검산

- 기존 화자 분리의 깨끗한 학습 840개와 검증 210개를 재사용했다. 학습·검증 화자 ID 교집합은 비어 있고, 깨끗한 음성과 잡음 검증의 발화 집합은 같다. 공개 테스트 라벨은 이번 실행에서 읽지 않았다. [화자 분리와 잡음 출처](word-hmm.md)
- 기존 39차원 특징(13 MFCC, Δ, ΔΔ, CMVN)을 보간했다. 학습 벡터만 사용해 계수별 평균·표준편차와 거리 중앙값을 계산했다. 새 데이터나 패키지를 추가하지 않았다.
- 기존 검증 점수의 발화 ID, 후보 목록, 특징 길이를 매니페스트와 대조했다. 제곱거리를 독립 계산과 비교하고, 릿지 선형 시스템의 잔차와 상위 3개 제한을 검산했다. 저장한 진단 모델을 다시 읽어 두 검증 조건에서 각각 159개와 156개를 확인했다.
- 로컬 /usr/bin/python3, NumPy 2.0.2, arm64에서 BLAS 계열 스레드를 1로 제한했다. 135개 조합 탐색에 1.16초, 진단 모델 학습·저장에 0.48초, 검증 210개당 보간·KRR·재채점에 0.085초씩 걸렸다. 마지막 시간은 기존 HMM 점수 계산과 파일 읽기를 제외했다.
- 진단용 KRR 모델은 8,288,161바이트다. SHA-256은 `62c6ad647dc8912bc619acc32c4a9110c861f6eadcc89abb92007c5f55f5852d`다. 파일은 `exp/kernel-reranking/diagnostic.npz`에 로컬로 보관했다.
- 구현은 기존 HMM 점수 표준화와 특징 목록 읽기 함수를 재사용했다. OpenAI Codex 도움으로 RBF 커널 릿지 학습과 상위 후보 재채점 코드를 추가했다. [정규화 최소제곱 분류 참고](https://www.mit.edu/~9.520/spring04/Classes/class04.html)

## 재현

`bjasr_sc/03gmm_hmm`에서 [기존 화자 분리와 점수](word-hmm.md)를 만든 뒤 실행한다.

```sh
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
mkdir -p exp/kernel-reranking
/usr/bin/python3 -W error rerank_kernel_sc.py search --output exp/kernel-reranking/validation.json
/usr/bin/python3 -c 'import json; from pathlib import Path; p=Path("exp/kernel-reranking"); r=json.loads((p/"validation.json").read_text()); (p/"diagnostic.json").write_text(json.dumps(r["diagnostic"], indent=2)+"\n")'
/usr/bin/python3 -W error rerank_kernel_sc.py fit --train-scp exp/word-hmm-split/train.scp --configuration exp/kernel-reranking/diagnostic.json --output exp/kernel-reranking/diagnostic.npz
```
