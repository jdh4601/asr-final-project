# PNCC 문맥 연결과 음소 상태 LDA

2026-12-03 · [후속 실험 조사](target-80-research.md) · [PNCC 기준](pncc.md)

## 설정

기존 PNCC의 CMVN 처리된 정적 계수 13개를 사용했다. 인접 앞뒤 4프레임을 연결하고 발화 양 끝에서 끝 프레임을 반복해 117차원을 구성했다. 기존 PNCC 음소 4혼합 모델로 훈련 발화의 제공 음소열을 강제 정렬하고, 프레임마다 평탄화된 음소 상태 번호를 부여했다. 해당 상태 안에서의 공분산을 1% 등방 공분산으로 수축한 후 고유값 분해로 백색화했다. 백색화된 상태 간 공분산의 고유벡터 상위 39개를 최종 투영에 사용했다. 기존 Δ·ΔΔ가 들어갈 자리를 문맥 프레임이 대신한다. [Kaldi의 프레임 연결과 LDA](https://kaldi-asr.org/doc/transform.html)

프로젝션과 두 음향 모델의 적합에는 제공 학습 중 화자 분리 훈련 840개만 썼다. 깨끗한·잡음 검증 각 210개는 저장된 동일 PNCC 특징을 사용했다. 기존 잡음 검증에는 ESC-50 fold 2, 20 dB의 잡음이 섞여 있다. 새 외부 자료·신규 증강·학습 환경 설치는 없었다. 발화마다 총 프레임 수와 단어 후보 순서는 기존 모델과 같았다. 공개 테스트 채점은 실행하지 않았다.

## 검증 결과

괄호는 상위 3개 후보 내 정답 수다. 각 수의 분모는 210개다. 점수 결합은 프레임 수로 나눈 로그 점수에 발화별 표준화를 적용했다.

| 모델 또는 조합 | 깨끗한 | 잡음 |
| --- | ---: | ---: |
| 기준 PNCC 음소 4혼합 + PNCC 단어 1혼합, 75:25 | 169 (191) | 159 (184) |
| PNCC-LDA 음소 4혼합 | 159 (185) | 149 (177) |
| PNCC-LDA 단어 1혼합 | 143 (169) | 125 (162) |
| PNCC-LDA 음소 + PNCC-LDA 단어, 75:25 | 160 (183) | 151 (179) |
| PNCC-LDA 음소 + PNCC 단어, 75:25 | 166 (187) | 156 (182) |
| PNCC 음소 + PNCC-LDA 단어, 75:25 | 162 (188) | 154 (185) |
| 기준 결합 + PNCC-LDA 음소, 75:25 | 170 (190) | 161 (185) |
| 기준 결합 + PNCC-LDA 음소, 50:50 | 167 (191) | 159 (186) |
| 기준 결합 + PNCC-LDA 결합, 75:25 | 170 (190) | 161 (186) |
| 기준 결합 + PNCC-LDA 결합, 50:50 | 166 (189) | 159 (187) |

기존 특징을 LDA 특징으로 교체하면 169→160, 159→151로 하락했다. 기존 결합에 LDA 음소 점수를 25% 추가하면 각각 1개와 2개가 늘었다. 이 조건의 추가 모델 크기는 투영 행렬 포함 2,204,977B이며, 검증 이득과 크기를 고려해 공개 테스트 후보로 선정하지 않았다.

## 재현 명령과 산출물

arm64 macOS 26.7.3, Python 3.9.6, NumPy 2.0.2에서 각 모델을 한 워커 및 BLAS 계열 스레드 제한 1로 실행했다. 최초 실행에서 행렬곱이 `-W error` 조건에 부동소수점 경고를 일으켰다. 동일한 행렬 연산을 `np.einsum`으로 계산한 뒤 특징 준비와 모델 학습이 정상 완료됐다. 정렬 및 투영 적합 1.58초, 전체 특징 준비 1.92초, 음소 모델 학습 15.07초, 단어 모델 학습 3.10초였다. 검증 한 세트의 인식 시간은 각각 0.37–0.38초와 0.15–0.16초였다. 두 모델의 저장 점수와 기준 점수의 ID·후보 순서·프레임 수를 확인했으며, 세트당 여덟 결합 점수 계산은 0.003–0.010초였다.

`bjasr_sc/03gmm_hmm`에서 [PNCC 기본 검증 모델과 입력](pncc.md)을 먼저 준비한다. 두 번째와 세 번째 명령은 고유 출력 디렉터리를 사용해 병렬 실행할 수 있다.

```sh
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
/usr/bin/python3 -W error prepare_pncc_lda_sc.py --phone-model exp/pncc-phone-4/4mix.hmm --output exp/pncc-lda-split
/usr/bin/python3 -W error run_word_hmm_sc.py --unit phone --mixtures 4 --train-scp exp/pncc-lda-split/train.scp --validation exp/pncc-lda-split --output exp/pncc-lda-phone-4
/usr/bin/python3 -W error run_word_hmm_sc.py --unit word --states 8 --mixtures 1 --train-scp exp/pncc-lda-split/train.scp --validation exp/pncc-lda-split --output exp/pncc-lda-word-1
```

실제 파일 크기와 해시는 다음과 같다. 크기를 비교할 때 투영 행렬도 포함했다.

| 파일 | 바이트 | SHA-256 |
| --- | ---: | --- |
| `exp/pncc-lda-split/projection.npz` | 37,958 | `d94f4efe2db0b3c2634810e5c5062c34d0023d0aa3f5b2c4ab1a095cea6fb652` |
| `exp/pncc-lda-phone-4/4mix.hmm` | 2,167,019 | `cc86e9f2c66ae3e94528dc09c927b7fc1ae2a127c9af3abbc60fcdb0f01b6dda` |
| `exp/pncc-lda-word-1/1mix.hmm` | 1,316,268 | `6fe5b3eecaacb39cfab468f5724a7d6eb22308e029cf2b38054991f5607ad385` |
| 합계 | 3,521,245 | |

비교 집계는 `exp/pncc-lda-split/comparison.tsv`, 특징 준비 및 학습 시간은 각 출력 디렉터리의 `summary.json`에 있다. LDA 스크립트 `prepare_pncc_lda_sc.py`는 OpenAI Codex 도움으로 작성했고, 기존 PNCC 특징 파일 I/O와 HMM 구조를 재사용했다.
