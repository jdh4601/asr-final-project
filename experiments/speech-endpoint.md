# 에너지 기반 발화 시작·끝 검출 결과

2026-12-03 · [사전 계획](speech-endpoint-plan.md)

## 검증 결과

| 모델 | 깨끗한 음성 / 210 | 잡음 음성 / 210 |
| --- | ---: | ---: |
| 기존 음소 4혼합 | 155 | 150 |
| 기존 단어 1혼합 | 132 | 125 |
| 기존 음소·단어 HMM 75:25 | 161 (76.67%) | **157 (74.76%)** |
| 경계를 자른 음소 4혼합 | 157 | 141 |
| 경계를 자른 단어 1혼합 | 146 | 131 |
| 경계를 자른 음소·단어 HMM 75:25 | **164 (78.10%)** | 146 (69.52%) |

- 기존 결합 대비 깨끗한 검증의 예측은 51개가 바뀌었으며, 오답 18개가 정답으로 바뀌고 정답 15개가 오답으로 바뀌었다. 잡음 검증은 56개가 바뀌었고, 9개를 새로 맞히고 20개를 놓쳤다.
- 검증 상위 3개 포함률은 깨끗한 음성에서 181/210으로 같았다. 잡음 음성에서는 181/210에서 177/210으로 내려갔다.
- 사전 기준인 잡음 검증 158/210에 미달했다. 전체 데이터 재학습과 공개 테스트 재평가는 생략했다. 공개 최고 기록은 기존 결합의 382/525(72.76%)다.

## 길이 변화와 안정성

| 분할 | 발화 수 | 경계를 자른 발화 | 평균 프레임 전 → 후 | 최단 프레임 전 → 후 |
| --- | ---: | ---: | ---: | ---: |
| 학습 | 840 | 765 | 96.12 → 59.75 | 36 → 32 |
| 깨끗한 검증 | 210 | 193 | 96.23 → 59.42 | 63 → 32 |
| 잡음 검증 | 210 | 188 | 96.23 → 65.81 | 63 → 33 |

- 학습·검증 시 원본 발화가 너무 짧거나, 파워 대비가 낮거나, 충분한 연속 구간이나 최소 32프레임을 확보하지 못하면 원래 구간을 쓴다. 무음·짧은 입력·최소 길이·양쪽 여유 8프레임을 합성 배열에서 확인했다. 실제 검증 manifest와 결과의 ID 210개 및 순서를 모두 대조했다.
- 깨끗한 학습 및 검증 1,050개, 잡음 검증 210개의 자르기 전 39차원 특징이 기존 저장 배열과 값 단위로 같았다. 동일한 화자 분리와 ESC-50 fold 2의 20dB 잡음, 소스 파일 체크섬, 혼합 위치, 시드를 재사용했다. 새로운 음성과 패키지 설치 없이 실행했다. [기존 화자 분리와 잡음 기록](word-hmm.md)
- 원본 MFCC c0가 로그 파워인 점을 이용했다. 경계 처리와 기존 잡음 특징의 검산을 OpenAI Codex 도움으로 구현했다. [발화 경계 검출 참고](https://web.ece.ucsb.edu/Faculty/Rabiner/ece259/Reprints/078_endpoint%20detection.pdf)

## 시간·모델 및 재현

로컬 /usr/bin/python3, NumPy 2.0.2, arm64, BLAS 계열 스레드 1개로 순차 실행했다. 특징 준비 1.06초, 음소 HMM 학습 8.97초, 단어 HMM 학습 1.87초였다. 깨끗한·잡음 검증 인식은 각각 음소 0.22·0.23초, 단어 0.09·0.09초, 저장된 점수 결합 0.04·0.04초였다.

| 검증 모델 | 파일 크기(B) | SHA-256 |
| --- | ---: | --- |
| 경계를 자른 음소 4혼합 | 2,169,905 | `122f0acc14a0cfae5f0cfcd53f81a0dbadc2717869771c745043e826927986bd` |
| 경계를 자른 단어 1혼합 | 1,316,467 | `da87b011902465fef78da4df70d268e5f34d997e22d0f319e05eef2564d78f73` |

`bjasr_sc/03gmm_hmm`에서 [기존 데이터와 분리](word-hmm.md)를 준비한 뒤 실행한다.

```sh
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
/usr/bin/python3 -W error prepare_endpoint_sc.py --output exp/speech-endpoint-split
/usr/bin/python3 -W error run_word_hmm_sc.py --unit phone --mixtures 4 --train-scp exp/speech-endpoint-split/train.scp --validation exp/speech-endpoint-split --output exp/speech-endpoint-phone-4
/usr/bin/python3 -W error run_word_hmm_sc.py --unit word --states 8 --mixtures 1 --train-scp exp/speech-endpoint-split/train.scp --validation exp/speech-endpoint-split --output exp/speech-endpoint-word-1
for split in valid-clean valid-noisy; do
    /usr/bin/python3 -W error rerank_word_hmm_sc.py --phone-scores "exp/speech-endpoint-phone-4/$split/scores.npz" --word-scores "exp/speech-endpoint-word-1/$split/scores.npz" --features-scp "exp/speech-endpoint-split/$split.scp" --weights .25 --output "exp/speech-endpoint-fusion-$split"
done
```

`exp/speech-endpoint-split/{preparation.json,clean-audit.tsv,noisy-audit.tsv,paired-decision.json}`에서 각각 준비 통계, 발화별 구간과 처리 사유, 기존 결합 대비 정답 변화 ID를 검토할 수 있다.
