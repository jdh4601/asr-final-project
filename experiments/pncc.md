# PNCC 기반 특징 검증과 공개 테스트

2026-12-03 · [고정 조건](pncc-plan.md) · [공개 평가 전 동결](pncc-selection.md)

## 결과

기존 특징을 PNCC 기반 39차원으로 바꾼 음소 4혼합·단어 1혼합 HMM의 75:25 결합은 공개 테스트에서 **408/525(77.71%)**였다. 기존 MFCC 결합 **382/525(72.76%)** 대비 26개, 4.95%p 증가했다. 두 결과의 525개 발화 ID와 순서가 같았으며, 공동 평가에서 오답 56개를 수정하고 기존 정답 30개를 놓쳤다. 예측 단어가 바뀐 발화는 131개였다. 80%인 420개까지 12개가 남았다.

| 검증 모델 | 깨끗한 음성 / 210 | 잡음 음성 / 210 |
| --- | ---: | ---: |
| 기존 MFCC 음소 4혼합 | 155 | 150 |
| 기존 MFCC 단어 1혼합 | 132 | 125 |
| 기존 MFCC 결합 | 161 (76.67%) | 157 (74.76%) |
| PNCC 기반 음소 4혼합 | 165 | 153 |
| PNCC 기반 단어 1혼합 | 149 | 135 |
| PNCC 기반 결합 | **169 (80.48%)** | **159 (75.71%)** |

깨끗한 검증의 17개 오답을 수정하고 9개를 놓쳤다. 잡음 검증은 12개를 수정하고 10개를 놓쳤다. 검증 상위 3개 정답 포함률은 깨끗한 음성 181→191/210, 잡음 181→184/210이었다. 사전 기준을 통과한 뒤 기존 전체 학습 1,050개로 재학습했다.

## 특징과 학습 조건

- 25ms Hamming 창, 10ms 이동, 1차 프리엠퍼시스 0.97, 1024점 FFT를 썼다. 200–8,000Hz 사이 40개 ERB 등간격으로 배치한 4차 gammatone 파워 응답의 합을 대역별로 1로 맞췄다. 보상 가중치에만 5프레임 중기 파워를 사용했다.
- 하한 추적의 상승·하강 계수는 0.999·0.5, 음성 구간 판별 비율은 2, 시간 마스킹의 감쇠·대체 계수는 0.85·0.2다. 채널 ±4개를 평균한 비율로 단기 파워를 조정한 뒤 발화의 평균 파워로 나눴다. 1/15 지수 압축 뒤 DCT 0~12차를 뽑고 기존 Δ·ΔΔ와 CMVN을 적용했다.
- PNCC 기반 구현에는 Slaney 디지털 필터의 연속 주파수 응답 근사와 발화별 오프라인 평균 파워 정규화를 사용했다. 프레임 길이는 논문의 25.6ms 대신 프로젝트의 25ms이며 디더링을 사용하지 않았다. C0는 원시 로그 파워를 덮어쓰는 기존 MFCC와 달리 DCT 0차를 유지해 보상되고 압축된 전체 대역 수준을 표현한다. [Kim과 Stern의 PNCC 원 논문](https://www.cs.cmu.edu/~robust/Papers/KimStern16.pdf)
- 기존 학습 840개, 화자 분리 검증 210개, fold 2의 20dB 잡음을 재사용했다. 파일 체크섬, 오프셋, SNR, 기존 MFCC 추출 시드를 적용해 잡음 입력 210개의 기존 MFCC+Δ·ΔΔ+CMVN을 원소 단위로 재현했다. PNCC 특징 파일 1,260개는 모두 유한하며 발화별 기존 차원과 프레임 수를 유지했다. 40개 필터 정규화, 무음, 1샘플 입력, 진폭 2배 불변성을 따로 검사했다. 새로운 외부 데이터와 패키지 설치 없이 실행했다. [화자 분리와 잡음 출처](word-hmm.md)
- 명시된 NumPy 알고리즘과 평가 연결 코드는 OpenAI Codex 도움으로 작성했다. 학습과 인식에는 기존 HMM 및 75:25 결합 구현을 재사용했다.

## 시간과 모델

로컬 /usr/bin/python3, NumPy 2.0.2, arm64, BLAS 계열 스레드 1개로 순차 실행했다. 기존 잡음 검증 재구성까지 포함한 특징 준비 2.72초, 검증 학습 음소·단어 각각 13.68초와 2.76초, 전체 학습 각각 17.15초와 3.47초였다. 검증 조건당 인식은 음소 0.33–0.34초, 단어 0.13–0.14초, 결합 0.04초였다. 공개 525개의 특징 추출 0.75초, 인식 1.77초, 전체 2.53초였다.

| 공개 모델 | 크기(B) | SHA-256 |
| --- | ---: | --- |
| 음소 4혼합 | 2,167,714 | `c37d4d063ecac418c4789c6f126fb7fd88711fd1be2a1d1247f9614b1a8ddc33` |
| 단어 1혼합 | 1,318,051 | `fe09e314f938cf4e2d47ce222fe643699b36a64e598ddca13597c3bee6d5aa2f` |
| 합계 | 3,485,765 | |

평가 전에 설정은 `0341540`에서 고정했다. 공개 추론은 모델, 발음 사전, 음소 목록, WAV를 사용해 먼저 끝냈다. 정답 파일이 없는 별도 디렉터리로 발음 사전과 음소 목록만 복사해 두 모델로 다시 실행한 결과가 바이트 단위로 일치했다. 결과 파일 SHA-256은 `204e1e9847261af3d956727a9b3b9eae132afef4d796f0b5aa908ffcca5a0613`이다. 기존 `eval.py`와 독립 계산이 모두 408/525였으며 누락·중복은 0개였다. 이 검산은 최종 제출 패키지 자체를 점검하는 작업과 구분한다.

## 재현

`bjasr_sc/03gmm_hmm`에서 [기존 화자 분리·잡음 및 음소 목록](word-hmm.md)을 준비한 뒤 실행한다.

```sh
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
/usr/bin/python3 -W error prepare_pncc_sc.py --output exp/pncc-split
/usr/bin/python3 -W error run_word_hmm_sc.py --unit phone --mixtures 4 --train-scp exp/pncc-split/train.scp --validation exp/pncc-split --output exp/pncc-phone-4
/usr/bin/python3 -W error run_word_hmm_sc.py --unit word --states 8 --mixtures 1 --train-scp exp/pncc-split/train.scp --validation exp/pncc-split --output exp/pncc-word-1
for split in valid-clean valid-noisy; do
    /usr/bin/python3 -W error rerank_word_hmm_sc.py --phone-scores "exp/pncc-phone-4/$split/scores.npz" --word-scores "exp/pncc-word-1/$split/scores.npz" --features-scp "exp/pncc-split/$split.scp" --weights .25 --output "exp/pncc-fusion-$split"
done
/usr/bin/python3 -W error run_word_hmm_sc.py --unit phone --mixtures 4 --train-scp exp/pncc-split/train-all.scp --output exp/pncc-full-phone-4
/usr/bin/python3 -W error run_word_hmm_sc.py --unit word --states 8 --mixtures 1 --train-scp exp/pncc-split/train-all.scp --output exp/pncc-full-word-1
/usr/bin/python3 -W error decode_pncc_fusion_sc.py --phone-model exp/pncc-full-phone-4/4mix.hmm --word-model exp/pncc-full-word-1/1mix.hmm --wav-scp ../data/label/test/wav.scp --output exp/pncc-public
```

실측 자료는 `exp/pncc-split/preparation.json`, `exp/pncc-split/paired-decision.json`, `exp/pncc-public/{result.txt,evaluation.log,summary.json,replay-summary.json,paired-decision.json}`에서 확인할 수 있다. 기존 `eval.py`는 별도 복사본에서 `exp/data/test/result.txt`로 결과 파일을 연결해 실행했다.
