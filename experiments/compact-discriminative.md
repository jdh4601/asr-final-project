# PNCC 시간 합성곱 분류기 비교

2026-12-03 · [PNCC 기준](pncc.md) · [ESC-50 학습 증강](pncc-noise-augmentation.md)

## 검증 설정

검증에 사용한 210개 발화의 화자는 학습 840개의 화자와 겹치지 않는다. 깨끗한 검증과 이미 준비한 ESC-50 fold 2 잡음 20 dB 검증에 같은 발화 목록을 사용했다. 학습은 제공 음성과 팀이 만든 특징을 사용했다. 2차 ESC-50 조건에서만 별도의 fold 1 환경음 16개를 사용해 학습 음성당 잡음 혼합본 1개를 추가했다. 15/20/25 dB별 학습 혼합본은 각각 299/269/272개다. WAV·잡음 출처, 체크섬, 변환 조건, 혼합 명령은 [PNCC 잡음 증강 기록](pncc-noise-augmentation.md)에 있다.

기존 PNCC 13차원에 Δ·ΔΔ를 붙인 39차원 CMVN 특징을 선형 보간으로 48프레임으로 바꿨다. 시간 합성곱 층 두 개의 너비는 5, 채널은 각각 64, dilation은 1과 2다. 활성화는 ReLU이며, 발화를 4구간으로 나눠 각 구간의 평균과 최대값을 모은 후 선형층으로 35개 단어 점수를 계산한다. NumPy float32로 크로스엔트로피를 최소화했다. 55 epochs, 배치 크기 32, 시드 42, AdamW(학습률 0.001, 감쇠 0.01, 학습률 코사인 감쇠)를 사용했다. 온라인 특징 증강은 매 epoch에 0.9~1.1배 시간축 변형, ±4프레임 이동, 표본 절반의 4프레임 마스킹, 표준편차 0.04의 가우시안 잡음을 적용했다.

2차의 특징 정렬은 PNCC C0가 발화 내 35백분위수를 넘는 양을 누적해 5~95%에 해당하는 시간 구간을 잡고, 양옆 문맥 8%와 중간점 기준 최소 40% 폭을 확보한다. HMM의 입력 특징과 점수는 동일하게 유지했다. 분류기 로그잇은 발화·35개 클래스별로 표준화한 후, 기존 PNCC 음소·단어 HMM의 75:25 결합 점수에 25% 또는 50%로 더했다.

공개 후보는 설정별로 깨끗한 검증 166개 이상 및 잡음 검증 161개 이상을 동시에 충족할 때 선택하도록 정했다. 1차 결과에서 온라인 증강이 유리해 2차 4개 조건에 동일하게 적용했다. 2차 조건은 1,680개로 학습량을 통제하고 학습 WAV 잡음 혼합과 C0 기반 특징 정렬을 독립적으로 비교했다.

## 결과

각 셀은 깨끗한 검증 / 잡음 검증의 정답 수다. 각 검증은 210개이며, 기존 PNCC HMM 결합은 **169/159**였다.

| 차수 | 학습 데이터 | 특징 정렬 | CNN 단독 | CNN 25% | CNN 50% | CNN 크기(B) | 학습(초) | 검증(초, 깨끗한/잡음) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 840, 증강 없음 | 없음 | 62/49 | 160/154 | 140/122 | 206,972 | 2.43 | 0.051/0.052 |
| 1 | 840, 온라인 증강 | 없음 | 101/85 | 166/160 | 153/144 | 206,972 | 2.87 | 0.050/0.050 |
| 2 | 840 + 깨끗한 특징 복제 840, 온라인 증강 | 없음 | 103/89 | 167/158 | 158/147 | 207,219 | 6.32 | 0.053/0.053 |
| 2 | 840 + 깨끗한 특징 복제 840, 온라인 증강 | C0 | 128/107 | 164/154 | 158/147 | 207,219 | 6.44 | 0.057/0.058 |
| 2 | 840 + fold 1 혼합 840, 온라인 증강 | 없음 | 124/109 | 165/160 | 159/155 | 207,219 | 6.39 | 0.052/0.051 |
| 2 | 840 + fold 1 혼합 840, 온라인 증강 | C0 | 139/122 | **169/160** | 157/150 | 207,219 | 6.45 | 0.060/0.058 |

2차의 최고 결합은 잡음 검증에서 기존 오답 6개를 맞혔고 기존 정답 5개를 놓쳤다. 깨끗한 검증에선 오답 5개를 맞히고 기존 정답 5개를 놓쳤다. CNN에 잡음 혼합과 C0 정렬을 적용하면 단독 성능이 높아졌으나, HMM과 결합했을 때 사전 기준을 통과한 설정은 없었다. 2차 결합의 검증 HMM을 포함한 모델은 총 3,692,792바이트다. 공개 테스트는 수행하지 않았다.

## 실행과 검산

macOS arm64, `/usr/bin/python3` 3.9.6, NumPy 2.0.2(Accelerate), 워커 1개/조건으로 실행했다. 서로 다른 학습 조건은 동시에 실행했다. 검증 시간은 저장 PNCC와 HMM 점수를 읽어 분류기 추론과 가중합을 계산한 시간이다. 초기 smoke 실행의 NumPy `matmul`에서 유한 입력에 부동소수점 경고가 발생했다. 행렬곱을 `np.dot`으로 바꾼 후 같은 유한 출력을 확인했고, 6개 매개변수 배열별 절댓값이 가장 큰 기울기 좌표를 유한차분과 대조했다. 모든 학습과 검증은 경고를 오류로 처리하는 환경에서 끝났다. 소형 CNN, 역전파 및 기존 점수 결합 코드는 OpenAI Codex 도움으로 작성했다.

```sh
cd bjasr_sc/03gmm_hmm
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
mkdir -p exp/compact-pncc-cnn
/usr/bin/python3 -W error compact_pncc_cnn_sc.py train --features-scp exp/pncc-split/train.scp --output exp/compact-pncc-cnn/clean
/usr/bin/python3 -W error compact_pncc_cnn_sc.py train --features-scp exp/pncc-split/train.scp --augmented --output exp/compact-pncc-cnn/augmented
for source in clean-repeat esc50; do
    /usr/bin/python3 -W error compact_pncc_cnn_sc.py train --features-scp "exp/pncc-augmentation-$source/feats/train/feats.scp" --augmented --output "exp/compact-pncc-cnn/$source-no-align"
    /usr/bin/python3 -W error compact_pncc_cnn_sc.py train --features-scp "exp/pncc-augmentation-$source/feats/train/feats.scp" --augmented --aligned --output "exp/compact-pncc-cnn/$source-align"
done
for train in clean augmented clean-repeat-no-align clean-repeat-align esc50-no-align esc50-align; do
    for split in valid-clean valid-noisy; do
        /usr/bin/python3 -W error compact_pncc_cnn_sc.py validate --features-scp "exp/pncc-split/$split.scp" --phone-scores "exp/pncc-phone-4/$split/scores.npz" --word-scores "exp/pncc-word-1/$split/scores.npz" --model "exp/compact-pncc-cnn/$train/model.npz" --output "exp/compact-pncc-cnn/$train-$split"
    done
done
```

최고 결합의 CNN 학습을 새 출력 폴더에서 한 번 더 실행했다. 5.29초가 걸렸으며 최초 파일과 바이트 단위로 같았다. SHA-256은 `bb156fe9181894ba607e03b6e001bf1c32b50be09ff738f959cdd1e18194f9fd`다. 깨끗한 검증 WAV 6개를 별도 ID로 나열한 목록으로 `decode`를 실행해 정답 없이 6개 결과를 0.086초에 생성했다. 실행 로그와 모델, 재채점 결과, 모델별 측정 시간은 `exp/compact-pncc-cnn`에 있다.
