# PNCC 음소 혼합 수와 단어 모델 증강

2026-12-03 · [PNCC 기준](pncc.md) · [잡음 증강](pncc-noise-augmentation.md) · [속도 증강](pncc-speed.md)

검증은 기존 학습 840개, 화자 분리 검증 210개, 동일 발화에 ESC-50 fold 2를 20 dB로 섞은 잡음 조건을 사용했다. 기존 39차원 PNCC 특징과 학습기를 사용했다. 음소 혼합 8개는 깨끗한 4혼합 및 ESC-50 fold 1 증강 4혼합에서 시작해 10회 추가 학습했다. 단어 모델은 8상태·1혼합·10회로 고정하고 같은 증강의 원본 포함 학습 특징을 재사용했다.

| 새 검증 모델 | 학습 행 | 단독 깨끗한 / 잡음 정답 / 210 | 모델(B) | 학습(초) | 인식(초), 깨끗한 / 잡음 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 원본 음소 8혼합 | 840 | 166 / 157 | 4,294,418 | 11.23 | 0.71 / 0.71 |
| ESC-50 음소 8혼합 | 1,680 | 167 / 161 | 4,292,926 | 22.44 | 0.71 / 0.71 |
| ESC-50 단어 1혼합 | 1,680 | 153 / 143 | 1,317,844 | 6.12 | 0.16 / 0.15 |
| 속도 단어 1혼합 | 2,520 | 144 / 139 | 1,318,471 | 9.13 | 0.15 / 0.14 |

발화별 표준화 점수를 음소 75%, 단어 25%로 결합했다. 표의 각 칸은 깨끗한 정답 / 잡음 정답이다. 원본 단어보다 두 개 이상 잡음 정답이 늘고 깨끗한 정답 손실이 두 개 이내인 후보 중 잡음 정답이 가장 높은 조합을 공개 평가로 넘겼다.

| 음소 모델 | 기존 단어 | ESC-50 단어 | 속도 단어 |
| --- | ---: | ---: | ---: |
| 원본 4혼합 | 169 / 159 | 169 / 163 | 167 / 159 |
| 원본 8혼합 | 172 / 159 | 172 / 166 | 167 / 162 |
| ESC-50 4혼합 | 173 / 166 | **171 / 168** | 170 / 163 |
| ESC-50 8혼합 | 168 / 166 | 168 / 166 | 166 / 163 |
| 속도 4혼합 | 176 / 164 | 175 / 162 | 173 / 160 |

별도로 기존 해당 음소/단어 지분은 75:25로 유지하고, 지분 안에서 증강 종류를 나눠 저장된 검증 점수를 비교했다. 신규 모델 학습은 없었다. 80% 목표를 다른 실험에서 달성해 이 표의 앙상블 후보는 공개 테스트로 넘기지 않았다.

| ESC-50 : 속도 음소 | 기존 : ESC-50 단어 | 깨끗한 / 잡음 정답 |
| --- | --- | ---: |
| 1:0 | 0:1 | 171 / 168 |
| 1:0 | 1:1 | 173 / 167 |
| 1:1 | 0:1 | 173 / 168 |
| 1:1 | 1:1 | 174 / 169 |
| 2:1 | 0:1 | 173 / 170 |
| 2:1 | 1:1 | 173 / 170 |

## 고정 공개 결과

ESC-50 음소 4혼합 및 ESC-50 단어 1혼합의 **75:25 결합은 417/525(79.43%)**였다. 기존 408/525 대비 26개를 새로 맞히고 17개를 놓쳤다. 예측은 72개에서 바뀌었다. 증강 음소 모델은 기존 실험의 전체 학습 모델을 그대로 썼다. 약 7.65초 동안 학습한 새 단어 모델에는 원본 1,050개와 ESC-50 증강 1,050개를 썼다. 새 외부 데이터 추가는 없었다.

| 전체 학습 모델 | 바이트 | SHA-256 |
| --- | ---: | --- |
| ESC-50 음소 | 2,166,991 | `2a40b566f94056f8f518b71a4b3450fc870882992b8ea02220a2297308b6e876` |
| ESC-50 단어 | 1,318,171 | `a42f2f806a2c935de642201d6effb49a58679f2dfaa0cda57648d263130a0b7b` |
| 합계 | 3,485,162 | |

특징 0.84초, 인식 1.95초, 전체 2.81초였다. 원본 `eval.py`와 독립 발화 ID별 채점이 일치했다. 결과 파일 SHA-256은 `9749436600988016f4c4968e700f81bf8490f3a1559e1b6aa17aaeef38caad42`이다. 결과 파일과 무라벨 재실행 근거는 `exp/pncc-esc50-phone-word-public`에 있다.

## 실행 명령

`bjasr_sc/03gmm_hmm`에서 /usr/bin/python3 3.9.6, NumPy 2.0.2, macOS arm64, 학습별 워커 1개를 사용했다. 검증 학습은 서로 독립인 경우 병렬 실행했다. 입력의 준비는 위 세 실험 기록을 따른다. 검증 결과 JSON은 `exp/pncc-model-capacity-comparison.json`과 `exp/pncc-word-ensemble-screen.json`에 있다. 생성한 검증 점수에서 발화 ID·단어 순서·프레임 수가 같은 것을 확인하고 위 가중합을 계산했다.

```sh
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
/usr/bin/python3 -W error run_word_hmm_sc.py --unit phone --mixtures 8 --model exp/pncc-phone-4/4mix.hmm --train-scp exp/pncc-split/train.scp --validation exp/pncc-split --output exp/pncc-clean-phone-8
/usr/bin/python3 -W error run_word_hmm_sc.py --unit word --states 8 --mixtures 1 --train-scp exp/pncc-speed-augmented/train.scp --validation exp/pncc-split --output exp/pncc-speed-word-1
/usr/bin/python3 -W error run_word_hmm_sc.py --unit word --states 8 --mixtures 1 --train-scp exp/pncc-augmentation-esc50/feats/train/feats.scp --validation exp/pncc-split --output exp/pncc-esc50-word-1
(
    experiment_src=$PWD
    experiment_overlay=$(mktemp -d /tmp/asr-esc8.XXXXXX)
    mkdir -p "$experiment_overlay/exp/data/train"
    ln -s "$experiment_src/exp/pncc-augmentation-esc50/text_int" "$experiment_overlay/exp/data/train/text_int"
    ln -s "$experiment_src/exp/data/train/phone_list" "$experiment_overlay/exp/data/train/phone_list"
    ln -s "$experiment_src/sc35.dic" "$experiment_overlay/sc35.dic"
    cd "$experiment_overlay"
    /usr/bin/python3 -W error "$experiment_src/run_word_hmm_sc.py" --unit phone --mixtures 8 --model "$experiment_src/exp/pncc-augmentation-esc50-phone-4/4mix.hmm" --train-scp "$experiment_src/exp/pncc-augmentation-esc50/feats/train/feats.scp" --validation "$experiment_src/exp/pncc-split" --output "$experiment_src/exp/pncc-esc50-phone-8"
)
/usr/bin/python3 -W error run_word_hmm_sc.py --unit word --states 8 --mixtures 1 --train-scp exp/pncc-augmentation-esc50-full/feats/train/feats.scp --output exp/pncc-esc50-full-word-1
/usr/bin/python3 -W error decode_pncc_fusion_sc.py --phone-model exp/pncc-augmentation-esc50-full-phone-4/4mix.hmm --word-model exp/pncc-esc50-full-word-1/1mix.hmm --wav-scp ../data/label/test/wav.scp --output exp/pncc-esc50-phone-word-public
```

실험 실행과 검증 점수 계산은 OpenAI Codex 도움으로 수행했다. 학습·추론 코드는 기존 스크립트를 재사용했다.
