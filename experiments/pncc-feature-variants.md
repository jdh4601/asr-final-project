# PNCC 특징 변형과 주파수 워핑

2026-12-03 · [기준 PNCC 실험](pncc.md) · [화자 분리와 검증 잡음 출처](word-hmm.md)

## 고정 입력과 모델

기존 학습 840개, 화자 분리 검증 210개, 같은 210개를 ESC-50 fold 2로 20 dB에 섞은 잡음 검증을 사용했다. 시드·잡음 SHA-256·잡음 위치로 복원한 파형마다 기존 MFCC 특징과 원소 단위 동등성을 확인했다. 학습에 새 음성과 잡음을 넣지 않았다. 모든 특징은 25 ms 창, 10 ms 이동, 기존 39차원 동적 특징 및 발화 단위 CMVN을 썼다. 특징 변형마다 기존 3상태 음소 4혼합과 8상태 단어 1혼합을 학습하고 혼합 단계마다 10회 반복했다.

조합은 각 모델의 35개 Viterbi 점수를 프레임 수로 나눈 뒤 발화별로 표준화해 비교했다. 자체 결합은 음소:단어 75:25다. 기존 PNCC 결합과의 혼합은 50:50이며, 후보 전체 결합과 후보 음소만 사용한 두 조건을 시험했다. 기준 169/210 깨끗한 검증을 유지하고 잡음 검증에서 최소 4개 더 맞히는 조건을 공개 후보 기준으로 삼았다.

## 초기 특징 다섯 가지

| 특징 | 처리 |
| --- | --- |
| 지수 1/3 | PNCC 잡음 억제 및 시간 마스킹을 유지하고 압축 지수를 1/15에서 1/3으로 변경 |
| 시간 마스킹 제거 | 5프레임 중기 파워에서 기존 비대칭 하한을 빼고 중기 파워의 5%로 바닥을 제한. 대역 ±4개 평균 가중치와 1/15 압축 유지 |
| RASTA | gammatone 채널 파워를 채널 평균의 0.1%에서 제한한 로그로 바꾸고, FIR 탭 `[-.2,-.1,0,.1,.2]`와 IIR 극 0.94의 대역통과 필터를 적용한 뒤 DCT |
| Wiener 근사 | 총 파워가 낮은 20% 프레임 평균을 채널별 잡음으로 추정. 이득 `max(1-잡음/관측,0.08)`의 제곱을 채널 파워에 곱하고 1/3 압축 |
| PCEN | 채널 파워에 지수 이동 평균 `s=.025`를 적용하고 이득 지수 0.98, 오프셋 2, 압축 지수 0.5, `epsilon=1e-6` 사용. gammatone 파워를 발화 평균으로 먼저 정규화하고 첫 프레임을 이동 평균 초기값으로 사용 |

제안 논문의 전체 처리 대신 필터·이득 단계만 재사용한 조건이다. [Kim·Stern, PNCC](https://www.cs.cmu.edu/~robust/Papers/KimStern16.pdf) · [Hermansky·Morgan, RASTA](https://doi.org/10.1109/89.326616) · [Boll, 스펙트럼 차감](https://doi.org/10.1109/TASSP.1979.1163209) · [Wang 외, PCEN Eq. 1–2](https://research.google.com/pubs/archive/45911.pdf#page=2)

각 셀은 같은 검증 210개에 대한 **깨끗한 / 잡음** 정답 수다.

| 특징 | 음소 | 단어 | 자체 결합 | PNCC + 자체 결합 | PNCC + 음소 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 기준 PNCC | 165 / 153 | 149 / 135 | 169 / 159 | — | — |
| 지수 1/3 | 131 / 131 | 83 / 72 | 138 / 132 | 165 / 161 | 161 / 157 |
| 시간 마스킹 제거 | 166 / 154 | 147 / 123 | 174 / 160 | 175 / 160 | 169 / 160 |
| RASTA | 150 / 140 | 90 / 78 | 149 / 144 | 164 / 159 | 164 / 157 |
| Wiener 근사 | 143 / 130 | 87 / 74 | 146 / 134 | 170 / 159 | 166 / 154 |
| PCEN | 106 / 86 | 49 / 38 | 100 / 79 | 160 / 147 | 152 / 143 |

자체 결합 기준 시간 마스킹 제거는 잡음 검증에서 9개를 새로 맞히고 8개를 놓쳤다. 기준 PNCC와 섞으면 4개를 새로 맞히고 3개를 놓쳤다. 마스킹 제거의 잡음 top-3는 188/210으로 기준 184/210보다 높았으나 잡음 top-1은 +1이었다. PCEN 수치는 재현한 특정 설정과 gammatone·DCT·HMM 조합에 대한 관측이다.

| 특징 | 모델 바이트, 음소 / 단어 | 학습 초, 음소 / 단어 | 인식 초, 깨끗한→잡음 음소 / 단어 |
| --- | --- | --- | --- |
| 지수 1/3 | 2,168,314 / 1,322,861 | 14.72 / 3.12 | 0.34→0.33 / 0.16→0.15 |
| 시간 마스킹 제거 | 2,167,535 / 1,317,669 | 15.35 / 3.08 | 0.37→0.36 / 0.16→0.15 |
| RASTA | 2,167,630 / 1,320,661 | 15.26 / 3.15 | 0.36→0.36 / 0.16→0.15 |
| Wiener 근사 | 2,168,720 / 1,322,215 | 14.89 / 3.06 | 0.34→0.34 / 0.16→0.15 |
| PCEN | 2,168,953 / 1,325,406 | 15.19 / 3.21 | 0.36→0.35 / 0.16→0.15 |

## VTLN 방식 주파수 워핑

기준 PNCC 840개로 학습한 두 HMM을 재사용했다. 0 Hz와 Nyquist를 고정하고 5 kHz 절점을 비율만큼 옮기는 단조 구간 선형 사상으로 gammatone 파워 응답을 선형 보간했다. 각 필터의 파워 응답을 합계 1로 다시 맞췄다. 원래 파형의 길이와 프레임 배치는 고정했다. 모델마다 후보별 warp 최대 또는 평균 점수를 먼저 구한 뒤 표준화해 75:25 결합했다. 발화당 하나의 warp를 선택하는 조건은 음소 모델의 후보 최대 점수를 비교했다. ±5%는 `{.95,1,1.05}`, ±10%는 `{.9,.95,1,1.05,1.1}`다. [Lee·Rose, VTLN](https://doi.org/10.1109/89.661477)

| 결합 | 깨끗한 / 210 | 잡음 / 210 | 잡음 새 정답 / 기존 정답 손실 |
| --- | ---: | ---: | ---: |
| 기준 1.00 | 169 | 159 | 0 / 0 |
| ±5% 최대 | 167 | 162 | 4 / 1 |
| ±5% 평균 | 169 | 160 | 1 / 0 |
| ±5% 발화당 한 개 선택 | 169 | 156 | 3 / 6 |
| ±10% 최대 | 169 | 162 | 9 / 6 |
| ±10% 평균 | 167 | 160 | 1 / 0 |
| ±10% 발화당 한 개 선택 | 166 | 161 | 9 / 7 |

검증 모델 파일 합계 3,485,573바이트, 추가 학습과 파일은 0개다. 전체 5개 warp의 특징 추출·인식·7개 조건 채점 시간은 깨끗한 검증 5.57초, 잡음 검증 6.05초다. 잡음 시간에는 파형 복원·검산이 포함된다. 기준 warp의 169/159가 기존 결과를 재현했다.

같은 워핑을 기존 4혼합 음소 모델 대신 속도 증강 또는 ESC-50 증강 음소 모델을 쓴 결합에도 적용했다. 잡음 검증이 각 증강 기준보다 2개 이상 개선되면 공개 후보로 검토할 조건이었다. 두 증강에서 가장 높은 잡음 정답 수는 기준과 같았다. 아래는 깨끗한 / 잡음 정답 수다.

| 결합 | 속도 증강 | ESC-50 증강 |
| --- | ---: | ---: |
| 기준 1.00 | 176 / 164 | 173 / 166 |
| ±5% 최대 | 175 / 164 | 167 / 164 |
| ±5% 평균 | 175 / 164 | 172 / 164 |
| ±5% 발화당 한 개 선택 | 174 / 164 | 169 / 166 |
| ±10% 최대 | 176 / 164 | 167 / 166 |
| ±10% 평균 | 173 / 162 | 173 / 162 |
| ±10% 발화당 한 개 선택 | 176 / 163 | 169 / 163 |

속도 증강의 두 모델은 합계 3,486,292바이트로 깨끗한 / 잡음 검증이 5.60 / 6.25초였다. ESC-50 증강의 두 모델은 3,485,397바이트로 5.59 / 6.22초였다. 워핑은 세 기준 모두 공개 채점으로 넘기지 않았다.

## PNCC 압축과 마스킹을 유지한 특징 변형

초기 조건에서 압축과 마스킹을 크게 바꿀 때 정확도가 낮아져, 다음 세 조건은 1/15 압축과 기존 마스킹을 유지했다. 저역 확장은 첫 gammatone 중심을 200 Hz에서 80 Hz로 옮기고 40개 대역을 같은 ERB 기준으로 다시 배치했다. 긴 델타는 Δ와 ΔΔ의 회귀 반창을 각각 2프레임에서 4프레임으로 늘렸다. 분위수 제한은 기존 동적 특징을 차원별 발화의 5·95 백분위 안으로 잘라 CMVN에서 극단값의 영향을 줄였다. 각 셀은 깨끗한 / 잡음 정답 수다.

| 특징 | 음소 | 단어 | 자체 결합 | PNCC + 자체 결합 | PNCC + 음소 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 기준 PNCC | 165 / 153 | 149 / 135 | 169 / 159 | — | — |
| 저역 확장 | 162 / 156 | 149 / 133 | 169 / 158 | 170 / 162 | 167 / 162 |
| 긴 델타 | 163 / 159 | 148 / 143 | 167 / 160 | 174 / 162 | 172 / 162 |
| 분위수 제한 | 167 / 157 | 154 / 139 | 170 / 161 | 169 / 163 | 167 / 162 |

분위수 제한의 자체 결합을 기준과 섞었을 때 잡음에서 6개를 새로 맞히고 2개를 놓쳤다. 깨끗한 검증을 유지하면서 잡음 검증이 4개 올라 기준을 통과했다.

| 특징 | 모델 바이트, 음소 / 단어 | 학습 초, 음소 / 단어 | 인식 초, 깨끗한→잡음 음소 / 단어 |
| --- | --- | --- | --- |
| 저역 확장 | 2,167,777 / 1,317,545 | 15.20 / 3.11 | 0.37→0.37 / 0.16→0.15 |
| 긴 델타 | 2,167,466 / 1,316,582 | 14.99 / 3.07 | 0.37→0.36 / 0.15→0.15 |
| 분위수 제한 | 2,167,629 / 1,317,274 | 15.09 / 3.06 | 0.36→0.36 / 0.15→0.15 |

기존 PNCC 결합의 음소를 속도 증강 또는 ESC-50 증강으로 교체한 뒤 같은 비교를 수행했다. 추가 특징과의 50:50 조합에서 깨끗한 검증이 2개 이내 감소하고 잡음 검증이 2개 이상 개선된 후보를 비교했다. 추가 특징 자체의 정답 수와 파일 크기는 위 표들과 같다.

| 섞은 특징 | 속도 + 자체 결합 | 속도 + 음소 | ESC-50 + 자체 결합 | ESC-50 + 음소 |
| --- | ---: | ---: | ---: | ---: |
| 각 증강 결합 기준 | 176 / 164 | — | 173 / 166 | — |
| 지수 1/3 | 167 / 160 | 168 / 158 | 164 / 161 | 162 / 160 |
| 시간 마스킹 제거 | 176 / 163 | 177 / 162 | 175 / 168 | 173 / 165 |
| RASTA | 169 / 161 | 167 / 159 | 166 / 161 | 166 / 160 |
| Wiener 근사 | 171 / 158 | 166 / 155 | 169 / 160 | 167 / 157 |
| PCEN | 162 / 147 | 159 / 141 | 162 / 149 | 154 / 145 |
| 저역 확장 | 173 / 162 | 173 / 162 | 170 / 164 | 169 / 165 |
| 긴 델타 | 175 / 163 | 171 / 162 | **177 / 169** | 173 / 165 |
| 분위수 제한 | 173 / 164 | 172 / 165 | 173 / 166 | 169 / 166 |

ESC-50 증강과 긴 델타 결합은 잡음에서 8개를 새로 맞히고 5개를 놓쳤다. 조건을 통과한 두 구성 중 두 검증 점수가 가장 높아 이 조합으로 고정했다. 속도 증강의 최고 잡음 개선은 +1이었다. 학습 음성은 각 특징 변형에 원본 1,050개를 사용했다. ESC-50 표준 PNCC 음소 모델은 별도 실험에서 원본과 fold 1 잡음 혼합 음성을 1,050개씩 학습한 모델이다. 긴 델타 쪽은 두 모델을 제공 원본으로만 학습했다. [ESC-50 학습 잡음과 모델](pncc-noise-augmentation.md) · [속도 증강](pncc-speed.md)

## 공개 테스트와 무라벨 재현

두 후보 모두 모델별 점수를 발화별로 표준화했다. 표준 PNCC와 변형 PNCC의 음소·단어 점수를 각각 37.5%, 12.5%로 합쳤다. 표준 PNCC 쪽은 분위수 제한 후보에서 깨끗한 학습 음소를 쓰고 긴 델타 후보에서 ESC-50 증강 음소를 썼다. 설정을 고정해 무라벨 예측을 생성한 뒤 별도 디렉터리에서 원본 `eval.py`로 채점했다.

| 조합 | 정답 / 525 | 정확도 | 모델 합계(B) | 특징 / 인식 / 전체(초) |
| --- | ---: | ---: | ---: | ---: |
| 일반 PNCC + 분위수 제한 PNCC | 413 | 78.67% | 6,971,376 | 1.68 / 3.87 / 5.58 |
| ESC-50 증강 음소 포함 PNCC + 긴 델타 PNCC | **422** | **80.38%** | 6,968,743 | 1.59 / 3.85 / 5.47 |

408개를 맞힌 기존 PNCC 결합과 비교하면 분위수 제한 조합은 15개를 새로 맞히고 10개를 놓쳤다. 긴 델타 조합은 23개를 새로 맞히고 9개를 놓쳐 14개 늘었다. 둘의 예측 단어 변경은 각각 44개와 63개였다. 긴 델타 조합이 80% 목표 420개를 2개 넘겼다.

| 새로 학습한 전체 모델 | 바이트 | 학습(초) | SHA-256 |
| --- | ---: | ---: | --- |
| 분위수 제한 음소 4혼합 | 2,168,218 | 18.81 | `6ed87685902e5055ebbd2342e94e51cacd118d59001a9a9371ee24f4283b64f7` |
| 분위수 제한 단어 1혼합 | 1,317,393 | 3.81 | `158b187b8ca657ce25ccd1c569562a02501c968d391c48d2fb376a12f9112a17` |
| 긴 델타 음소 4혼합 | 2,167,145 | 18.66 | `f4e1e67af1bc625906cd1ee7ae26b7d09356a6efabcf5903396929e9d0f4ac46` |
| 긴 델타 단어 1혼합 | 1,316,556 | 3.82 | `2051f6644a877b1bbc34a157d488885dcdb2ee3005009713a1f146682211a64b` |

긴 델타 조합은 ESC-50 증강 음소 모델 2,166,991바이트(`2a40b566f94056f8f518b71a4b3450fc870882992b8ea02220a2297308b6e876`), 기본 PNCC 단어 1,318,051바이트(`fe09e314f938cf4e2d47ce222fe643699b36a64e598ddca13597c3bee6d5aa2f`)를 함께 사용했다. [기본 PNCC 모델 해시](pncc.md) · [증강 모델 해시](pncc-noise-augmentation.md)

공개 실행과 독립적으로 새 임시 디렉터리에 코드, 발음 사전, 음소 목록, 모델, WAV 목록만 넣고 같은 상대 경로로 WAV를 연결했다. `test_label.txt`가 없는 상태에서 분위수 제한 5.51초와 긴 델타 5.63초에 각각 525개를 다시 인식했으며, 두 결과 파일이 각각 바이트 단위로 일치했다. WAV 목록과 출력의 525개 대응은 순서까지 일치했다. 긴 델타 결과 SHA-256은 `1798f41c7a00edd1ec26190f6f24901eb1b9e656aff6ce4042a7c72c16d6ea06`, 분위수 제한은 `4b9d79b9bc3ccec7dc30c6572d579c8e0667f2e02d68fbbb5893620b98b38521`이다.

## 명령과 자료

`bjasr_sc/03gmm_hmm`에서 arm64 macOS, `/usr/bin/python3` 3.9.6, NumPy 2.0.2를 사용했다. 각 학습은 워커 1개와 수치 라이브러리 스레드 1개로 실행했다. 초기 준비는 5.18초였다. 최초 셸은 백그라운드 작업의 nice 변경이 제한되어 경고를 냈으며, 학습 10개 모두 요약과 점수 파일을 생성했다. 명령은 `BG_NICE`를 끄고 양쪽 자식의 종료를 확인한다.

```sh
unsetopt BG_NICE
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
experiment_root=exp/pncc-feature-variants
/usr/bin/python3 -W error prepare_pncc_variants_sc.py --output "$experiment_root"
for variant in power-third no-mask rasta wiener pcen; do
  /usr/bin/python3 -W error run_word_hmm_sc.py --unit phone --mixtures 4 --train-scp "$experiment_root/$variant/train.scp" --validation "$experiment_root/$variant" --output "$experiment_root/$variant/phone" > "$experiment_root/$variant/phone.log" &
  phone_job=$!
  /usr/bin/python3 -W error run_word_hmm_sc.py --unit word --states 8 --mixtures 1 --train-scp "$experiment_root/$variant/train.scp" --validation "$experiment_root/$variant" --output "$experiment_root/$variant/word" > "$experiment_root/$variant/word.log" &
  word_job=$!
  wait "$phone_job"
  wait "$word_job"
done
/usr/bin/python3 -W error select_pncc_variants_sc.py --root "$experiment_root"
/usr/bin/python3 -W error probe_pncc_warp_sc.py --phone-model exp/pncc-phone-4/4mix.hmm --word-model exp/pncc-word-1/1mix.hmm --output exp/pncc-frequency-warp
```

정밀 변형에서는 출력 경로를 `exp/pncc-feature-refinements`로 정하고 준비 명령에 `--variants low-80 delta-four clipped`를 넣는다. 위 학습 반복문도 같은 세 변형으로 실행한다. 준비 시간은 7.00초였다. 저장 점수 비교는 계열과 기준에 따라 0.016–0.022초였다.

```sh
for condition in speed noise; do
  if [[ "$condition" == "speed" ]]; then
    reference=exp/pncc-speed-augmented/phone-4
  else
    reference=exp/pncc-augmentation-esc50-phone-4
  fi
  for family in variants refinements; do
    /usr/bin/python3 -W error select_pncc_variants_sc.py \
      --root "exp/pncc-feature-$family" --base-phone "$reference" \
      --output "exp/pncc-feature-$family/validation-$condition.json"
  done
  /usr/bin/python3 -W error probe_pncc_warp_sc.py --phone-model "$reference/4mix.hmm" \
    --word-model exp/pncc-word-1/1mix.hmm --output "exp/pncc-frequency-warp-$condition"
done

for variant in clipped delta-four; do
  experiment_root="exp/pncc-feature-refinements/$variant"
  /usr/bin/python3 -W error run_word_hmm_sc.py --unit phone --mixtures 4 \
    --train-scp "$experiment_root/train-all.scp" --output "$experiment_root/full-phone"
  /usr/bin/python3 -W error run_word_hmm_sc.py --unit word --states 8 --mixtures 1 \
    --train-scp "$experiment_root/train-all.scp" --output "$experiment_root/full-word"
done

/usr/bin/python3 -W error decode_pncc_variant_fusion_sc.py \
  --phone-model exp/pncc-full-phone-4/4mix.hmm --word-model exp/pncc-full-word-1/1mix.hmm \
  --variant clipped --variant-phone exp/pncc-feature-refinements/clipped/full-phone/4mix.hmm \
  --variant-word exp/pncc-feature-refinements/clipped/full-word/1mix.hmm \
  --wav-scp ../data/label/test/wav.scp --output exp/pncc-clipped-public

/usr/bin/python3 -W error decode_pncc_variant_fusion_sc.py \
  --phone-model exp/pncc-augmentation-esc50-full-phone-4/4mix.hmm \
  --word-model exp/pncc-full-word-1/1mix.hmm --variant delta-four \
  --variant-phone exp/pncc-feature-refinements/delta-four/full-phone/4mix.hmm \
  --variant-word exp/pncc-feature-refinements/delta-four/full-word/1mix.hmm \
  --wav-scp ../data/label/test/wav.scp --output exp/pncc-delta-four-noise-public
```

로컬 준비·검증 요약은 `exp/pncc-feature-{variants,refinements}`와 `exp/pncc-frequency-warp*`에 있다. 공개 예측·채점·쌍별 비교는 `exp/pncc-clipped-public`과 `exp/pncc-delta-four-noise-public`에 보관했다. 무라벨 실행 시간과 해시는 `exp/pncc-feature-refinements/{clipped,delta-four}/replay-summary.json`에 있다.

OpenAI Codex 도움으로 `prepare_pncc_variants_sc.py`, `select_pncc_variants_sc.py`, `probe_pncc_warp_sc.py`, `decode_pncc_variant_fusion_sc.py`를 추가했다. 기존 특징 후처리, 검증 파형 복원, HMM 학습·디코딩을 재사용했다. 최종 후보 디코더 SHA-256은 `301f630bbf5b30f2fdaed5929047a843ed0d01f9abad31b16af6e07dc0af48b1`이다.
