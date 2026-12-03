# 영어 35단어 HMM 잡음 증강 실험

2026-12-03 · 공통 코드 기준 `7b5ba44` · macOS 26.7.3 (Apple M4 Pro), Python 3.9.6, NumPy 2.0.2

## 실험 조건

- 수업용 학습 음성 1,050개와 공개 테스트 525개. 기본 MFCC에 Δ·ΔΔ를 추가하고 발화별 CMVN을 적용했다. 음소당 3상태, 각 혼합 단계(1→2→4) 10회, 기존 발음 사전을 사용했다.
- 원본 1,050개를 각각 한 번 더 사용하여 학습 2,100개로 맞췄다. 반복 대조군은 원본 특징을 참조했고, 증강군은 원본마다 잡음 복사본 하나를 추가했다. 테스트 음성에는 변환을 더하지 않았다.
- 증강군은 시드 42로 발화별 15·20·25 dB 중 하나를 골랐다. 발화 전체에서 DC를 제거한 RMS를 기준으로 잡음을 스케일했다. 합성군은 주파수에 따라 에너지가 감소하는 가우시안 잡음에 느린 크기 변화를 추가했다.
- 녹음 잡음은 [ESC-50](https://github.com/karolpiczak/ESC-50/tree/33c8ce9eb2cf0b1c2f8bcf322eb349b6be34dbb6) fold 1에서 청소기, 시계 초침, 키보드, 비 소리를 각 4개 사용했다. 분류마다 파일명순으로 원본 Freesound 클립 ID가 서로 다른 앞 4개를 골랐다. 소스별 라이선스·저자 표기는 [ESC-50 LICENSE](https://github.com/karolpiczak/ESC-50/blob/33c8ce9eb2cf0b1c2f8bcf322eb349b6be34dbb6/LICENSE)에 있다. 수업 테스트의 잡음 소스는 확인되지 않았다.
- FFmpeg 8.1로 원 녹음을 16 kHz 모노 PCM16으로 변환했다. 무음 창은 다시 추출했다. 파일별 SHA-256은 `augmentation.json`에, 발화별 잡음 출처·시작 위치·SNR은 `augmentation.tsv`에 보관했다. ESC-50 음원은 Git에 포함하지 않았다.

## 실행 명령

`bjasr_sc/03gmm_hmm`에서 기본 MFCC와 `exp/data/train/text_int`를 준비한 뒤 실행한다.

```sh
OPENBLAS_NUM_THREADS=1 /usr/bin/python3 -u run_feature_experiment_sc.py --name common-4mix --steps delta2,cmvn --mixtures 4 --workers 4
OPENBLAS_NUM_THREADS=1 /usr/bin/python3 -u run_noise_augmentation_sc.py --name clean-repeat --control --workers 3
OPENBLAS_NUM_THREADS=1 /usr/bin/python3 -u run_noise_augmentation_sc.py --name colored-15-20-25 --workers 4
```

아래 파일을 위 ESC-50 리비전의 `audio/`에서 받아 `noise/original`에 두고 실행한다. 선택 및 학습 시 파일 순서는 아래와 같다.

```text
1-100210-A-36.wav
1-137-A-32.wav
1-17367-A-10.wav
1-19840-A-36.wav
1-19872-A-36.wav
1-21189-A-10.wav
1-21934-A-38.wav
1-21935-A-38.wav
1-26222-A-10.wav
1-29561-A-10.wav
1-35687-A-38.wav
1-42139-A-38.wav
1-46744-A-36.wav
1-53501-A-32.wav
1-61212-A-32.wav
1-62594-A-32.wav
```

```sh
mkdir -p noise/pcm16
set --
for asr_audio in noise/original/*.wav; do
    asr_pcm="noise/pcm16/$(basename "$asr_audio")"
    ffmpeg -nostdin -hide_banner -loglevel error -i "$asr_audio" -ac 1 -ar 16000 -c:a pcm_s16le "$asr_pcm"
    set -- "$@" --noise-wav "$asr_pcm"
done
OPENBLAS_NUM_THREADS=1 /usr/bin/python3 -u run_noise_augmentation_sc.py --name esc50-15-20-25-v2 --workers 3 "$@"
```

어댑터 `run_noise_augmentation_sc.py`는 OpenAI Codex 도움으로 작성했다. 과제 패키지의 MFCC와 팀의 특징 후처리·학습·인식 실행기를 재사용한다.

## 측정 결과

| 조건 (4혼합) | 이번 학습 발화 | 정답 | 정확도 | 모델 크기(B) | 특징 처리(초) | 인식(초) | 전체(초) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 기본 학습 | 1,050 | 365/525 | 69.52% | 2,167,330 | 0.47 | 97.55 | 499.21 |
| 깨끗한 음성 반복 | 2,100 | 365/525 | 69.52% | 2,168,003 | 0.52 | 63.84 | 1100.87 |
| 합성 유색 잡음 | 2,100 | 374/525 | 71.24% | 2,167,330 | 3.94 | 59.42 | 917.47 |
| ESC-50 환경음 | 2,100 | 377/525 | 71.81% | 2,167,258 | 4.99 | 63.07 | 1048.26 |

반복 대조군과 기본 학습은 525개 예측이 모두 일치했다. 반복 대조군보다 유색 잡음은 9개, ESC-50은 12개를 더 맞혔다. ESC-50 4혼합은 기존 8혼합(378/525)보다 정답이 1개 적었고 모델 크기는 약 절반이었다. 전체 525개 발화 ID의 누락·중복이 없고 원본 `eval.py`와 독립 검산의 정답 수가 일치했다. 이번 시간은 여러 실험이 실행되는 동안의 경과 시간이다. 후속 측정은 한 번에 한 실험을 워커 1개로 실행한다.

로컬 보관 위치는 `bjasr_sc/03gmm_hmm/exp/robustness-dec03/<실험명>/`이다. `final.hmm`, `result.txt`, `evaluation.log`, `run.log`, 실행 요약을 보관했다.

| 실험 ID | 최종 모델 SHA-256 |
| --- | --- |
| `common-4mix` | `06d85c875f82169a29730c200fb3d75061603f14f55fea53ed3e3c8c37ff5b2f` |
| `clean-repeat` | `dc5d7b0aa639463df1d9876cda845103d3521ed175b321b89bcd34debb292d3b` |
| `colored-15-20-25` | `10dee4677b77e2b6b18116febc249d6ab89673ef5fc162e8e9e7f9386f51a70b` |
| `esc50-15-20-25-v2` | `b2e4fdb0c32191c429c4dfca74af1ed6fccbbc7f5ff11b12d7c02a1830a2a391` |
