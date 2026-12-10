# ASR Final Project

잡음 환경의 영어 키워드 35개를 인식하는 GMM-HMM 프로젝트입니다. PNCC 특징, ESC-50 잡음 증강, 음소·단어 HMM 결합에 공개 테스트와 겹치는 녹음을 뺀 Speech Commands 추가 데이터를 더한 최종 모델은 공개 테스트에서 **439/525개(83.62%)**를 맞혔습니다. 기본 패키지(179/525개, 34.10%)보다 260개를 더 맞혔고, 모델 4개의 합계는 14,453,863바이트입니다.

12월 10일 미공개 평가 데이터 525개는 제출한 코드·모델에서 입력만 교체해 인식했고(8.74초), 결과 파일을 제출했습니다. 평가 데이터의 정답은 공개되지 않아 정확도는 공식 채점 결과를 기다리고 있습니다.

[최종 보고서 확인하기](report/scwar-results.md) · [실험 요약](experiments/summary.md) · [진행표](PROGRESS.md)

## 프로젝트 구성

```text
bjasr_sc/                  영어 35단어 인식
├── data/label/            음성 목록, 학습 음소열, 공개 테스트 정답
├── 01compute_features/   기준 MFCC 특징 추출
└── 03gmm_hmm/            PNCC 특징, GMM-HMM 학습·인식·평가
bjasr_pbw20/               한국어 20단어 실습 자료
experiments/               실험 설정, 측정값, 재현 명령
report/                    최종 Markdown 보고서, 그림, 검수 기록
presentation/              중간 발표 PDF
```

## 실행

Python 3와 NumPy만 사용합니다. 최종 인식은 `bjasr_sc/03gmm_hmm`에서 다음 명령 하나로 실행하며, WAV에서 PNCC 특징을 직접 계산합니다.

```bash
python3 -W error decode_pncc_variant_fusion_sc.py \
  --phone-model exp/final/std-phone-4mix.hmm --word-model exp/final/std-word-4mix.hmm \
  --variant delta-four --variant-phone exp/final/d4-phone-4mix.hmm \
  --variant-word exp/final/d4-word-4mix.hmm \
  --wav-scp ../data/label/test/wav.scp --output exp/eval
```

결과는 `exp/eval/result.txt`에 저장되고, 출력 폴더가 이미 있으면 멈춥니다. 최종 모델 4개(`exp/final/*.hmm`), 원본 WAV, 추가 데이터는 저장소에 포함하지 않습니다. 추가 데이터 구성과 누수 제거 방법은 [보고서 3.3절](report/scwar-results.md)에, 이전 최고 구성(422/525개)의 학습 명령은 [특징 변형 기록](experiments/pncc-feature-variants.md#명령과-자료)에 있습니다.

[과제 요건](FINAL_PROJECT.md) · [작업 규칙](AGENTS.md)
