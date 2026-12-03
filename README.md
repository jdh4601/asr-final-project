# ASR Final Project

잡음 환경의 영어 키워드 35개를 인식하는 GMM-HMM 프로젝트입니다. PNCC 특징과 ESC-50 잡음 증강을 적용한 최종 결합은 공개 테스트에서 **422/525개(80.38%)**를 맞혔습니다.

[최종 보고서 확인하기](report/scwar-results.md) · [한글 파일](report/scwar-results.hwp) · [실험 요약](experiments/summary.md) · [진행표](PROGRESS.md)

## 프로젝트 구성

```text
bjasr_sc/                  영어 35단어 인식
├── data/label/            음성 목록, 학습 음소열, 공개 테스트 정답
├── 01compute_features/   기준 MFCC 특징 추출
└── 03gmm_hmm/            PNCC 특징, GMM-HMM 학습·인식·평가
bjasr_pbw20/               한국어 20단어 실습 자료
experiments/               실험 설정, 측정값, 재현 명령
report/                    최종 Markdown·한글 보고서, 그림, 검수 기록
presentation/              중간 발표 PDF
```

## 실행

Python 3와 NumPy를 사용합니다. [최종 모델 재현 명령](experiments/pncc-feature-variants.md#명령과-자료)에서 학습과 평가 절차를 확인할 수 있습니다. 원본 WAV와 생성된 모델·특징은 별도로 준비합니다.

[과제 요건](FINAL_PROJECT.md) · [작업 규칙](AGENTS.md)
