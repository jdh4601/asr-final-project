# 기말 프로젝트 진행표

**마지막 갱신 2026-12-10** · [과제 요건과 제출물 명세](FINAL_PROJECT.md)

| 단계 | 완료 | 현재 상태와 다음 작업 |
|---|---:|---|
| 11월 25일 중간 발표 준비 | 8/8 | 팀 구성·역할 분담, 비교 실험, 발표 자료 준비 완료. 실제 발표·LMS 제출 여부는 미확인. |
| 12월 9일 23:59 결과물 제출 | 9/10 | 추가 데이터 모델로 최종 **439/525(83.62%)**. 제출 ZIP·보고서·실행 설명서·카피킬러 결과를 제출했다(사용자 확인, `~/Downloads/jeong202201313/`). 보고서의 한컴 실제 쪽 수만 미확인이다. [보고서 Markdown](report/scwar-results.md) |
| 12월 10일 18:00~20:00 미공개 평가 | 5/5 | 제출 폴더에서 입력만 교체해 인식(8.74초), `jeong202201313_result.txt`를 20:00 전에 제출했다(사용자 확인). 평가 정답이 없어 정확도는 미확인이며 공식 채점 결과를 기다린다. 재현 대비로 `~/Downloads/jeong202201313/scwar_submit/`를 그대로 보존한다. |

완료 수는 아래에서 체크한 항목 수다. 일부만 확인된 항목에는 남은 조건을 적는다.

### 초기 준비와 중간 발표 전

- [x] 기말용 `bjasr_sc` 패키지를 확보한다. — [기말용 패키지](bjasr_sc/)로 영어 35단어 학습·평가를 완료했다. [실험 기록](experiments/midterm-mixtures.md)
- [x] 팀장과 제출 팀명을 정한다. — 2026-11-23 팀에서 확정했다고 확인했다.
- [x] 팀원별 역할을 정한다. — 2026-11-23 팀에서 역할 분담을 마쳤다고 확인했다.
- [x] 실제 배포 파일명과 `wav.scp` 등 경로를 확인한다. — 학습 1,050개와 테스트 525개의 경로가 모두 존재한다. 실제 인식기는 [06_recognize_kr_sc.py](bjasr_sc/03gmm_hmm/06_recognize_kr_sc.py)다.
- [x] 기본 실행 전체를 완료하고 34.10% 참고치와 비교한다. 다르면 설정·데이터 차이를 기록한다. — 로컬 기본 모델도 179/525개(34.10%)를 맞혔다.
- [x] 기본 결과 파일, 평가 로그, 모델 크기, 실행 시간을 보관한다. — 결과 파일·평가 로그의 로컬 위치와 측정값은 [실험 기록](experiments/midterm-mixtures.md)에 있다.
- [x] 개선 1–2개와 원리·실험 결과를 준비한다. 이는 [C, p.4]의 준비 제안이며 공식 최소 실험 수는 아니다. — 같은 20회 학습에서 2혼합 전환이 1혼합 유지보다 17개 더 맞혔다. [비교 실험](experiments/midterm-mixtures.md)
- [x] 11월 25일 중간 발표를 준비한다. — 표지 1장과 본문 3장 완성. 실제 발표·LMS 제출 여부는 미확인. [발표 PDF](presentation/asr-midterm.pdf)

### 12월 9일 제출 전

- [x] 최종 코드와 모델을 정하고, 해당 조합으로 테스트 결과를 다시 생성한다. — 추가 데이터로 다시 학습한 네 모델(`exp/final/*.hmm`)과 `decode_pncc_variant_fusion_sc.py`로 공개 WAV 525개를 인식해 **439/525(83.62%)**를 확인했다. 정답 파일 없이 재실행한 결과가 바이트 단위로 일치했다. 이전 최고 422/525(80.38%) 기록은 [특징 변형 기록](experiments/pncc-feature-variants.md)에 있다.
- [x] 수정 기능 설명, 코드 출처, AI 도움 주석을 확인한다. — [보고서 3·4절](report/scwar-results.md)과 [검수 기록](report/scwar-review.md)을 대조했다. 최종 인식기, PNCC 특징 추출·증강, 특징 후처리, HMM 계산 코드의 `# [AI 도움]` 주석도 확인했다.
- [x] 추가 코드 또는 실행 변경을 설명서에 적는다. — `SCWAR_실행설명서.pdf`에 실행 환경, 원본과 달라진 점, 평가 데이터 교체 절차, 인식 명령을 적어 제출했다.
- [ ] 최종 보고서를 정보과학회 양식 `.hwp`, 정확히 2쪽으로 작성한다. — 83.62% 기준으로 고친 [원고](report/scwar-results.md)를 `결과보고서.hwp`로 제출했다(사용자 확인). 이전에 A4 교정본 3쪽을 검수했다. 한컴의 실제 쪽 수, 공식 제출 시 3쪽 허용 여부, 발표자 표기는 미확인이다. 원본 PDF의 첫 저자 이메일과 영문명을 한글 개정본에 반영했고 공동저자 이메일은 비웠다. [독립 검수](report/scwar-review.md)
- [x] `eval.py` 결과 캡처·모델 크기·코드 출처·외부 데이터/증강 사용 내역을 확인한다. — 보고서 [부록의 평가 출력](report/figures/scwar-eval-439.png)이 439/525와 일치한다. [원고](report/scwar-results.md)에 네 모델의 실제 크기(14,453,863바이트), 추가 데이터 구성과 누수 제거 방법, 기반 코드 저장소, ESC-50 fold·클립 수·시드·혼합 조건을 명시했다.
- [x] 보고서 카피킬러 검사 결과를 준비한다. — `카피킬러 표절검사 상세 결과확인서.pdf`를 제출했다.
- [x] 제출용 복사본에서 WAV, 학습 특징, 중간 모델을 제외한다. — `scwar_submit.zip`에 WAV 0개, 특징은 테스트 MFCC뿐이고 모델은 프로토타입과 최종 4개뿐임을 확인했다.
- [x] 프로토타입·최종 모델·테스트 특징·테스트 `result.txt`를 포함한다. — ZIP에 `model_3state_1mix/hmmproto`, `exp/final/*.hmm` 4개, `mfcc/test/`, `exp/data/test/result.txt`가 있다.
- [x] 제출 구성으로 평가 입력 교체 절차와 실행 시간을 확인한다. — 12월 10일 제출 폴더에서 입력만 평가 데이터로 교체해 8.74초에 525개를 인식했다.
- [x] `팀명.zip`을 12월 9일 23:59까지 제출한다. — 사용자가 제출을 확인했다.

### 12월 10일 평가

- [x] 18:00 평가 데이터를 받는다. — `wav_eval.zip`(WAV 525개, test001~test525)을 받았다. 공개 테스트 WAV와 바이트가 같은 파일은 0개, 평가 WAV끼리 중복도 0개다.
- [x] 제출한 코드·모델을 사용하고 입력만 교체한다. — 제출 ZIP과 내용이 같은 `~/Downloads/jeong202201313/scwar_submit/`에서 `data/wav_test/`에 평가 WAV를, `data/label/test/wav.scp`에 평가 목록을 넣었다(원본 목록은 `wav.scp.public_test.bak`). 경로 누락 0개. 모델 4개와 디코더는 제출본 그대로 사용했다.
- [x] 525개 발화의 결과 누락·중복과 출력 형식을 확인한다. — `Result` 525줄, 발화 ID·WAV 경로 줄과 `Result = 단어` 줄이 반복되는 기존 형식이다. 예측 단어 35종, 단어별 10~20개. 공개 테스트 결과와 517개가 달라 평가 입력으로 실행됐음을 확인했다.
- [x] `팀명_result.txt`를 20:00까지 제출한다. — `jeong202201313_result.txt`(26,828바이트, SHA-256 `19dee764…1b54`)를 제출했다고 2026-12-10 사용자가 확인했다.
- [x] 실제 실행 명령·환경·로그·제출 결과를 보관하여 재현 확인에 대비한다. — `03gmm_hmm`에서 `/usr/bin/python3 -W error decode_pncc_variant_fusion_sc.py --phone-model exp/final/std-phone-4mix.hmm --word-model exp/final/std-word-4mix.hmm --variant delta-four --variant-phone exp/final/d4-phone-4mix.hmm --variant-word exp/final/d4-word-4mix.hmm --wav-scp ../data/label/test/wav.scp --output exp/eval` 실행. 환경 `/usr/bin/python3` 3.9.6, NumPy 2.0.2(Homebrew `python3`에는 NumPy 없음). 요약 로그: 525발화, 모델 14,453,863바이트, 특징 1.66초·인식 6.99초·전체 8.74초. 결과는 `exp/eval/result.txt`, `exp/data/test/result.txt`, 제출 파일이 모두 동일하다.
