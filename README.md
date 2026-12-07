# HW4 · Naive Bayes Airline Tweet Sentiment (C11)

ITP20002 Discrete Mathematics, HW4. 베이즈 정리로 항공사 트윗을 positive / negative로 분류한다.

| 경로 | 내용 |
|---|---|
| [`index.html`](index.html) | 분류 모션 데모 (GitHub Pages 첫 화면) |
| [`classify_motion.mp4`](classify_motion.mp4) | PPT 삽입용 녹화 영상 (46초, 1280×720) |
| [`slides/`](slides/) | 발표 슬라이드 HTML · PDF · PPTX (21장, 5번 = 분류 모션) |
| [`slides/HW4_NaiveBayes_Slides.pptx`](slides/HW4_NaiveBayes_Slides.pptx) | PowerPoint 버전 (모션 영상 포함, 발표자 노트에 대본) |
| [`code/filter.c`](code/filter.c) | 완성한 C11 분류기 |
| [`code/HOW_TO_RUN.md`](code/HOW_TO_RUN.md) | 빌드 · 실행 방법 |

## 빌드

```bash
cc -std=c11 -O2 code/filter.c -o filter_c -lm
./filter_c TRAIN.tsv TEST.tsv > predictions.tsv
```

데이터: CrowdFlower Twitter US Airline Sentiment (CC BY-NC-SA 4.0), 강의 학생 키트 전처리본. 학습 데이터 파일은 저장소에 포함하지 않았다.
