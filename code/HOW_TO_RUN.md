# HW4 항공 트윗 감성 분류 (C11) — How to Run

## 1. 환경

- C11 컴파일러: GCC 또는 Clang (macOS는 Xcode Command Line Tools의 `cc`)
- 추가 라이브러리 없음 (표준 라이브러리 + `-lm`)

## 2. 폴더 구성

학생 키트 압축을 푼 폴더에서 `starter/filter.c`를 제출한 파일로 교체한다.

```
Airline_Sentiment_Student_Kit/
├── starter/filter.c      ← 제출 코드
├── data/train.tsv
└── example/{train.tsv, test.tsv, expected_predictions.tsv}
```

## 3. 빌드

키트 최상위 폴더에서 실행한다.

```bash
cc -std=c11 -O2 starter/filter.c -o filter_c -lm
```

Windows(MinGW)에서는 `filter_c.exe`가 생성된다.

## 4. 실행

```bash
./filter_c TRAIN.tsv TEST.tsv > predictions.tsv
```

- `TRAIN.tsv`: `ID<TAB>label<TAB>tokens` (label은 `positive`/`negative`)
- `TEST.tsv`: `ID<TAB>tokens` (토큰 열은 비어 있어도 됨)
- 표준 출력: `ID<TAB>예측 라벨<TAB>positive 점수(소수 6자리)`, 입력 순서 그대로
- 오류 메시지는 표준 에러로만 출력된다.

PowerShell에서는 `.\filter_c.exe TRAIN.tsv TEST.tsv > predictions.tsv`.

## 5. 예제 검증

```bash
./filter_c example/train.tsv example/test.tsv > my_predictions.tsv
diff my_predictions.tsv example/expected_predictions.tsv && echo "MATCH"
```

`MATCH`가 출력되면 예제 기대 출력과 완전히 일치한다.

## 6. 학습 데이터 자체로 점검 (선택)

`data/train.tsv`는 3열이므로 라벨 열을 빼서 평가 형식으로 만든 뒤 실행한다.

```bash
cut -f1,3 data/train.tsv > train_as_test.tsv
./filter_c data/train.tsv train_as_test.tsv > train_pred.tsv
paste <(cut -f2 data/train.tsv) <(cut -f2 train_pred.tsv) \
  | awk '$1==$2{c++} END{printf "accuracy = %d/%d = %.4f\n", c, NR, c/NR}'
```

참고 결과: `accuracy = 7673/9009 = 0.8517` (학습 데이터 기준, 실행 시간 약 0.05초)

## 7. 구현 요약

| 단계 | 함수 | 내용 |
|---|---|---|
| TODO 1 | `count_document_presence` | 게시물의 토큰을 분리, 정렬·중복 제거 후 클래스별 DF를 1씩 증가 (해시 테이블로 단어 조회) |
| TODO 2 | `select_top_words` | 클래스별로 DF 내림차순, 동률은 ASCII 오름차순 정렬 → 상위 20개의 합집합을 어휘로 선택 |
| TODO 3 | `predict_message` | 증거 단어 = 게시물의 서로 다른 단어 ∩ 어휘. $P(w\mid c)=DF_c(w)/N_c$ 의 곱으로 우도 계산, 사전확률 0.5 |

점수 공식:

$$
\text{score} = \frac{0.5\prod_{w\in E} P(w\mid +)}{0.5\prod_{w\in E} P(w\mid +) + 0.5\prod_{w\in E} P(w\mid -)}
$$

- 증거 단어가 없거나 두 곱이 모두 0이면 0.5
- 반올림 전 점수가 0.5보다 크면 `positive`, 그 외 `negative`
