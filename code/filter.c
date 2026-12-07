/* C11 starter. Build with: cc -std=c11 -Wall -Wextra -pedantic filter.c -o filter -lm
 * Run: ./filter TRAIN.tsv TEST.tsv > predictions.tsv
 */

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef enum { NEGATIVE, POSITIVE, CLASS_COUNT } Label;
enum { TOP_WORDS_PER_CLASS = 20 };

typedef struct {
    char *word;                         /* Owned, null-terminated copy. */
    size_t document_count[CLASS_COUNT];
    bool selected;                      /* In either class's top 20. */
} WordStats;

typedef struct {
    size_t documents[CLASS_COUNT];
    WordStats *words;
    size_t word_count;
    size_t word_capacity;
    /* [추가] 단어 -> words[] 인덱스를 찾는 open-addressing 해시 테이블.
     * slots[i]는 (words 인덱스 + 1)을 저장하고, 0이면 빈 칸이다.
     * 어휘가 약 9,000개라 선형 탐색은 느리므로 해시로 O(1) 조회를 한다. */
    size_t *slots;
    size_t slot_capacity;               /* 항상 2의 거듭제곱 */
} Model;

typedef struct {
    FILE *file;
    const char *path;
    char *buffer;
    size_t capacity;
    size_t line_number;
} TsvReader;

typedef struct {
    char *id;
    char *tokens;
    Label label;
} Row;

/* ===================== 보조 함수 (TODO 구현용) ===================== */

/* 토큰 구분자: 공백류 문자 (과제 형식상 토큰은 공백으로 구분) */
static const char *const TOKEN_DELIMITERS = " \t\r\n\v\f";

/* FNV-1a 문자열 해시 */
static size_t hash_word(const char *word)
{
    uint64_t hash = 1469598103934665603ULL;
    for (const unsigned char *p = (const unsigned char *)word; *p != '\0'; ++p) {
        hash ^= *p;
        hash *= 1099511628211ULL;
    }
    return (size_t)hash;
}

/* word의 words[] 인덱스를 반환. 없으면 SIZE_MAX. */
static size_t find_word(const Model *model, const char *word)
{
    if (model->slot_capacity == 0) {
        return SIZE_MAX;
    }
    size_t mask = model->slot_capacity - 1;
    for (size_t i = hash_word(word) & mask;; i = (i + 1) & mask) {   /* 선형 probing */
        size_t slot = model->slots[i];
        if (slot == 0) {
            return SIZE_MAX;
        }
        if (strcmp(model->words[slot - 1].word, word) == 0) {
            return slot - 1;
        }
    }
}

/* 해시 테이블을 new_capacity(2의 거듭제곱) 크기로 다시 만든다. */
static bool rebuild_slots(Model *model, size_t new_capacity)
{
    size_t *slots = calloc(new_capacity, sizeof *slots);
    if (slots == NULL) {
        fputs("Could not allocate the word hash table.\n", stderr);
        return false;
    }
    size_t mask = new_capacity - 1;
    for (size_t index = 0; index < model->word_count; ++index) {
        size_t i = hash_word(model->words[index].word) & mask;
        while (slots[i] != 0) {
            i = (i + 1) & mask;
        }
        slots[i] = index + 1;
    }
    free(model->slots);
    model->slots = slots;
    model->slot_capacity = new_capacity;
    return true;
}

/* word를 찾고, 없으면 어휘에 새로 추가한다(문자열은 복사해서 소유).
 * 성공 시 *out_index에 인덱스를 넣고 true. */
static bool find_or_add_word(Model *model, const char *word, size_t *out_index)
{
    size_t found = find_word(model, word);
    if (found != SIZE_MAX) {
        *out_index = found;
        return true;
    }

    /* words 배열 확장 */
    if (model->word_count == model->word_capacity) {
        size_t new_capacity = model->word_capacity == 0 ? 1024 : model->word_capacity * 2;
        WordStats *larger = realloc(model->words, new_capacity * sizeof *larger);
        if (larger == NULL) {
            fputs("Could not grow the vocabulary.\n", stderr);
            return false;
        }
        model->words = larger;
        model->word_capacity = new_capacity;
    }

    /* 입력 버퍼는 다음 줄에서 재사용되므로 반드시 복사한다. */
    size_t length = strlen(word);
    char *copy = malloc(length + 1);
    if (copy == NULL) {
        fputs("Could not copy a word.\n", stderr);
        return false;
    }
    memcpy(copy, word, length + 1);

    WordStats *entry = &model->words[model->word_count++];
    entry->word = copy;
    entry->document_count[NEGATIVE] = 0;
    entry->document_count[POSITIVE] = 0;
    entry->selected = false;

    /* 적재율 50% 이하 유지: 넘으면 2배로 재구성(새 단어도 함께 삽입됨) */
    if (model->word_count * 2 > model->slot_capacity) {
        size_t new_capacity = model->slot_capacity == 0 ? 2048 : model->slot_capacity * 2;
        if (!rebuild_slots(model, new_capacity)) {
            return false;
        }
    } else {
        size_t mask = model->slot_capacity - 1;
        size_t i = hash_word(copy) & mask;
        while (model->slots[i] != 0) {
            i = (i + 1) & mask;
        }
        model->slots[i] = model->word_count;   /* (인덱스 + 1) */
    }
    *out_index = model->word_count - 1;
    return true;
}

/* 인덱스 배열 정렬용 비교 함수 */
static int compare_size_t(const void *a, const void *b)
{
    size_t x = *(const size_t *)a;
    size_t y = *(const size_t *)b;
    return (x > y) - (x < y);
}

/* 정렬된 배열에서 중복 제거 후 새 길이 반환 → "한 게시물에서 한 번만" 규칙 */
static size_t unique_sorted(size_t *items, size_t count)
{
    if (count == 0) {
        return 0;
    }
    size_t out = 1;
    for (size_t i = 1; i < count; ++i) {
        if (items[i] != items[out - 1]) {
            items[out++] = items[i];
        }
    }
    return out;
}

/* 토큰 수 상한: 토큰 하나는 최소 "x " 두 글자이므로 길이/2 + 1이면 충분 */
static size_t max_tokens(const char *tokens)
{
    return strlen(tokens) / 2 + 1;
}

/* ============================ TODO 1 ============================ */
/* 문서 빈도(DF): 이 게시물에 등장한 '서로 다른' 단어마다 해당 클래스의
 * document_count를 1 증가시킨다. 게시물 수(N_c)는 호출자(process_file)가 센다. */
static bool count_document_presence(Model *model, Label label, char *tokens)
{
    size_t *indices = malloc(max_tokens(tokens) * sizeof *indices);
    if (indices == NULL) {
        fputs("Could not allocate token indices.\n", stderr);
        return false;
    }

    /* 1) 토큰 분리(제자리 strtok) 후 어휘 인덱스 수집 (없는 단어는 새로 등록) */
    size_t count = 0;
    for (char *token = strtok(tokens, TOKEN_DELIMITERS); token != NULL;
         token = strtok(NULL, TOKEN_DELIMITERS)) {
        size_t index;
        if (!find_or_add_word(model, token, &index)) {
            free(indices);
            return false;
        }
        indices[count++] = index;
    }

    /* 2) 정렬 + 중복 제거 → 반복 단어는 한 번만 센다 */
    qsort(indices, count, sizeof *indices, compare_size_t);
    count = unique_sorted(indices, count);

    /* 3) 클래스별 DF 증가 */
    for (size_t i = 0; i < count; ++i) {
        ++model->words[indices[i]].document_count[label];
    }
    free(indices);
    return true;
}

/* ============================ TODO 2 ============================ */
/* qsort 비교 함수는 추가 인자를 받을 수 없으므로 정렬 기준을 정적 변수로 전달 */
static const Model *g_sort_model;
static Label g_sort_label;

/* DF 내림차순, 동률이면 ASCII 오름차순 (strcmp는 unsigned char 기준 비교) */
static int compare_rank(const void *a, const void *b)
{
    const WordStats *x = &g_sort_model->words[*(const size_t *)a];
    const WordStats *y = &g_sort_model->words[*(const size_t *)b];
    size_t cx = x->document_count[g_sort_label];
    size_t cy = y->document_count[g_sort_label];
    if (cx != cy) {
        return cx > cy ? -1 : 1;
    }
    return strcmp(x->word, y->word);
}

/* 클래스별 상위 20개 단어를 골라 두 목록의 합집합을 selected로 표시한다.
 * document_count는 두 클래스 모두 그대로 보존되므로, 한쪽 top20에만 든
 * 단어도 예측 시 다른 클래스의 실제 DF를 사용한다. */
static bool select_top_words(Model *model)
{
    size_t *order = malloc((model->word_count + 1) * sizeof *order);
    if (order == NULL) {
        fputs("Could not allocate the ranking array.\n", stderr);
        return false;
    }

    for (int c = 0; c < CLASS_COUNT; ++c) {
        /* 해당 클래스에서 실제로 관측된(DF > 0) 단어만 후보 */
        size_t candidates = 0;
        for (size_t index = 0; index < model->word_count; ++index) {
            if (model->words[index].document_count[c] > 0) {
                order[candidates++] = index;
            }
        }

        g_sort_model = model;
        g_sort_label = (Label)c;
        qsort(order, candidates, sizeof *order, compare_rank);

        size_t limit = candidates < TOP_WORDS_PER_CLASS ? candidates : TOP_WORDS_PER_CLASS;
        for (size_t rank = 0; rank < limit; ++rank) {
            model->words[order[rank]].selected = true;   /* 합집합 */
        }
    }

    free(order);
    return true;
}

/* ============================ TODO 3 ============================ */
/* 베이즈 점수:
 *   P(w|c) = DF_c(w) / N_c
 *   L_c    = Π_{w ∈ E} P(w|c)     (E = 게시물의 서로 다른 단어 ∩ 선택 어휘)
 *   score  = 0.5·L_pos / (0.5·L_pos + 0.5·L_neg)
 * E가 비었거나 두 곱이 모두 0이면 score = 0.5. score > 0.5이면 positive. */
static bool predict_message(const Model *model, char *tokens,
                            Label *label, double *score)
{
    size_t *indices = malloc(max_tokens(tokens) * sizeof *indices);
    if (indices == NULL) {
        fputs("Could not allocate token indices.\n", stderr);
        return false;
    }

    /* 1) 선택 어휘에 속한 토큰만 수집 (학습에 없던 단어·비선택 단어는 무시) */
    size_t count = 0;
    for (char *token = strtok(tokens, TOKEN_DELIMITERS); token != NULL;
         token = strtok(NULL, TOKEN_DELIMITERS)) {
        size_t index = find_word(model, token);
        if (index != SIZE_MAX && model->words[index].selected) {
            indices[count++] = index;
        }
    }

    /* 2) 중복 제거 → 각 증거 단어는 한 번만 곱한다 */
    qsort(indices, count, sizeof *indices, compare_size_t);
    count = unique_sorted(indices, count);

    /* 3) 클래스별 우도 곱 (증거 단어 최대 40개, 0이 아닌 확률은 ≥ 1/N_c 이므로 underflow 없음) */
    double likelihood[CLASS_COUNT] = {1.0, 1.0};
    for (size_t i = 0; i < count; ++i) {
        const WordStats *w = &model->words[indices[i]];
        for (int c = 0; c < CLASS_COUNT; ++c) {
            likelihood[c] *= (double)w->document_count[c] / (double)model->documents[c];
        }
    }
    free(indices);

    /* 4) 사후확률 (사전확률 0.5 동일) */
    const double prior = 0.5;
    double pos = prior * likelihood[POSITIVE];
    double neg = prior * likelihood[NEGATIVE];
    if (count == 0 || pos + neg == 0.0) {
        *score = 0.5;
    } else {
        *score = pos / (pos + neg);
    }

    /* 5) 반올림 전 값으로 판정: 정확히 0.5는 negative */
    *label = *score > 0.5 ? POSITIVE : NEGATIVE;
    return true;
}

static void free_model(Model *model)
{
    for (size_t index = 0; index < model->word_count; ++index) {
        free(model->words[index].word);
    }
    free(model->words);
    free(model->slots);   /* [추가] 해시 테이블 해제 */
}

static int line_error(const TsvReader *reader, const char *message)
{
    fprintf(stderr, "%s:%zu: %s\n", reader->path, reader->line_number + 1, message);
    return -1;
}

/* Read one line. Return 1 for a line, 0 for end of file, and -1 for an error. */
static int read_line(TsvReader *reader)
{
    if (reader->buffer == NULL) {
        reader->capacity = 256;
        reader->buffer = malloc(reader->capacity);
        if (reader->buffer == NULL) {
            return line_error(reader, "could not allocate a line buffer.");
        }
    }

    size_t length = 0;
    int next;
    while ((next = fgetc(reader->file)) != EOF && next != '\n') {
        if (next == '\0') {
            return line_error(reader, "unexpected null byte in TSV.");
        }
        if (length + 1 == reader->capacity) {
            if (reader->capacity > SIZE_MAX / 2) {
                return line_error(reader, "TSV line is too long.");
            }
            size_t new_capacity = reader->capacity * 2;
            char *larger = realloc(reader->buffer, new_capacity);
            if (larger == NULL) {
                return line_error(reader, "could not grow the line buffer.");
            }
            reader->buffer = larger;
            reader->capacity = new_capacity;
        }
        reader->buffer[length++] = (char)next;
    }

    if (ferror(reader->file)) {
        return line_error(reader, "read error.");
    }
    if (next == EOF && length == 0) {
        return 0;
    }
    if (length > 0 && reader->buffer[length - 1] == '\r') {
        --length;
    }
    reader->buffer[length] = '\0';
    return 1;
}

/* Split a training row (ID, label, tokens) or a test row (ID, tokens).
 * Empty token fields are valid. Row pointers last only until the next read.
 */
static bool parse_row(char *line, bool training, Row *row)
{
    char *tab = strchr(line, '\t');
    if (tab == NULL || tab == line) {
        return false;
    }
    *tab = '\0';
    row->id = line;
    row->tokens = tab + 1;

    if (training) {
        char *label_text = row->tokens;
        tab = strchr(label_text, '\t');
        if (tab == NULL) {
            return false;
        }
        *tab = '\0';
        if (strcmp(label_text, "positive") == 0) {
            row->label = POSITIVE;
        } else if (strcmp(label_text, "negative") == 0) {
            row->label = NEGATIVE;
        } else {
            return false;
        }
        row->tokens = tab + 1;
    }
    return strchr(row->tokens, '\t') == NULL;
}

static bool print_prediction(const Model *model, Row *row)
{
    Label label = CLASS_COUNT;
    double score = -1.0;
    if (!predict_message(model, row->tokens, &label, &score)) {
        return false;
    }
    if ((label != POSITIVE && label != NEGATIVE) || !(score >= 0 && score <= 1)) {
        fputs("Prediction must have a valid label and a score in [0, 1].\n", stderr);
        return false;
    }
    const char *label_text = label == POSITIVE ? "positive" : "negative";
    if (printf("%s\t%s\t%.6f\n", row->id, label_text, score) < 0) {
        fputs("Could not write predictions to stdout.\n", stderr);
        return false;
    }
    return true;
}

static bool process_file(const char *path, bool training, Model *model)
{
    TsvReader reader = {.path = path};
    reader.file = fopen(path, "rb");
    if (reader.file == NULL) {
        perror(path);
        return false;
    }

    int status;
    while ((status = read_line(&reader)) == 1) {
        ++reader.line_number;
        Row row;
        if (!parse_row(reader.buffer, training, &row)) {
            fprintf(stderr, "%s:%zu: malformed %s TSV row.\n",
                    reader.path, reader.line_number, training ? "training" : "test");
            status = -1;
            break;
        }
        if (training) {
            ++model->documents[row.label];
            if (!count_document_presence(model, row.label, row.tokens)) {
                status = -1;
                break;
            }
        } else if (!print_prediction(model, &row)) {
            status = -1;
            break;
        }
    }

    free(reader.buffer);
    fclose(reader.file);
    return status == 0;
}

int main(int argc, char **argv)
{
    if (argc != 3) {
        fprintf(stderr, "Usage: %s TRAIN.tsv TEST.tsv\n", argv[0]);
        return EXIT_FAILURE;
    }

    Model model = {0};
    bool success = process_file(argv[1], true, &model);
    if (success && (model.documents[POSITIVE] == 0 || model.documents[NEGATIVE] == 0)) {
        fputs("Training data must include both positive and negative posts.\n", stderr);
        success = false;
    }
    if (success) {
        success = select_top_words(&model) && process_file(argv[2], false, &model);
    }
    if (fflush(stdout) == EOF) {
        fputs("Could not flush predictions to stdout.\n", stderr);
        success = false;
    }
    free_model(&model);
    return success ? EXIT_SUCCESS : EXIT_FAILURE;
}
