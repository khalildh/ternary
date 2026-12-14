// Tern FFI bridge. One trusted, pinned model and one session per process.
#include <stdio.h>
#include "stream.c"

static int read_file(const char *path, void *dst, size_t bytes) {
    FILE *src = fopen(path, "rb");
    if (!src)
        return 0;
    int ok = fread(dst, 1, bytes, src) == bytes && fgetc(src) == EOF && !ferror(src);
    fclose(src);
    return ok;
}

int field_open(const char *model) {
    static const i64 header[] = {
        0x7465726e68796231LL, 177147, 768, 12, 8, 96, 80, 4, 45, 768, 243, 729, 4, 2048, 1};
    const size_t size = 127206576;
    if (M.V)
        return -1;
    uint8_t *data = malloc(size);
    if (!data || !read_file(model, data, size) || memcmp(data, header, sizeof(header))) {
        free(data);
        return -1;
    }
    return stream_init(data);
}

i64 field_restore(const char *path) {
    if (!M.V || !read_file(path, &state, sizeof(state)) || state.seen <= 0 || state.seen > INT32_MAX ||
        state.seen % BLOCK)
        return -1;
    return state.seen;
}

// A fresh stream can also be ingested directly from Tern.
int field_append(const char *path, int n) {
    if (!M.V || n <= 0 || n % BLOCK || state.seen + n > INT32_MAX)
        return -1;
    FILE *src = fopen(path, "rb");
    if (!src)
        return -1;
    int result = -1;
    if (!fseek(src, state.seen * 4, SEEK_SET)) {
        i32 ids[BLOCK];
        while (n > 0 && fread(ids, 4, BLOCK, src) == BLOCK && !stream_ingest(ids, BLOCK))
            n -= BLOCK;
        if (!n)
            result = 0;
    }
    fclose(src);
    return result;
}

int field_save(const char *path) {
    if (!state.seen)
        return -1;
    FILE *dst = fopen(path, "wb");
    if (!dst)
        return -1;
    int ok = fwrite(&state, 1, sizeof(state), dst) == sizeof(state);
    return fclose(dst) == 0 && ok ? 0 : -1;
}

enum { READ_SIZE = 16384, MAX_QUERY = 64, SPAN = 48 };
static i32 input[BLOCK], prompt[MAX_QUERY];
static int used, plen, cached, with_history, overlay;
#include "postings.h"

void field_reset_query(void) { used = plen = cached = overlay = 0; }

int field_add(int tok) {
    if (tok < 0 || tok >= M.V || plen >= MAX_QUERY)
        return -1;
    prompt[plen++] = tok;
    return 0;
}

// Find the longest contiguous shared phrase (>=3 tokens). Rank ties by
// latest occurrence. A fixed overlap makes matches across I/O pages visible.
// Never search beyond the selected checkpoint even if the archive has grown.
i64 field_search(const char *path, int weighted) {
    if (plen < 3 || state.seen <= 0)
        return -1;
    FILE *src = fopen(path, "rb");
    if (!src)
        return -2;
    i32 buf[READ_SIZE + MAX_QUERY];
    i64 best = 0, frequency[MAX_QUERY] = {0};
    i64 at = -1;
    int head[4096] = {0}, next[MAX_QUERY];
    for (int q = 0; q < plen; q++) {
        int h = prompt[q] & 4095;
        next[q] = head[h];
        head[h] = q + 1;
    }
    for (int pass = weighted ? 0 : 1; pass <= 1; pass++) {
        for (i64 base = 0; base < state.seen; base += READ_SIZE) {
            int count = READ_SIZE + plen;
            if (count > state.seen - base)
                count = state.seen - base;
            if (fseek(src, base * 4, SEEK_SET) || fread(buf, 4, count, src) != (size_t)count)
                goto error;
            for (int j = 0; j < READ_SIZE && j < count; j++) {
                for (int q = head[buf[j] & 4095] - 1; q >= 0; q = next[q] - 1) {
                    if (buf[j] != prompt[q])
                        continue;
                    if (pass == 0) {
                        frequency[q]++;
                        continue;
                    }
                    if (q + 2 >= plen || j + 2 >= count || buf[j + 1] != prompt[q + 1] ||
                        buf[j + 2] != prompt[q + 2])
                        continue;
                    // Weight a phrase by the sum of inverse frequencies of its
                    // tokens. The one-pass baseline counts length.
                    int k = 3;
                    while (q + k < plen && j + k < count && buf[j + k] == prompt[q + k])
                        k++;
                    i64 score = k;
                    if (weighted) {
                        score = 0;
                        for (int t = q; t < q + k; t++)
                            score += ((i64)1 << 32) / (frequency[t] ? frequency[t] : 1);
                    }
                    if (score >= best) {
                        best = score;
                        at = base + j;
                    }
                }
            }
        }
    }
    if (at >= 0) {
        i64 begin = at > 12 ? at - 12 : 0;
        used = state.seen - begin < SPAN ? state.seen - begin : SPAN;
        if (fseek(src, begin * 4, SEEK_SET) || fread(input, 4, used, src) != (size_t)used)
            goto error;
    }
    fclose(src);
    return at;
error:
    fclose(src);
    return -2;
}

// Keep the selected span but change the prompt for a wrong-record control.
void field_clear_prompt(void) { plen = 0; }

int field_begin_answer(void) {
    if (!plen || used + plen >= BLOCK)
        return -1;
    memcpy(input + used, prompt, plen * sizeof(i32));
    used += plen;
    plen = 0;
    return 0;
}

int field_generate(int history) {
    if (!M.V || !used || used >= BLOCK)
        return -1;
    i64 saved = state.seen;
    if (!history)
        state.seen = 0; // read the selected text with no recurrent prefix
    if (history != with_history)
        cached = 0;
    int id = next_cached(input + cached, used - cached, cached, overlay);
    cached = used;
    with_history = history;
    state.seen = saved;
    if (id >= 0)
        input[used++] = id;
    return id;
}

// A frozen snapshot packs sums into six bytes each. Read the spare bytes
// via memcpy so no aliasing or alignment assumptions enter the score.
enum { PACKED_SUMS = WELLS * 2 * WIDTH * 6, PROTECTED = 170 };
typedef struct {
    uint32_t start_plus_one;
    i32 ids[RECENT];
} Protected;
_Static_assert(PACKED_SUMS + 8 + PROTECTED * sizeof(Protected) <= sizeof(state.layer[0].sums), "slot budget");

static const unsigned char *bank(int l) {
    return (const unsigned char *)&state.layer[l].sums + PACKED_SUMS;
}

i64 field_thaw_readonly(const char *path) {
    if (!M.V || !read_file(path, &state, sizeof(state)) || state.seen > -BLOCK ||
        state.seen < -(1LL << 26) || state.seen % BLOCK)
        return -1;
    for (int l = 0; l < LAYERS; l++)
        if (memcmp(bank(l), "TRNPRO01", 8))
            return -1;
    return -state.seen; // keep negative so this snapshot cannot be resumed
}

// A protected span is selected from the fixed-size state alone. Longest
// contiguous match wins, then newest. The read does not change the field.
i64 field_promote(int replay) {
    if (state.seen >= 0 || plen < 3)
        return -1;
    int best = 2;
    Protected winner = {0};
    for (int l = 0; l < LAYERS; l++)
        for (int i = 0; i < PROTECTED; i++) {
            Protected slot;
            memcpy(&slot, bank(l) + 8 + i * sizeof(slot), sizeof(slot));
            if (!slot.start_plus_one)
                continue;
            if (slot.start_plus_one > -state.seen - RECENT + 1)
                return -2;
            for (int a = 0; a <= RECENT - best; a++)
                for (int q = 0; q <= plen - best; q++) {
                    if (slot.ids[a] != prompt[q])
                        continue;
                    int k = 1;
                    while (a+k < RECENT && q+k < plen && slot.ids[a+k] == prompt[q+k])
                        k++;
                    if (k >= 3 && (k > best || (k == best && slot.start_plus_one > winner.start_plus_one))) {
                        best = k;
                        winner = slot;
                    }
                }
        }
    if (!winner.start_plus_one)
        return -1;
    if (replay) {
        memcpy(input, winner.ids, sizeof(winner.ids));
        used = RECENT;
    } else {
        // Retain the anchor and wells. Use the donor to populate exactly
        // the 32 existing recent KV slots, then decode the unmodified query.
        if (forward_frame(winner.ids, RECENT, 0, 0, 1 + WELLS, 1))
            return -2;
        overlay = 1;
    }
    return winner.start_plus_one - 1;
}

// Integer mean pooling, scaled to [-127,127] exactly as in continual_trial.py.
static i32 pooled[WIDTH];
int field_pool(void) {
    int8_t rows[MAX_QUERY][WIDTH];
    if (stream_features(prompt, plen, &rows[0][0]))
        return -1;
    int scale = 1;
    for (int j = 0; j < WIDTH; j++) {
        int sum = 0;
        for (int i = 0; i < plen; i++)
            sum += rows[i][j];
        pooled[j] = sum;
        if (abs(sum) > scale)
            scale = abs(sum);
    }
    for (int j = 0; j < WIDTH; j++) {
        int v = pooled[j] * 127;
        pooled[j] = v / scale - (v % scale < 0);
    }
    return 0;
}

int field_feature(int j) { return j >= 0 && j < WIDTH ? pooled[j] : 0; }
