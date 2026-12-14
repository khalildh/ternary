// Linux x86-64 CPU experiment for the pinned next6-l8 export. Build with
// gcc -O3 -march=native -fopenmp -fwrapv -fPIC -shared stream.c -o stream.so
// One stream per process. No tool nets. See docs/field_stream.md.
#if !defined(FIELD_METAL) && !defined(FIELD_SCALAR)
#include <immintrin.h>
#define FIELD_VNNI 1
#endif
#include "../../../space/web/decoder.c"

int tn_enabled(void) { return 0; }
int tn_feed(i64 tok, i64 p) { return 0; }
i64 tn_forced(void) { return -1; }
i64 tn_mask_score(i64 id, i64 score) { return score; }
void tn_reset(void) {}

#ifndef FIELD_BLOCK
#define FIELD_BLOCK 128
#endif
_Static_assert(FIELD_BLOCK == 128 || FIELD_BLOCK == 256, "supported field blocks");
enum {
    WIDTH = 768,
    HEADS = 8,
    DIM = 96,
    LAYERS = 12,
    FF = 80,
    PAIRS = 6400,
    BLOCK = FIELD_BLOCK,
    WELLS = 8,
    RECENT = 32,
    PREFIX = 1 + WELLS + RECENT,
    CAP = PREFIX + BLOCK
};
typedef struct {
    i32 raw[PREFIX][2 * WIDTH];
    i64 sums[WELLS][2 * WIDTH];
    i64 mass[WELLS];
} History;
static struct {
    i64 seen;
    History layer[LAYERS];
} state;

#ifdef FIELD_VNNI
typedef struct {
    int8_t *w;
    i32 *offset;
} Matrix;
#else
typedef const int8_t *Matrix;
#endif
static Matrix packed[LAYERS][4];
static i64 residual[BLOCK][WIDTH], qkv[BLOCK][3 * WIDTH], mid[BLOCK][WIDTH];
static i64 act[BLOCK][2 * FF], scale[BLOCK];
static int8_t q8[BLOCK][WIDTH], query[BLOCK][WIDTH];
static i32 qs[BLOCK][HEADS];
static int16_t pairs[BLOCK][PAIRS];
static i32 product[BLOCK][3 * WIDTH];

#ifdef FIELD_VNNI
// Pack 32 outputs per strip, byte products in groups of four, word
// products in pairs. Correct unsigned x signed dot products by row sum.
static Matrix pack(const int8_t *w, int rows, int k, int step) {
    Matrix m = {malloc(rows * k), calloc(rows, sizeof(i32))};
    if (!m.w || !m.offset)
        abort();
    for (int r = 0; r < rows; r++)
        for (int j = 0; j < k; j++) {
            int8_t v = w[r * k + j];
            m.w[(r / 32) * 32 * k + (j / step) * 32 * step + (r % 32) * step + j % step] = v;
            m.offset[r] += 128 * v;
        }
    return m;
}

static inline uint32_t word(const void *p) {
    uint32_t v;
    memcpy(&v, p, 4);
    return v;
}

// Output accumulators fit int32 even for pair codes: 6400*2025*127.
static inline void tile(Matrix m, int b, int r, int cube) {
    __m512i lo[8], hi[8];
    int k = cube ? PAIRS : WIDTH;
    const int8_t *p = m.w + r * k;
    for (int i = 0; i < 8; i++) {
        lo[i] = cube ? _mm512_setzero_si512()
                     : _mm512_sub_epi32(_mm512_setzero_si512(), _mm512_loadu_si512(m.offset + r));
        hi[i] = cube ? _mm512_setzero_si512()
                     : _mm512_sub_epi32(_mm512_setzero_si512(), _mm512_loadu_si512(m.offset + r + 16));
    }
    for (int j = 0; j < k; j += cube ? 2 : 4) {
        __m512i a = cube ? _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)p)) : _mm512_loadu_si512(p);
        __m512i c =
            cube ? _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(p + 32))) : _mm512_loadu_si512(p + 64);
        p += cube ? 64 : 128;
#pragma GCC unroll 8
        for (int i = 0; i < 8; i++) {
            __m512i x = _mm512_set1_epi32(cube ? word(&pairs[b + i][j]) : word(&q8[b + i][j]) ^ 0x80808080u);
            lo[i] = cube ? _mm512_dpwssd_epi32(lo[i], x, a) : _mm512_dpbusd_epi32(lo[i], x, a);
            hi[i] = cube ? _mm512_dpwssd_epi32(hi[i], x, c) : _mm512_dpbusd_epi32(hi[i], x, c);
        }
    }
    for (int i = 0; i < 8; i++) {
        _mm512_storeu_si512(product[b + i] + r, lo[i]);
        _mm512_storeu_si512(product[b + i] + r + 16, hi[i]);
    }
}

static void mm(Matrix m, int rows, int n, int cube) {
#pragma omp for schedule(static)
    for (int r = 0; r < rows; r += 32)
        for (int b = 0; b < n; b += 8)
            tile(m, b, r, cube);
}

#else
// On Apple the same row-major weights are uploaded once. The scalar path
// lets non-AVX hosts check this layout without requiring a Metal device.
#ifdef FIELD_METAL
void field_metal_mm(const int8_t *w, const void *x, i32 *y, int n, int rows, int k, int stride, int cube);
#endif
static Matrix pack(const int8_t *w, int rows, int k, int step) {
    (void)rows; (void)k; (void)step;
    return w;
}

static void mm(Matrix m, int rows, int n, int cube) {
    int k = cube ? PAIRS : WIDTH;
#ifdef FIELD_METAL
    if (n >= 16) {
        field_metal_mm(m, cube ? (const void *)pairs : (const void *)q8, &product[0][0],
                       n, rows, k, 3 * WIDTH, cube);
        return;
    }
#endif
#pragma omp for
    for (int i = 0; i < n; i++)
        for (int r = 0; r < rows; r++)
            product[i][r] = cube ? dot16x8(pairs[i], m + r * k, k) : dot8(q8[i], m + r * k, k);
}
#endif

// Same integer operations as the browser decoder, with private norm scratch.
static i64 norm(const i64 *x, const i64 *g, int8_t *out) {
    i64 v[WIDTH], mx = 0, ss = 0, m = 0;
    for (int j = 0; j < WIDTH; j++) {
        v[j] = sat32(rshr(x[j] * g[j], 16));
        if (iabs(v[j]) > m)
            m = iabs(v[j]);
        if (iabs(x[j]) > mx)
            mx = iabs(x[j]);
    }
    int s = bitlen(mx) - 24;
    if (s < 0)
        s = 0;
    for (int j = 0; j < WIDTH; j++) {
        i64 a = rshr(x[j], s);
        ss += a * a;
    }
    i64 rms = isqrt((ss / WIDTH + (EPS2 >> (2 * s))) << 14) << s;
    i64 R = m ? ((i64)127 << 32) / m : 0;
    for (int j = 0; j < WIDTH; j++)
        out[j] = isign(v[j]) * rshr(iabs(v[j]) * R, 32);
    return m ? (m << 31) / (127 * rms) : 0;
}

static void project(int i, const i64 *e, int n, int shift, i64 lim, i64 *out, const i64 *res) {
    for (int j = 0; j < n; j++) {
        i64 y = clampv(rshr(product[i][j] * rshr(scale[i] * e[j], shift == 22 ? 34 : 24), shift), lim);
        out[j] = res ? clampv(res[j] + y, I32MAX) : y;
    }
}

static void codes(int i) {
    i64 ac[2];
    int16_t v[2][FF];
    for (int h = 0; h < 2; h++) {
        i64 m = 0, ss = 0;
        const i64 *p = act[i] + h * FF;
        for (int j = 0; j < FF; j++) {
            if (iabs(p[j]) > m)
                m = iabs(p[j]);
            ss += p[j] * p[j];
        }
        i64 R = m ? ((i64)45 << 32) / m : 0;
        for (int j = 0; j < FF; j++)
            v[h][j] = isign(p[j]) * rshr(iabs(p[j]) * R, 32);
        ac[h] = (m << 32) / (45 * isqrt(ss + EPS_CODE));
    }
    for (int j = 0; j < FF; j++)
        for (int k = 0; k < FF; k++)
            pairs[i][j * FF + k] = v[0][j] * v[1][k];
    scale[i] = rshr(rshr(ac[0] * ac[1], 24) * sqd(WIDTH), 14);
}

static void level4(const i64 *x, int8_t *z, i32 *s) {
    for (int h = 0; h < HEADS; h++, x += DIM, z += DIM) {
        i64 m = 0;
        for (int j = 0; j < DIM; j++)
            if (iabs(x[j]) > m)
                m = iabs(x[j]);
        s[h] = (m + 2) / 4;
        // floor((8*abs(x)+m)/(2*m)), including the zero scale case.
        for (int j = 0; j < DIM; j++) {
            i64 u = iabs(x[j]) * 8;
            z[j] = s[h] ? isign(x[j]) * ((u >= m) + (u >= 3 * m) + (u >= 5 * m) + (u >= 7 * m)) : 0;
        }
    }
}

// Assign departing keys while preparing attention K/V. All assignments
// read the old wells before the OpenMP barrier. Only the initial block
// must wait for its first eight projected keys to seed the clusters.
static int selected[CAP];

static int nearest(const History *s, const i64 *key) {
    int best = 0;
    i64 cost = INT64_MAX;
    for (int w = 0; w < WELLS; w++) {
        i64 d = 0;
        for (int k = 0; k < WIDTH; k += 48) {
            i64 delta = key[k] - s->raw[1 + w][k];
            d += delta * delta;
        }
        if (d < cost) {
            cost = d;
            best = w;
        }
    }
    return best;
}

static void write_kv(int l, int p, const i64 *kv, int updating) {
    if (updating && p > WELLS && p < PREFIX + BLOCK - RECENT)
        selected[p] = nearest(state.layer + l, kv);
    i64 k[WIDTH];
    rope(kv, M.tab, p, k);
    p += l * M.TMAX;
    level4(k, M.KT + p * WIDTH, M.KS + p * HEADS);
    level4(kv + WIDTH, M.VT + p * WIDTH, M.VS + p * HEADS);
}

// Both operands are in [-4,4]. Move the sign to the signed operand
// so VNNI can take exact unsigned x signed products without an offset.
static inline int score_dot(const int8_t *a, const int8_t *b) {
#ifdef FIELD_VNNI
    __m256i sum = _mm256_setzero_si256();
    for (int j = 0; j < DIM; j += 32) {
        __m256i x = _mm256_loadu_si256((const __m256i *)(a + j));
        __m256i y = _mm256_loadu_si256((const __m256i *)(b + j));
        sum = _mm256_dpbusd_epi32(sum, _mm256_abs_epi8(x), _mm256_sign_epi8(y, x));
    }
    __m128i lo = _mm_add_epi32(_mm256_castsi256_si128(sum), _mm256_extracti128_si256(sum, 1));
    lo = _mm_hadd_epi32(lo, lo);
    return _mm_cvtsi128_si32(_mm_hadd_epi32(lo, lo));
#else
    return dot8(a, b, DIM);
#endif
}

static void attend(int i, int prefix, int prior, int l) {
    i64 out[WIDTH], score[CAP], acc[DIM];
    int end = prefix + prior + i + 1;
    int base = l * M.TMAX;
    for (int h = 0; h < HEADS; h++) {
        int skip = prefix && M.L[l].win[h] ? WELLS : 0;
        i64 mx = INT64_MIN, sum = 0;
        for (int j = 0; j < end; j++) {
            if (j == 1)
                j += skip;
            i64 dot = score_dot(query[i] + h * DIM, M.KT + (base + j) * WIDTH + h * DIM);
            score[j] = rshr(dot * qs[i][h] * M.KS[(base + j) * HEADS + h] * isqd(DIM), 23);
            if (score[j] > mx)
                mx = score[j];
        }
        for (int j = 0; j < end; j++) {
            if (j == 1)
                j += skip;
            score[j] = iexp(score[j] - mx);
            sum += score[j];
        }
        memset(acc, 0, sizeof(acc));
        for (int j = 0; j < end; j++) {
            if (j == 1)
                j += skip;
            i64 a = ((score[j] << 15) + (sum >> 1)) / sum * M.VS[(base + j) * HEADS + h];
            if (!a)
                continue;
            const int8_t *v = M.VT + (base + j) * WIDTH + h * DIM;
            for (int t = 0; t < DIM; t++)
                acc[t] += a * v[t];
        }
        for (int t = 0; t < DIM; t++)
            out[h * DIM + t] = clampv(rshr(acc[t], 11), I32MAX);
    }
    scale[i] = quant(out, WIDTH, q8[i]);
}

// Select a cluster on 16 evenly spaced components of the pre-rotation
// key. Store sums for the entire key and value, with one update per block.
static void compact(History *s, int prefix) {
    if (!prefix)
        for (int t = 0; t < 1 + WELLS; t++)
            for (int j = 0; j < 2 * WIDTH; j++)
                s->raw[t][j] = qkv[t][WIDTH + j];
    for (int t = prefix ? -RECENT : 1; t < BLOCK - RECENT; t++) {
        int best = prefix ? selected[PREFIX + t] : nearest(s, qkv[t] + WIDTH);
        s->mass[best]++;
        for (int j = 0; j < 2 * WIDTH; j++)
            s->sums[best][j] += t < 0 ? s->raw[PREFIX + t][j] : qkv[t][WIDTH + j];
    }
    for (int w = 0; w < WELLS; w++)
        if (s->mass[w]) {
            i64 m = s->mass[w];
            for (int j = 0; j < 2 * WIDTH; j++) {
                i64 v = s->sums[w][j];
                s->raw[1 + w][j] = isign(v) * ((iabs(v) + m / 2) / m);
            }
        }
    for (int t = 0; t < RECENT; t++)
        for (int j = 0; j < 2 * WIDTH; j++)
            s->raw[1 + WELLS + t][j] = qkv[BLOCK - RECENT + t][WIDTH + j];
}

// Forward all layers for a block. Only a complete ingestion block commits.
// A read can include recalled ids, the question and previously generated ids.
static int run_layers(const i32 *ids, int n, int commit, int prior, int prefix, int install,
                      int depth, int8_t *features) {
    if (prior < 0 || prior >= BLOCK || n <= 0 || n > BLOCK - prior || (commit && n != BLOCK))
        return -1;
    for (int i = 0; i < n; i++)
        if (ids[i] < 0 || ids[i] >= M.V)
            return -1;
#pragma omp parallel
    {
#pragma omp for
        for (int i = 0; i < n; i++) {
            static const int8_t tr[] = {0, 1, -1, 0};
            const uint8_t *e = M.E + ids[i] * WIDTH / 4;
            for (int j = 0; j < WIDTH; j++)
                residual[i][j] = clampv(rshr(tr[(e[j / 4] >> (2 * (j % 4))) & 3] * M.eE[ids[i]], 16), I32MAX);
        }
        for (int l = 0; l < depth; l++) {
            Layer *L = M.L + l;
            Matrix *w = packed[l];
#pragma omp for
            for (int i = 0; i < n; i++) {
                scale[i] = norm(residual[i], L->ga, q8[i]);
                if (features)
                    memcpy(features + (l * n + i) * WIDTH, q8[i], WIDTH);
            }
            mm(w[0], 3 * WIDTH, n, 0);
#pragma omp for
            for (int p = install ? 0 : prefix + prior; p < prefix + prior + n; p++) {
                if (p < prefix) {
                    i64 kv[2 * WIDTH];
                    for (int j = 0; j < 2 * WIDTH; j++)
                        kv[j] = state.layer[l].raw[p][j];
                    write_kv(l, p, kv, commit);
                } else {
                    int i = p - prefix - prior;
                    i64 q[WIDTH];
                    project(i, L->eqkv, 3 * WIDTH, 20, QKV_MAX, qkv[i], NULL);
                    rope(qkv[i], M.tabq, p, q);
                    level4(q, query[i], qs[i]);
                    write_kv(l, p, qkv[i] + WIDTH, commit && prefix);
                }
            }
#pragma omp single nowait
            {
                if (commit)
                    compact(state.layer + l, prefix);
            }
#pragma omp for schedule(dynamic, 4)
            for (int i = 0; i < n; i++)
                attend(i, prefix, prior, l);
            mm(w[1], WIDTH, n, 0);
#pragma omp for
            for (int i = 0; i < n; i++) {
                project(i, L->eo, WIDTH, 16, I32MAX, mid[i], residual[i]);
                scale[i] = norm(mid[i], L->gm, q8[i]);
            }
            mm(w[2], 2 * FF, n, 0);
#pragma omp for
            for (int i = 0; i < n; i++) {
                project(i, L->exy, 2 * FF, 16, P_MAX, act[i], NULL);
                codes(i);
            }
            mm(w[3], WIDTH, n, 1);
#pragma omp for
            for (int i = 0; i < n; i++)
                project(i, L->eC, WIDTH, 22, I32MAX, residual[i], mid[i]);
        }
    }
    if (commit)
        state.seen += n;
    return 0;
}

static int forward_frame(const i32 *ids, int n, int commit, int prior, int prefix, int install) {
    return run_layers(ids, n, commit, prior, prefix, install, LAYERS, NULL);
}

static int forward(const i32 *ids, int n, int commit, int prior) {
    return forward_frame(ids, n, commit, prior, state.seen ? PREFIX : 0, prior == 0);
}

int stream_init(const uint8_t *blob) {
    if (dec_init(blob))
        return -1;
    if (M.D != WIDTH || M.H != HEADS || M.NL != LAYERS || M.F != FF || M.KVQ != 4 || M.QL != 4 || M.D0 != WIDTH ||
        M.CQ != 45 || M.TMAX < CAP)
        return -1;
    for (int l = 0; l < LAYERS; l++) {
        Layer *a = M.L + l;
        packed[l][0] = pack(a->qkv, 3 * WIDTH, WIDTH, 4);
        packed[l][1] = pack(a->o, WIDTH, WIDTH, 4);
        packed[l][2] = pack(a->xy, 2 * FF, WIDTH, 4);
        packed[l][3] = pack(a->C, WIDTH, PAIRS, 2);
    }
    return 0;
}

int stream_ingest(const i32 *ids, int n) {
    if (state.seen < 0 || n < 0 || n % BLOCK || state.seen + n > INT32_MAX)
        return -1;
    for (int i = 0; i < n; i += BLOCK)
        if (forward(ids + i, BLOCK, 1, 0))
            return -1;
    return 0;
}
int stream_block(void) { return BLOCK; }
i64 stream_seen(void) { return state.seen; }
size_t stream_bytes(void) { return sizeof(state); }
void *stream_state(void) { return &state; }
// Only the query driver can reuse a prior contiguous prefix. Ingestion
// and independent reads always begin at prior=0, overwriting stale slots.
static int next_cached(const i32 *ids, int n, int prior, int overlay) {
    if (forward_frame(ids, n, 0, prior, state.seen ? PREFIX : 0, !prior && !overlay))
        return -1;
    M.fa = inorm(residual[n - 1], M.gf, M.fq);
    lin(M.fq, M.fa, M.grp, M.egrp, M.NG, 16, I32MAX, NULL, M.gl);
    return dec_sample(0, 0, 0);
}

int stream_next(const i32 *ids, int n) { return next_cached(ids, n, 0, 0); }

// Frozen representation for continual readouts. Each input stands alone,
// independent of the current ingestion depth. No persistent field writes.
// Depth zero is the normalized token embedding. Intermediate depths
// use the next attention input, and depth LAYERS uses the final norm.
int stream_feature_depth(const i32 *ids, int n, int depth, int8_t *out) {
    if (!M.V || !ids || !out || depth < 0 || depth > LAYERS ||
        run_layers(ids, n, 0, 0, 0, 0, depth, NULL))
        return -1;
    const i64 *gain = depth == LAYERS ? M.gf : M.L[depth].ga;
    for (int i = 0; i < n; i++)
        norm(residual[i], gain, out + i * WIDTH);
    return 0;
}

int stream_features(const i32 *ids, int n, int8_t *out) {
    return stream_feature_depth(ids, n, LAYERS, out);
}

// Layer-major [LAYERS+1, n, WIDTH]. Capacity is measured in bytes.
int stream_feature_stack(const i32 *ids, int n, int8_t *out, size_t capacity) {
    if (!M.V || !ids || !out || n < 1 || n > BLOCK ||
        capacity < (size_t)(LAYERS + 1) * n * WIDTH ||
        run_layers(ids, n, 0, 0, 0, 0, LAYERS, out))
        return -1;
    for (int i = 0; i < n; i++)
        norm(residual[i], M.gf, out + (LAYERS * n + i) * WIDTH);
    return 0;
}

// Compare every residual component with the unbatched model. With a
// checkpoint, materialize its prefix in the reference layout and let the
// local window grow one position at a time, excluding the eight wells.
int stream_check(const i32 *ids, int n) {
    if (forward(ids, n, 0, 0))
        return -1;
    int prefix = state.seen ? PREFIX : 0;
    const i64 *original[LAYERS];
    i64 windows[LAYERS][HEADS];
    for (int l = 0; l < LAYERS; l++) {
        original[l] = M.L[l].win;
        if (!prefix)
            continue;
        M.L[l].win = windows[l];
        for (int p = 0; p < prefix; p++) {
            i64 kv[2 * WIDTH], k[WIDTH];
            for (int j = 0; j < 2 * WIDTH; j++)
                kv[j] = state.layer[l].raw[p][j];
            rope(kv, M.tab, p, k);
            size_t row = l * M.TMAX + p;
            levels(k, M.KVQ, M.KT + row * WIDTH, M.KS + row * HEADS);
            levels(kv + WIDTH, M.KVQ, M.VT + row * WIDTH, M.VS + row * HEADS);
        }
    }
    int result = 0;
    M.pos = prefix;
    for (int i = 0; i < n; i++) {
        for (int l = 0; l < LAYERS; l++)
            for (int h = 0; h < HEADS; h++)
                windows[l][h] = original[l][h] ? RECENT + i + 1 : 0;
        if (dec_feed(ids[i]) || memcmp(residual[i], M.x, WIDTH * sizeof(i64))) {
            result = i + 1;
            break;
        }
    }
    for (int l = 0; l < LAYERS; l++)
        M.L[l].win = original[l];
    M.pos = 0;
    return result;
}
