// The integer hybrid's decoder for the browser (WebAssembly; docs/hf_space.md "In the browser").
//
// One row, one token at a time, with the ternary / 9-level K / V cache: the integers of the numpy spec
// tern/intref_hybrid_decode.py Decoder.step and of examples/hybrid_int_gen.tern, and their sampler (the two-level head:
// tern/intref_head2.py sample / greedy, the counter-based PRNG of intref_bwd), so a prompt, temperature, top-k and seed
// give the tokens the tern decoder gives. The weights are export_web.py's blob. Every operation below names the spec
// function it follows; division is Python's floor division (fdiv), shifts arithmetic, rshr rounds half up.
//
// C, not tern: tern has no WebAssembly target. Built by build_wasm.sh (emscripten, -msimd128); also builds natively
// (cc -O2 -fwrapv decoder.c test_native.c) for the checks against the tern decoder.

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#ifdef __wasm_simd128__
#include <wasm_simd128.h>
#endif
#ifdef __EMSCRIPTEN__
#include <emscripten.h>
#define EXPORT EMSCRIPTEN_KEEPALIVE
#else
#define EXPORT
#endif

typedef int64_t i64;
typedef int32_t i32;

// the tool nets (tool_nets.c, docs/hf_space.md "Tools in the browser"): fed beside the hybrid, they force a token
// (the arbiter) or mask the reserved tokens' member scores
int tn_enabled(void);
int tn_feed(i64 tok, i64 p);
i64 tn_forced(void);
i64 tn_mask_score(i64 id, i64 score);
void tn_reset(void);

#define I32MAX ((i64)2147483647)
#define QKV_MAX (((i64)1 << 20) - 1)
#define P_MAX (((i64)1 << 24) - 1)
#define EPS2 42950          // intref EPS2: 1e-5 in Q32
#define EPS_CODE 4295       // intref_hybrid EPS_CODE: 1e-6 in Q32
#define LN2_S 45426
#define PBITS 15
#define F_P2 30             // intref_head2 F_P

static const i64 EXP_C[4] = {127494503, 515997870, 1070942615, 1073682383};

// ------------------------------------------------------------------ primitives (tern/intref.py)

static inline i64 rshr(i64 v, int s) { return s > 0 ? (v + ((i64)1 << (s - 1))) >> s : v; }
static inline i64 fdiv(i64 a, i64 b) { i64 q = a / b; return (a % b != 0 && ((a < 0) != (b < 0))) ? q - 1 : q; }
static inline i64 clampv(i64 v, i64 lim) { return v > lim ? lim : v < -lim ? -lim : v; }
static inline i64 sat32(i64 v) { return v > I32MAX ? I32MAX : v < -I32MAX - 1 ? -I32MAX - 1 : v; }
static inline i64 iabs(i64 v) { return v < 0 ? -v : v; }
static inline i64 isign(i64 v) { return (v > 0) - (v < 0); }
static inline int bitlen(i64 a) { return a <= 0 ? 0 : 64 - __builtin_clzll((uint64_t)a); }

static i64 isqrt(i64 a) {                       // floor(sqrt(a)), a >= 0
    if (a <= 0) return 0;
    i64 x = (i64)sqrt((double)a);
    while (x > 0 && x * x > a) x--;
    while ((x + 1) * (x + 1) <= a) x++;
    return x;
}

static i64 iexp(i64 d) {                        // intref.iexp: exp(d / 2^16) Q30, d <= 0
    i64 z = fdiv(-d, LN2_S), r = d + z * LN2_S, y = EXP_C[0];
    for (int i = 1; i < 4; i++) y = rshr(y * r, 16) + EXP_C[i];
    return z > 40 ? 0 : rshr(y, (int)(z < 40 ? z : 40));
}

static uint32_t lowbias32(uint32_t x) {        // intref_bwd.lowbias32
    x ^= x >> 16; x *= 0x7FEB352Du; x ^= x >> 15; x *= 0x846CA68Bu; x ^= x >> 16;
    return x;
}

// ------------------------------------------------------------------ the model

enum { MAXL = 32 };
typedef struct {
    const int8_t *qkv, *o, *xy, *C;
    const i64 *ga, *gm, *eqkv, *eo, *exy, *eC, *win;
} Layer;

static struct {
    i64 V, D, NL, H, DH, F, KVQ, CQ, D0, NG, S, QL, TMAX, SINKS;
    const uint8_t *E;                       // packed trits
    const i64 *eE, *egrp, *gf;
    const int8_t *grp;
    const i32 *members, *tab, *tabq;
    Layer L[MAXL];
    int8_t *KT, *VT;                        // (NL, TMAX, D) levels
    i32 *KS, *VS;                           // (NL, TMAX, H) scales
    i64 pos;
    // work
    i64 *x, *v, *qkv, *q, *k, *vv, *O, *xm, *pp, *acc, *mult, *d, *e, *fqa;
    int8_t *q8, *qn, *row8;
    int16_t *xy16;
    i64 *gl, *tok;
    i64 fa;
    int8_t *fq;
} M;

static const uint8_t *take(const uint8_t **p, size_t n) {
    const uint8_t *r = *p;
    *p += (n + 15) & ~(size_t)15;
    return r;
}

// the blob of export_web.py: 0 on success
EXPORT int dec_init(const uint8_t *blob) {
    const i64 *h = (const i64 *)blob;
    if (h[0] != 0x7465726E68796231LL) return 1;
    M.V = h[1]; M.D = h[2]; M.NL = h[3]; M.H = h[4]; M.DH = h[5]; M.F = h[6]; M.KVQ = h[7]; M.CQ = h[8];
    M.D0 = h[9]; M.NG = h[10]; M.S = h[11]; M.QL = h[12]; M.TMAX = h[13]; M.SINKS = h[14];
    if (M.NL > MAXL || M.D % 16 || M.QL <= 0) return 2;
    const uint8_t *p = blob + 32 * 8;
    i64 D = M.D, F2 = M.F * M.F;
    M.E = take(&p, (size_t)(M.V * D / 4));
    M.eE = (const i64 *)take(&p, M.V * 8);
    M.grp = (const int8_t *)take(&p, M.NG * D);
    M.egrp = (const i64 *)take(&p, M.NG * 8);
    M.members = (const i32 *)take(&p, M.NG * M.S * 4);
    M.gf = (const i64 *)take(&p, D * 8);
    for (int l = 0; l < M.NL; l++) {
        Layer *L = &M.L[l];
        L->ga = (const i64 *)take(&p, D * 8);
        L->gm = (const i64 *)take(&p, D * 8);
        L->qkv = (const int8_t *)take(&p, 3 * D * D); L->eqkv = (const i64 *)take(&p, 3 * D * 8);
        L->o = (const int8_t *)take(&p, D * D); L->eo = (const i64 *)take(&p, D * 8);
        L->xy = (const int8_t *)take(&p, 2 * M.F * D); L->exy = (const i64 *)take(&p, 2 * M.F * 8);
        L->C = (const int8_t *)take(&p, D * F2); L->eC = (const i64 *)take(&p, D * 8);
        L->win = (const i64 *)take(&p, M.H * 8);
    }
    size_t tn = (size_t)(M.TMAX * M.DH / 2 * 2) * 4;
    M.tab = (const i32 *)take(&p, tn);
    M.tabq = (const i32 *)take(&p, tn);
    size_t cache = (size_t)(M.NL * M.TMAX);
    M.KT = calloc(cache * D, 1); M.VT = calloc(cache * D, 1);
    M.KS = calloc(cache * M.H, 4); M.VS = calloc(cache * M.H, 4);
    i64 W = 3 * D > F2 ? 3 * D : F2;
    M.x = malloc(D * 8); M.v = malloc(W * 8); M.qkv = malloc(3 * D * 8); M.q = malloc(D * 8); M.k = malloc(D * 8);
    M.vv = malloc(D * 8); M.O = malloc(D * 8); M.xm = malloc(D * 8); M.pp = malloc(2 * M.F * 8);
    M.acc = malloc(W * 8); M.mult = malloc(W * 8); M.d = malloc(M.TMAX * 8); M.e = malloc(M.TMAX * 8);
    M.q8 = malloc(D); M.qn = malloc(D); M.row8 = malloc(D); M.xy16 = malloc(F2 * 2 + 32);
    M.gl = malloc(M.NG * 8); M.tok = malloc(M.S * 8); M.fq = malloc(D);
    M.pos = 0;
    return M.KT && M.VT && M.KS && M.VS ? 0 : 3;
}

EXPORT i64 dec_tmax(void) { return M.TMAX; }
EXPORT i64 dec_pos(void) { return M.pos; }
// truncate the cache to keep positions (append-only: positions past keep are overwritten as they are fed again)
EXPORT void dec_keep(i64 keep) { if (keep >= 0 && keep < M.pos) { M.pos = keep; tn_reset(); } }

// ------------------------------------------------------------------ dot products

static inline i32 dot8(const int8_t *a, const int8_t *b, int n) {     // n a multiple of 16
#ifdef __wasm_simd128__
    v128_t s = wasm_i32x4_splat(0);
    for (int i = 0; i < n; i += 16) {
        v128_t x = wasm_v128_load(a + i), y = wasm_v128_load(b + i);
        s = wasm_i32x4_add(s, wasm_i32x4_dot_i16x8(wasm_i16x8_extend_low_i8x16(x), wasm_i16x8_extend_low_i8x16(y)));
        s = wasm_i32x4_add(s, wasm_i32x4_dot_i16x8(wasm_i16x8_extend_high_i8x16(x), wasm_i16x8_extend_high_i8x16(y)));
    }
    return wasm_i32x4_extract_lane(s, 0) + wasm_i32x4_extract_lane(s, 1) + wasm_i32x4_extract_lane(s, 2) +
           wasm_i32x4_extract_lane(s, 3);
#else
    i32 s = 0;
    for (int i = 0; i < n; i++) s += a[i] * b[i];
    return s;
#endif
}

static inline i32 dot16x8(const int16_t *a, const int8_t *b, int n) { // n a multiple of 16; |a| <= 2025
#ifdef __wasm_simd128__
    v128_t s = wasm_i32x4_splat(0);
    for (int i = 0; i < n; i += 16) {
        v128_t y = wasm_v128_load(b + i);
        s = wasm_i32x4_add(s, wasm_i32x4_dot_i16x8(wasm_v128_load(a + i), wasm_i16x8_extend_low_i8x16(y)));
        s = wasm_i32x4_add(s, wasm_i32x4_dot_i16x8(wasm_v128_load(a + i + 8), wasm_i16x8_extend_high_i8x16(y)));
    }
    return wasm_i32x4_extract_lane(s, 0) + wasm_i32x4_extract_lane(s, 1) + wasm_i32x4_extract_lane(s, 2) +
           wasm_i32x4_extract_lane(s, 3);
#else
    i32 s = 0;
    for (int i = 0; i < n; i++) s += a[i] * b[i];
    return s;
#endif
}

// ------------------------------------------------------------------ forward ops (tern/intref_hybrid.py)

// intref_train.inorm (n = D0): q8, returns a
static i64 inorm(const i64 *x, const i64 *g, int8_t *q8) {
    i64 D = M.D, m = 0, mx = 0, ss = 0;
    for (int i = 0; i < D; i++) {
        M.v[i] = sat32(rshr(x[i] * g[i], 16));
        if (iabs(M.v[i]) > m) m = iabs(M.v[i]);
        if (iabs(x[i]) > mx) mx = iabs(x[i]);
    }
    int s = bitlen(mx) - 24;
    if (s < 0) s = 0;
    for (int i = 0; i < D; i++) { i64 z = rshr(x[i], s); ss += z * z; }
    i64 ms = fdiv(ss, M.D0) + ((i64)EPS2 >> (2 * s));
    i64 rms = isqrt(ms << 14) << s;
    i64 a = m > 0 ? fdiv(m << 31, 127 * rms) : 0;
    i64 R = m > 0 ? ((i64)127 << 32) / m : 0;
    for (int i = 0; i < D; i++) q8[i] = (int8_t)(isign(M.v[i]) * ((iabs(M.v[i]) * R + ((i64)1 << 31)) >> 32));
    return a;
}

// intref_hybrid.lin: out[o] = clamp(rshr(acc mult, s2), lim) (+ res, clamped), rows o of W8 (n_out, D)
static void lin(const int8_t *q8, i64 a, const int8_t *W8, const i64 *e, int n_out, int s2, i64 lim, const i64 *res,
                i64 *out) {
    int D = (int)M.D;
    for (int o = 0; o < n_out; o++) {
        i64 acc = dot8(q8, W8 + (size_t)o * D, D);
        i64 mult = rshr(a * e[o], 24);
        i64 y = clampv(rshr(acc * mult, s2), lim);
        out[o] = res ? clampv(res[o] + y, I32MAX) : y;
    }
}

// intref_hybrid.quant: absmax int8 of a Q16 row, unit (m << 8) // 127
static i64 quant(const i64 *v, int n, int8_t *q8) {
    i64 m = 0;
    for (int i = 0; i < n; i++) if (iabs(v[i]) > m) m = iabs(v[i]);
    i64 R = m > 0 ? ((i64)127 << 32) / m : 0;
    for (int i = 0; i < n; i++) q8[i] = (int8_t)(isign(v[i]) * ((iabs(v[i]) * R + ((i64)1 << 31)) >> 32));
    return (m << 8) / 127;
}

// Decoder.rope_rows on one row at position pos (table (TMAX, DH/2, 2))
static void rope(const i64 *x, const i32 *tab, i64 pos, i64 *out) {
    int hd = (int)M.DH / 2;
    const i32 *t = tab + pos * hd * 2;
    for (int h = 0; h < M.H; h++) {
        const i64 *v = x + h * M.DH;
        i64 *o = out + h * M.DH;
        for (int j = 0; j < hd; j++) {
            i64 c = t[2 * j], s = t[2 * j + 1], x1 = v[j], x2 = v[hd + j];
            o[j] = clampv(rshr(x1 * c - x2 * s, 14), QKV_MAX);
            o[hd + j] = clampv(rshr(x1 * s + x2 * c, 14), QKV_MAX);
        }
    }
}

// intref_hybrid.levels (L > 1) per head vector, then Decoder.scale_levels: the levels n_ (int8) and scale s_
static void levels(const i64 *z, i64 L, int8_t *n_, i32 *s_) {
    for (int h = 0; h < M.H; h++) {
        const i64 *v = z + h * M.DH;
        i64 Mx = 0;
        for (int j = 0; j < M.DH; j++) if (iabs(v[j]) > Mx) Mx = iabs(v[j]);
        i64 den = 2 * Mx > 1 ? 2 * Mx : 1, sc = fdiv(2 * Mx + L, 2 * L), zm = 0;
        i64 zh[256];
        for (int j = 0; j < M.DH; j++) {
            zh[j] = isign(v[j]) * fdiv(2 * L * iabs(v[j]) + Mx, den) * sc;
            if (iabs(zh[j]) > zm) zm = iabs(zh[j]);
        }
        i64 s = fdiv(zm, L), sd = s > 1 ? s : 1;
        for (int j = 0; j < M.DH; j++) n_[h * M.DH + j] = (int8_t)fdiv(zh[j], sd);
        s_[h] = (i32)s;
    }
}

static i64 isqd(i64 dh) { return isqrt(((i64)1 << 30) / dh); }    // intref_hybrid.isq
static i64 sqd(i64 D) { return isqrt(D << 28); }                  // intref_hybrid.sqd

// Decoder.forward_rows for one token at M.pos: the final norm's q8 / unit (M.fq, M.fa) and the group scores M.gl
EXPORT int dec_feed(i64 tok) {
    if (M.pos >= M.TMAX || tok < 0 || tok >= M.V) return 1;
    i64 D = M.D, H = M.H, DH = M.DH, F = M.F, p0 = M.pos, Lk = p0 + 1;
    const uint8_t *er = M.E + tok * D / 4;                       // embed: rshr(E8 e, 16), clamped
    static const int8_t TR[4] = {0, 1, -1, 0};
    for (int i = 0; i < D; i++) M.x[i] = clampv(rshr((i64)TR[(er[i >> 2] >> (2 * (i & 3))) & 3] * M.eE[tok], 16),
                                                I32MAX);
    i64 isq = isqd(DH), sq = sqd(M.D0);
    for (int l = 0; l < M.NL; l++) {
        Layer *L = &M.L[l];
        i64 ha = inorm(M.x, L->ga, M.q8);
        lin(M.q8, ha, L->qkv, L->eqkv, (int)(3 * D), 20, QKV_MAX, NULL, M.qkv);
        rope(M.qkv, M.tabq, p0, M.q);
        rope(M.qkv + D, M.tab, p0, M.k);
        size_t c = (size_t)(l * M.TMAX + p0);
        levels(M.k, M.KVQ, M.KT + c * D, M.KS + c * H);
        levels(M.qkv + 2 * D, M.KVQ, M.VT + c * D, M.VS + c * H);
        i32 qs[64];
        levels(M.q, M.QL, M.qn, qs);                              // q_quant + scale_levels_q
        for (int h = 0; h < H; h++) {
            i64 W = L->win[h], mx = INT64_MIN, Ss = 0;
            int j0 = W > 0 ? (int)(p0 - W + 1 > 0 ? p0 - W + 1 : 0) : 0;
            // the keys: local heads (W > 0) j > p0 - W and the sinks j < SINKS; global heads every j <= p0
            for (int j = 0; j < Lk; j++) {
                if (W > 0 && j < j0 && j >= M.SINKS) { j = j0 - 1; continue; }
                size_t cj = (size_t)(l * M.TMAX + j);
                i64 dd = (i64)dot8(M.qn + h * DH, M.KT + cj * D + h * DH, (int)DH) * qs[h] * M.KS[cj * H + h];
                M.d[j] = rshr(dd * isq, 23);
                if (M.d[j] > mx) mx = M.d[j];
            }
            for (int j = 0; j < Lk; j++) {
                if (W > 0 && j < j0 && j >= M.SINKS) { j = j0 - 1; continue; }
                M.e[j] = iexp(M.d[j] - mx);
                Ss += M.e[j];
            }
            i64 acc[256];
            memset(acc, 0, sizeof(acc));
            for (int j = 0; j < Lk; j++) {
                if (W > 0 && j < j0 && j >= M.SINKS) { j = j0 - 1; continue; }
                size_t cj = (size_t)(l * M.TMAX + j);
                i64 pw = fdiv((M.e[j] << PBITS) + (Ss >> 1), Ss) * M.VS[cj * H + h];
                if (!pw) continue;
                const int8_t *vt = M.VT + cj * D + h * DH;
                for (int t = 0; t < DH; t++) acc[t] += pw * vt[t];
            }
            for (int t = 0; t < DH; t++) M.O[h * DH + t] = clampv(rshr(acc[t], PBITS - 4), I32MAX);
        }
        i64 ao = quant(M.O, (int)D, M.q8);
        lin(M.q8, ao, L->o, L->eo, (int)D, 16, I32MAX, M.x, M.xm);
        i64 ma = inorm(M.xm, L->gm, M.q8);
        lin(M.q8, ma, L->xy, L->exy, (int)(2 * F), 16, P_MAX, NULL, M.pp);
        i64 c8[2][128], ac[2];
        for (int hh = 0; hh < 2; hh++) {                          // intref_hybrid.codes
            const i64 *P = M.pp + hh * F;
            i64 m = 0, s2 = 0;
            for (int i = 0; i < F; i++) { if (iabs(P[i]) > m) m = iabs(P[i]); s2 += P[i] * P[i]; }
            i64 R = m > 0 ? (M.CQ << 32) / m : 0;
            for (int i = 0; i < F; i++) c8[hh][i] = isign(P[i]) * ((iabs(P[i]) * R + ((i64)1 << 31)) >> 32);
            i64 nn = isqrt(s2 + EPS_CODE);
            ac[hh] = fdiv(m << 32, M.CQ * nn);
        }
        for (int i = 0; i < F; i++)                                // pair
            for (int j = 0; j < F; j++) M.xy16[i * F + j] = (int16_t)(c8[0][i] * c8[1][j]);
        i64 axy = rshr(ac[0] * ac[1], 24), a2 = rshr(axy * sq, 14);
        int F2 = (int)(F * F);
        for (int o = 0; o < D; o++) {                              // cube
            i64 acc = dot16x8(M.xy16, L->C + (size_t)o * F2, F2);
            i64 mult = rshr(a2 * L->eC[o], 34);
            M.x[o] = clampv(M.xm[o] + clampv(rshr(acc * mult, 22), I32MAX), I32MAX);
        }
    }
    M.fa = inorm(M.x, M.gf, M.fq);
    lin(M.fq, M.fa, M.grp, M.egrp, (int)M.NG, 16, I32MAX, NULL, M.gl);
    M.pos = Lk;
    if (tn_enabled() && tn_feed(tok, p0)) return 2;              // the tool nets at the same position
    return 0;
}

// the token scores of group g (members order), lin over E's rows
static void group_scores(int g, i64 *out) {
    i64 D = M.D;
    for (int t = 0; t < M.S; t++) {
        i64 v = M.members[g * M.S + t];
        const uint8_t *er = M.E + v * D / 4;
        for (int i = 0; i < D; i += 4) {
            uint8_t b = er[i >> 2];
            M.row8[i] = (int8_t)((b & 3) == 2 ? -1 : (b & 3));
            M.row8[i + 1] = (int8_t)(((b >> 2) & 3) == 2 ? -1 : ((b >> 2) & 3));
            M.row8[i + 2] = (int8_t)(((b >> 4) & 3) == 2 ? -1 : ((b >> 4) & 3));
            M.row8[i + 3] = (int8_t)(((b >> 6) & 3) == 2 ? -1 : ((b >> 6) & 3));
        }
        i64 acc = dot8(M.fq, M.row8, (int)D);
        i64 mult = rshr(M.fa * M.eE[v], 24);
        out[t] = clampv(rshr(acc * mult, 16), I32MAX);
    }
    if (tn_enabled()) for (int t = 0; t < M.S; t++) out[t] = tn_mask_score(M.members[g * M.S + t], out[t]);
}

// ------------------------------------------------------------------ sampling (intref_hybrid_decode.sample, intref_head2)

static i64 *g_lv;
static int cmp_desc(const void *a, const void *b) {             // by score descending, ties by the lower index
    i64 x = g_lv[*(const int *)a], y = g_lv[*(const int *)b];
    if (x != y) return x > y ? -1 : 1;
    return *(const int *)a - *(const int *)b;
}

static int sample1(i64 *lg, int n, i64 temp, i64 top_k, i64 seed, i64 ctr, int row) {
    static int idx[4096];
    static i64 w[4096];
    int k = (top_k <= 0 || top_k >= n) ? n : (int)top_k;
    for (int i = 0; i < n; i++) idx[i] = i;
    g_lv = lg;
    qsort(idx, n, sizeof(int), cmp_desc);
    i64 S = 0, top = lg[idx[0]];
    for (int i = 0; i < k; i++) { w[i] = rshr(iexp(fdiv((lg[idx[i]] - top) << 16, temp)), 10); S += w[i]; }
    uint64_t sd = (uint64_t)seed;
    uint32_t key = lowbias32((uint32_t)sd ^ lowbias32((uint32_t)ctr)) ^ (uint32_t)(sd >> 32);
    i64 r = (i64)lowbias32((uint32_t)row + key) >> 8;
    i64 u = (r * S) >> 24, cum = 0;
    for (int i = 0; i < k; i++) { cum += w[i]; if (cum > u) return idx[i]; }
    return idx[k - 1];
}

static void isoft(const i64 *s, int n, i64 *out) {               // intref_head2.isoft, f = 30
    i64 m = s[0], S = 0;
    for (int i = 1; i < n; i++) if (s[i] > m) m = s[i];
    for (int i = 0; i < n; i++) { out[i] = iexp(s[i] - m); S += out[i]; }
    for (int i = 0; i < n; i++) out[i] = fdiv((out[i] << F_P2) + (S >> 1), S);
}

// the next token: temp Q16 (<= 0: the certified greedy of intref_head2.greedy), top_k (0: all), the seed; the
// sampler's counter is the position (Decoder.pos). With the tool nets on, a forced token is the next token (it leads
// every other by 2B under the readout), else the reserved tokens are masked (group_scores)
EXPORT i64 dec_sample(i64 temp, i64 top_k, double seedd) {
    i64 seed = (i64)seedd, ctr = M.pos;
    if (tn_enabled() && tn_forced() >= 0) return tn_forced();
    if (temp > 0) {
        int g = sample1(M.gl, (int)M.NG, temp, top_k, seed, ctr, 0);
        group_scores(g, M.tok);
        int j = sample1(M.tok, (int)M.S, temp, top_k, seed, ctr, 1);
        return M.members[g * M.S + j];
    }
    static i64 pg[1024], pt[4096];
    static int ord[1024];
    isoft(M.gl, (int)M.NG, pg);
    for (int i = 0; i < M.NG; i++) ord[i] = i;
    g_lv = pg;
    qsort(ord, M.NG, sizeof(int), cmp_desc);
    i64 best_p = -1, best_t = -1;
    for (int oi = 0; oi < M.NG; oi++) {
        int g = ord[oi];
        if (pg[g] < best_p) break;
        group_scores(g, M.tok);
        isoft(M.tok, (int)M.S, pt);
        i64 mx = -1, tk = -1;
        for (int t = 0; t < M.S; t++) {
            i64 p = rshr(pg[g] * pt[t], F_P2), id = M.members[g * M.S + t];
            if (p > mx || (p == mx && id < tk)) { mx = p; tk = id; }
        }
        if (mx > best_p || (mx == best_p && tk < best_t)) { best_p = mx; best_t = tk; }
    }
    return best_t;
}

EXPORT void *dec_alloc(double n) { return malloc((size_t)n); }
