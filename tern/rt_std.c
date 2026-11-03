// Standard library for compiled tern programs: program arguments and environment, strings,
// files, float math, a seeded PRNG and time. Semantics must match tern/stdlib.py exactly;
// tests/test_stdlib.py checks this differentially.
//
// Strings are NUL-terminated UTF-8 (`const char *`), immutable, allocated with
// rt_alloc_atomic; lengths, indices and offsets are in bytes. Text read from outside
// (files) is checked to be valid UTF-8 without NUL bytes, as the interpreter's decode is.

#include <errno.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <netdb.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <unistd.h>
#include "rt_platform.h"
#include <time.h>

void *rt_alloc(size_t n);
void *rt_alloc_atomic(size_t n);
void rt_error(const char *msg);

typedef struct { int64_t len, cap; int64_t *items; } list_t;  // as in tern/rt.c
typedef struct { int64_t len; int64_t *v; } ints_t;
list_t *rt_list_new(void);
void rt_list_push(list_t *l, int64_t v);

static const int64_t INT_MAX_T = 6078832729528464400LL;  // (3^40 - 1) / 2

static char errbuf[1024];
#define FAIL(...) (snprintf(errbuf, sizeof errbuf, __VA_ARGS__), rt_error(errbuf))

static double bits_to_f(int64_t b) { double d; memcpy(&d, &b, 8); return d; }
static int64_t f_to_bits(double d) { int64_t b; memcpy(&b, &d, 8); return b; }

static char *str_new(const char *p, size_t n) {
    char *s = rt_alloc_atomic(n + 1);
    memcpy(s, p, n);
    s[n] = 0;
    return s;
}

// ---- program arguments and environment

static int std_argc;
static char **std_argv;

// Called first thing in _main with main's argc / argv (x0 / x1 untouched by the prologue).
void rt_args_init(int64_t argc, char **argv) {
    std_argc = (int)argc;
    std_argv = argv;
}

list_t *rt_args(void) {  // the arguments after the program name
    list_t *l = rt_list_new();
    for (int i = 1; i < std_argc; i++) rt_list_push(l, (int64_t)str_new(std_argv[i], strlen(std_argv[i])));
    return l;
}

const char *rt_env(const char *name) {
    const char *v = getenv(name);
    return v ? str_new(v, strlen(v)) : "";
}

int64_t rt_has_env(const char *name) { return getenv(name) ? 1 : -1; }

int64_t rt_exit(int64_t code) {
    fflush(stdout);
    exit((int)code);
}

// ---- strings

// (lengths of long heap strings are remembered: tern/rt_gc.c, rt_gc_strlen)
int64_t rt_gc_strlen(const char *s);

int64_t rt_str_len(const char *s) { return rt_gc_strlen(s); }

int64_t rt_str_get(const char *s, int64_t i) {
    int64_t n = rt_gc_strlen(s);
    if (i < 0 || i >= n) FAIL("index %lld out of range for length %lld", (long long)i, (long long)n);
    return (unsigned char)s[i];
}

const char *rt_str_cat(const char *a, const char *b) {
    size_t n = strlen(a), m = strlen(b);
    char *s = rt_alloc_atomic(n + m + 1);
    memcpy(s, a, n);
    memcpy(s + n, b, m + 1);
    return s;
}

int64_t rt_str_cmp(const char *a, const char *b) {  // bytewise: code point order for UTF-8
    int c = strcmp(a, b);
    return (c > 0) - (c < 0);
}

static int boundary(const char *s, int64_t i) { return ((unsigned char)s[i] & 0xC0) != 0x80; }

const char *rt_substr(const char *s, int64_t start, int64_t end) {
    int64_t n = rt_gc_strlen(s);
    if (start < 0 || start > end || end > n)
        FAIL("substr(%lld, %lld) out of range for length %lld", (long long)start, (long long)end, (long long)n);
    if (!boundary(s, start) || !boundary(s, end))
        FAIL("substr(%lld, %lld) is not on a UTF-8 character boundary", (long long)start, (long long)end);
    return str_new(s + start, (size_t)(end - start));
}

const char *rt_str_slice(const char *s, int64_t lo, int64_t hi) {  // s[lo..hi]: bytes, on char boundaries
    int64_t n = rt_gc_strlen(s);
    if (lo < 0 || lo > hi || hi > n)
        FAIL("slice %lld..%lld out of range for length %lld", (long long)lo, (long long)hi, (long long)n);
    if (!boundary(s, lo) || !boundary(s, hi))
        FAIL("slice %lld..%lld is not on a UTF-8 character boundary", (long long)lo, (long long)hi);
    return str_new(s + lo, (size_t)(hi - lo));
}

// ---- primitives of the standard library written in tern (tern/std/__init__.py PRIMS); split,
// join, replace, trim, starts_with, ends_with, contains, find, try_find are in tern/std/strings.tern

// prim.str_slice: bytes a..b (not checked: the std code passes 0 <= a <= b <= strlen(s))
const char *rt_prim_str_slice(const char *s, int64_t a, int64_t b) { return str_new(s + a, (size_t)(b - a)); }

// prim.str_concat: the strings of a list, concatenated in one allocation
const char *rt_str_concat(const list_t *parts) {
    size_t total = 0;
    for (int64_t i = 0; i < parts->len; i++) total += strlen((const char *)parts->items[i]);
    char *s = rt_alloc_atomic(total + 1), *p = s;
    for (int64_t i = 0; i < parts->len; i++) {
        size_t k = strlen((const char *)parts->items[i]);
        memcpy(p, (const char *)parts->items[i], k);
        p += k;
    }
    *p = 0;
    return s;
}

// prim.hash (with the compiler's per-type helpers for tuples / user types, which combine their
// fields' hashes with rt_hash_mix). Fixed constants: a program behaves the same on every run.
static inline uint64_t mix64(uint64_t x) {  // splitmix64 finalizer
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

int64_t rt_hash_word(int64_t v) { return (int64_t)mix64((uint64_t)v); }

int64_t rt_hash_str(int64_t v) {  // FNV-1a over the bytes, then mixed
    uint64_t h = 0xcbf29ce484222325ULL;
    for (const unsigned char *p = (const unsigned char *)v; *p; p++) h = (h ^ *p) * 0x100000001b3ULL;
    return (int64_t)mix64(h);
}

int64_t rt_hash_mix(int64_t h, int64_t x) {  // combine a running hash with a field's hash
    return (int64_t)mix64((uint64_t)h * 31 + (uint64_t)x);
}

static int all_digits(const char *a, const char *b) {
    if (a == b) return 0;
    for (; a < b; a++)
        if (*a < '0' || *a > '9') return 0;
    return 1;
}

// The parsers and file readers below report failure as a message in err (NULL on success): the
// failing builtins pass it to rt_error, the try_ variants return it as Err(message).
#define ERRLEN 1024
#define ERR(...) (snprintf(err, ERRLEN, __VA_ARGS__), err)

static const char *parse_int(const char *s, int64_t *out, char *err) {
    const char *t = s + (*s == '+' || *s == '-');
    __int128 v = 0;
    size_t n = strlen(t);
    int ok = 0;
    // once |v| > INT_MAX it stays out of range, so clamping there keeps the verdict and avoids overflow
    const __int128 big = (__int128)INT_MAX_T + 1;
    if (n > 2 && t[0] == '0' && t[1] == 't') {
        ok = 1;
        for (const char *c = t + 2; *c && ok; c++) {
            if (*c != '+' && *c != '-' && *c != '0') ok = 0;
            v = v * 3 + (*c == '+') - (*c == '-');
            v = v > big ? big : v < -big ? -big : v;
        }
    } else if (all_digits(t, t + n)) {
        ok = 1;
        for (const char *c = t; *c; c++) {
            v = v * 10 + (*c - '0');
            v = v > big ? big : v;
        }
    }
    if (!ok) return ERR("parse_int(): cannot parse '%s'", s);
    if (*s == '-') v = -v;
    if (v > INT_MAX_T || v < -INT_MAX_T) return ERR("parse_int(): '%s' is out of range", s);
    *out = (int64_t)v;
    return NULL;
}

int64_t rt_parse_int(const char *s) {
    char err[ERRLEN];
    int64_t v = 0;
    if (parse_int(s, &v, err)) rt_error(err);
    return v;
}

static int ieq(const char *a, const char *b) {  // ASCII case-insensitive equality
    for (; *a && *b; a++, b++)
        if ((*a | 0x20) != *b) return 0;
    return *a == *b;
}

static const char *parse_float(const char *s, int64_t *out, char *err) {
    const char *t = s + (*s == '+' || *s == '-');
    int ok = ieq(t, "inf") || ieq(t, "infinity") || ieq(t, "nan");
    if (!ok) {
        const char *e = t;
        while (*e && *e != 'e' && *e != 'E') e++;
        const char *dot = memchr(t, '.', (size_t)(e - t));
        const char *a_end = dot ? dot : e;
        int a_ok = a_end == t || all_digits(t, a_end);
        int b_ok = !dot || dot + 1 == e || all_digits(dot + 1, e);
        int any = a_end != t || (dot && dot + 1 != e);
        ok = a_ok && b_ok && any;
        if (ok && *e) {
            const char *x = e + 1 + (e[1] == '+' || e[1] == '-');
            ok = all_digits(x, x + strlen(x));
        }
    }
    if (!ok) return ERR("parse_float(): cannot parse '%s'", s);
    *out = f_to_bits(strtod(s, NULL));
    return NULL;
}

int64_t rt_parse_float(const char *s) {
    char err[ERRLEN];
    int64_t v = 0;
    if (parse_float(s, &v, err)) rt_error(err);
    return v;
}

static size_t utf8_encode(int64_t c, char *out) {
    if (c < 0x80) { out[0] = (char)c; return 1; }
    if (c < 0x800) { out[0] = (char)(0xC0 | c >> 6); out[1] = (char)(0x80 | (c & 63)); return 2; }
    if (c < 0x10000) {
        out[0] = (char)(0xE0 | c >> 12); out[1] = (char)(0x80 | (c >> 6 & 63)); out[2] = (char)(0x80 | (c & 63));
        return 3;
    }
    out[0] = (char)(0xF0 | c >> 18); out[1] = (char)(0x80 | (c >> 12 & 63));
    out[2] = (char)(0x80 | (c >> 6 & 63)); out[3] = (char)(0x80 | (c & 63));
    return 4;
}

// Length of the valid UTF-8 sequence at p (strict, as Python's decoder: no overlongs,
// surrogates or code points above U+10FFFF), or 0. *cp gets the code point.
static size_t utf8_decode(const unsigned char *p, const unsigned char *end, int64_t *cp) {
    unsigned c = p[0];
    if (c < 0x80) { *cp = c; return 1; }
    size_t n = c >= 0xC2 && c <= 0xDF ? 2 : c >= 0xE0 && c <= 0xEF ? 3 : c >= 0xF0 && c <= 0xF4 ? 4 : 0;
    if (!n || (size_t)(end - p) < n) return 0;
    int64_t v = c & (0x7F >> n);
    for (size_t i = 1; i < n; i++) {
        if ((p[i] & 0xC0) != 0x80) return 0;
        v = v << 6 | (p[i] & 63);
    }
    if ((n == 3 && (v < 0x800 || (v >= 0xD800 && v <= 0xDFFF))) || (n == 4 && (v < 0x10000 || v > 0x10FFFF)))
        return 0;
    *cp = v;
    return n;
}

const char *rt_chr(int64_t c) {
    if (c <= 0 || c > 0x10FFFF || (c >= 0xD800 && c <= 0xDFFF))
        FAIL("chr(): %lld is not a Unicode scalar value (or is 0)", (long long)c);
    char buf[4];
    return str_new(buf, utf8_encode(c, buf));
}

int64_t rt_ord(const char *s) {
    size_t n = strlen(s);
    int64_t cp = 0;
    if (!n || utf8_decode((const unsigned char *)s, (const unsigned char *)s + n, &cp) != n)
        FAIL("ord() needs a single character, got %zu bytes", n);
    return cp;
}

// ---- str(x) / show(x): the same text print writes

const char *rt_show_int(int64_t x) {
    char buf[32];
    return str_new(buf, (size_t)snprintf(buf, sizeof buf, "%lld", (long long)x));
}

const char *rt_show_trit(int64_t t) { return t > 0 ? "'+'" : t < 0 ? "'-'" : "'0'"; }
const char *rt_show_logic(int64_t t) { return t > 0 ? "true" : t < 0 ? "false" : "unknown"; }

// Python's repr(float), as rt_print_float in tern/rt.c (keep the two in step).
static size_t float_repr(double x, char *out) {
    if (isnan(x)) return (size_t)sprintf(out, "nan");
    if (isinf(x)) return (size_t)sprintf(out, x < 0 ? "-inf" : "inf");
    char buf[64];
    int p;
    for (p = 1; p <= 17; p++) {
        snprintf(buf, sizeof buf, "%.*e", p - 1, x);
        double r = strtod(buf, NULL);
        if (r == x) break;
        char *ep = strchr(buf, 'e');
        int e10 = atoi(ep + 1), neg = buf[0] == '-', found = 0;
        unsigned long long m = 0, top = 1;
        for (char *c = buf + neg; c < ep; c++)
            if (*c != '.') m = m * 10 + (unsigned long long)(*c - '0');
        for (int i = 1; i < p; i++) top *= 10;
        int first = (r < x) != neg ? 1 : -1;
        for (int k = 0; k < 2 && !found; k++) {
            unsigned long long d = m + (k == 0 ? first : -first);
            if (d < top || d >= top * 10) continue;
            char cand[64];
            snprintf(cand, sizeof cand, "%s%llue%d", neg ? "-" : "", d, e10 - (p - 1));
            if (strtod(cand, NULL) == x) {
                char ds[32];
                snprintf(ds, sizeof ds, "%llu", d);
                snprintf(buf, sizeof buf, "%s%c%s%se%+03d", neg ? "-" : "", ds[0], p > 1 ? "." : "", ds + 1, e10);
                found = 1;
            }
        }
        if (found) break;
    }
    char digits[32], *d = digits, *o = out;
    const char *s = buf;
    int neg = *s == '-';
    if (neg) s++;
    for (; *s && *s != 'e'; s++)
        if (*s != '.') *d++ = *s;
    *d = 0;
    int exp = atoi(s + 1), n = (int)strlen(digits);
    if (neg) *o++ = '-';
    if (exp >= -4 && exp < 16) {
        if (exp < 0) {
            o += sprintf(o, "0.");
            for (int i = 0; i < -exp - 1; i++) *o++ = '0';
            o += sprintf(o, "%s", digits);
        } else {
            for (int i = 0; i <= exp; i++) *o++ = i < n ? digits[i] : '0';
            *o++ = '.';
            o += n > exp + 1 ? sprintf(o, "%s", digits + exp + 1) : sprintf(o, "0");
        }
        *o = 0;
        return (size_t)(o - out);
    }
    *o++ = digits[0];
    if (n > 1) o += sprintf(o, ".%s", digits + 1);
    o += sprintf(o, "e%c%02d", exp < 0 ? '-' : '+', exp < 0 ? -exp : exp);
    return (size_t)(o - out);
}

const char *rt_show_float(int64_t bits) {
    char buf[64];
    return str_new(buf, float_repr(bits_to_f(bits), buf));
}

// Any other printable type: run its rt_print_<type> with stdout pointed at a memory stream.
// (stdout is a plain global FILE * on Darwin; the lock keeps two shows from interleaving.)
static pthread_mutex_t show_lock = PTHREAD_MUTEX_INITIALIZER;

#if defined(__wasm__)
// WebAssembly: stdout is a const FILE * (Emscripten's libc), so file descriptor 1 is pointed at a file of the
// in-memory file system while the printer (a translated tern function, called through tern/rt_wasm.c's trampoline)
// runs.
void rt_wasm_print(void (*p)(int64_t), int64_t x);  // (a tern printer or a C one)
const char *rt_show_via(void (*print)(int64_t), int64_t x) {
    static const char *path = "/tmp/.tern_show";
    fflush(stdout);
    int saved = dup(1), fd = open(path, O_RDWR | O_CREAT | O_TRUNC, 0600);
    if (saved < 0 || fd < 0 || dup2(fd, 1) < 0) rt_error("show: cannot capture the output");
    rt_wasm_print(print, x);
    fflush(stdout);
    dup2(saved, 1);
    close(saved);
    off_t n = lseek(fd, 0, SEEK_END);
    char *buf = malloc((size_t)n + 1);
    if (!buf || lseek(fd, 0, SEEK_SET) < 0 || read(fd, buf, (size_t)n) != n) rt_error("show: cannot read the output");
    close(fd);
    unlink(path);
    const char *s = str_new(buf, (size_t)n);
    free(buf);
    return s;
}
#else
const char *rt_show_via(void (*print)(int64_t), int64_t x) {
    pthread_mutex_lock(&show_lock);
    char *buf = NULL;
    size_t n = 0;
    FILE *mem = open_memstream(&buf, &n), *saved = stdout;
    if (!mem) rt_error("show: cannot open a memory stream");
    stdout = mem;
    print(x);
    stdout = saved;
    fclose(mem);
    pthread_mutex_unlock(&show_lock);
    const char *s = str_new(buf, n);
    free(buf);
    return s;
}
#endif

// format("{} = {}", a, b): parts are the arguments' show() texts.
const char *rt_str_format(const char *fmt, const list_t *parts) {
    size_t total = strlen(fmt) + 1;
    for (int64_t i = 0; i < parts->len; i++) total += strlen((const char *)parts->items[i]);
    char *out = rt_alloc_atomic(total), *o = out;
    int64_t k = 0;
    for (const char *c = fmt; *c;) {
        if ((c[0] == '{' && c[1] == '{') || (c[0] == '}' && c[1] == '}')) {
            *o++ = *c;
            c += 2;
        } else if (c[0] == '{' && c[1] == '}') {
            if (k >= parts->len) FAIL("format(): more {} than arguments (%lld)", (long long)parts->len);
            size_t m = strlen((const char *)parts->items[k]);
            memcpy(o, (const char *)parts->items[k++], m);
            o += m;
            c += 2;
        } else if (*c == '{' || *c == '}') {
            rt_error("format(): single '{' or '}' (write {{ or }})");
        } else {
            *o++ = *c++;
        }
    }
    if (k != parts->len) FAIL("format(): %lld arguments for %lld {}", (long long)parts->len, (long long)k);
    *o = 0;
    return out;
}

// ---- files

static char *slurp(const char *path, size_t *len, char *err) {  // malloc'd bytes, or NULL and err
    FILE *f = fopen(path, "rb");
    if (!f) {
        ERR("cannot read %s: %s", path, strerror(errno));
        return NULL;
    }
    size_t cap = 1 << 16, n = 0;
    char *buf = malloc(cap);
    for (;;) {
        size_t got = fread(buf + n, 1, cap - n, f);
        n += got;
        if (n < cap) {
            if (ferror(f)) {
                int e = errno;
                fclose(f);
                free(buf);
                ERR("cannot read %s: %s", path, strerror(e));
                return NULL;
            }
            break;
        }
        buf = realloc(buf, cap *= 2);
    }
    fclose(f);
    *len = n;
    return buf;
}

static const char *read_file(const char *path, const char **out, char *err) {
    size_t n;
    char *buf = slurp(path, &n, err);
    if (!buf) return err;
    const unsigned char *p = (const unsigned char *)buf, *end = p + n;
    int64_t cp;
    const char *bad = memchr(buf, 0, n) ? "contains a NUL byte" : NULL;
    while (!bad && p < end) {
        if (*p < 0x80) { p++; continue; }
        size_t k = utf8_decode(p, end, &cp);
        if (!k) bad = "not valid UTF-8";
        p += k;
    }
    if (bad) {
        free(buf);
        return ERR("%s: %s", path, bad);
    }
    *out = str_new(buf, n);
    free(buf);
    return NULL;
}

const char *rt_read_file(const char *path) {
    char err[ERRLEN];
    const char *s = NULL;
    if (read_file(path, &s, err)) rt_error(err);
    return s;
}

static void write_mode(const char *path, const void *data, size_t n, const char *mode) {
    FILE *f = fopen(path, mode);
    if (!f) FAIL("cannot write %s: %s", path, strerror(errno));
    if (fwrite(data, 1, n, f) != n || fclose(f) != 0) FAIL("cannot write %s: %s", path, strerror(errno));
}

int64_t rt_write_file(const char *path, const char *s) { write_mode(path, s, strlen(s), "wb"); return 0; }
int64_t rt_append_file(const char *path, const char *s) { write_mode(path, s, strlen(s), "ab"); return 0; }

static list_t *lines_of(const char *s) {
    list_t *l = rt_list_new();
    while (*s) {
        const char *nl = strchr(s, '\n'), *end = nl ? nl : s + strlen(s);
        const char *e = end > s && end[-1] == '\r' ? end - 1 : end;
        rt_list_push(l, (int64_t)str_new(s, (size_t)(e - s)));
        if (!nl) break;
        s = nl + 1;
    }
    return l;
}

list_t *rt_read_lines(const char *path) { return lines_of(rt_read_file(path)); }

int64_t rt_file_exists(const char *path) {
    struct stat st;
    return stat(path, &st) == 0 ? 1 : -1;
}

static ints_t *ints_of(unsigned char *buf, size_t n) {  // frees buf
    ints_t *x = rt_alloc_atomic(sizeof *x + sizeof(int64_t) * (n ? n : 1));
    x->len = (int64_t)n;
    x->v = (int64_t *)(x + 1);
    for (size_t i = 0; i < n; i++) x->v[i] = buf[i];
    free(buf);
    return x;
}

ints_t *rt_read_bytes(const char *path) {
    char err[ERRLEN];
    size_t n;
    char *buf = slurp(path, &n, err);
    if (!buf) rt_error(err);
    return ints_of((unsigned char *)buf, n);
}

int64_t rt_write_bytes(const char *path, const ints_t *x) {
    unsigned char *buf = malloc(x->len ? (size_t)x->len : 1);
    for (int64_t i = 0; i < x->len; i++) {
        if (x->v[i] < 0 || x->v[i] > 255)
            FAIL("write_bytes(): value %lld at %lld is not a byte", (long long)x->v[i], (long long)i);
        buf[i] = (unsigned char)x->v[i];
    }
    write_mode(path, buf, (size_t)x->len, "wb");
    free(buf);
    return 0;
}

// binary files in pieces (files larger than memory): size, a byte range, appending; bytes <-> str
int64_t rt_file_size(const char *path) {
    struct stat st;
    if (stat(path, &st) != 0) FAIL("cannot read %s: %s", path, strerror(errno));
    return (int64_t)st.st_size;
}

ints_t *rt_read_bytes_at(const char *path, int64_t offset, int64_t count) {
    if (offset < 0 || count < 0)
        FAIL("read_bytes_at(): negative offset or count (%lld, %lld)", (long long)offset, (long long)count);
    FILE *f = fopen(path, "rb");
    if (!f) FAIL("cannot read %s: %s", path, strerror(errno));
    unsigned char *buf = malloc(count ? (size_t)count : 1);
    size_t got = 0;
    if (count && fseeko(f, (off_t)offset, SEEK_SET) == 0) got = fread(buf, 1, (size_t)count, f);
    if (ferror(f)) {
        int e = errno;
        fclose(f);
        free(buf);
        FAIL("cannot read %s: %s", path, strerror(e));
    }
    fclose(f);
    return ints_of(buf, got);
}

static unsigned char *bytes_of(const ints_t *x, const char *name) {  // malloc'd, checked 0..255
    unsigned char *buf = malloc(x->len ? (size_t)x->len : 1);
    for (int64_t i = 0; i < x->len; i++) {
        if (x->v[i] < 0 || x->v[i] > 255) {
            free(buf);
            FAIL("%s(): value %lld at %lld is not a byte", name, (long long)x->v[i], (long long)i);
        }
        buf[i] = (unsigned char)x->v[i];
    }
    return buf;
}

int64_t rt_append_bytes(const char *path, const ints_t *x) {
    unsigned char *buf = bytes_of(x, "append_bytes");
    write_mode(path, buf, (size_t)x->len, "ab");
    free(buf);
    return 0;
}

const char *rt_bytes_str(const ints_t *x) {
    unsigned char *buf = bytes_of(x, "bytes_str");
    const unsigned char *p = buf, *end = buf + x->len;
    int64_t cp;
    const char *bad = memchr(buf, 0, (size_t)x->len) ? "contains a NUL byte" : NULL;
    while (!bad && p < end) {
        if (*p < 0x80) { p++; continue; }
        size_t k = utf8_decode(p, end, &cp);
        if (!k) bad = "not valid UTF-8";
        p += k;
    }
    if (bad) {
        free(buf);
        FAIL("bytes_str(): %s", bad);
    }
    const char *s = str_new((const char *)buf, (size_t)x->len);
    free(buf);
    return s;
}

ints_t *rt_str_bytes(const char *s) {
    size_t n = strlen(s);
    unsigned char *buf = malloc(n ? n : 1);
    memcpy(buf, s, n);
    return ints_of(buf, n);
}

// ---- recoverable errors: Option / Result values (the prelude's types, tern/datatypes.py)
//
// A sum value is {tag, fields...} (tern/compiler.py DataGen); the prelude's types cannot be
// redefined, so Some / Ok are tag 0 and None / Err tag 1. None is a static {1} object, as the
// compiler's unit constructors are (the collector ignores pointers outside its heap).

static const int64_t none_obj[1] = {1};

static int64_t *variant(int64_t tag, int64_t field) {
    int64_t *v = rt_alloc(16);
    v[0] = tag;
    v[1] = field;
    return v;
}

static int64_t *ok_or_err(const char *e, int64_t value) {
    return e ? variant(1, (int64_t)str_new(e, strlen(e))) : variant(0, value);
}

int64_t *rt_try_parse_int(const char *s) {
    char err[ERRLEN];
    int64_t v = 0;
    const char *e = parse_int(s, &v, err);
    return ok_or_err(e, v);
}

int64_t *rt_try_parse_float(const char *s) {
    char err[ERRLEN];
    int64_t v = 0;
    const char *e = parse_float(s, &v, err);
    return ok_or_err(e, v);
}

int64_t *rt_try_read_file(const char *path) {
    char err[ERRLEN];
    const char *s = NULL;
    const char *e = read_file(path, &s, err);
    return ok_or_err(e, (int64_t)s);
}

int64_t *rt_try_read_lines(const char *path) {
    char err[ERRLEN];
    const char *s = NULL;
    const char *e = read_file(path, &s, err);
    return e ? ok_or_err(e, 0) : variant(0, (int64_t)lines_of(s));
}

int64_t *rt_try_read_bytes(const char *path) {
    char err[ERRLEN];
    size_t n;
    char *buf = slurp(path, &n, err);
    return buf ? variant(0, (int64_t)ints_of((unsigned char *)buf, n)) : ok_or_err(err, 0);
}


int64_t *rt_try_get(const list_t *l, int64_t i) {
    return i >= 0 && i < l->len ? variant(0, l->items[i]) : (int64_t *)none_obj;
}

// ---- float math (sqrt, floor, ceil, round, abs, min, max are inlined by the compiler)

#define MATH1(name) int64_t rt_##name(int64_t x) { return f_to_bits(name(bits_to_f(x))); }
#define MATH2(name) int64_t rt_##name(int64_t x, int64_t y) { return f_to_bits(name(bits_to_f(x), bits_to_f(y))); }
MATH1(exp)
MATH1(log)
MATH1(sin)
MATH1(cos)
MATH1(tan)
MATH2(atan2)
MATH2(pow)

// ---- random numbers: xoshiro256** seeded by splitmix64 (as tern/stdlib.py's Rng). Until a task
// calls rand_seed, its first draw seeds its state from the default (root) state: rand_seed(TERN_SEED)
// if that environment variable is set, else the OS (arc4random_buf), computed once per process.
// secure_int / secure_bytes use arc4random directly.
//
// Every task has its own generator (rng_t, found through the thread-local `cur`; the main thread's
// is main_rng), so tasks on different threads never race on it, and a seeded program draws the
// same numbers however its tasks are scheduled, as interpreted. rt_spawn derives the new task's
// state from the spawning task's current state and its spawn count (rt_rng_child: no draw, so the
// parent's own sequence and a single-task program are unchanged); a parent that has not drawn yet
// counts as holding the root state. tern/stdlib.py derive_state is the same function.

typedef struct { uint64_t s[4]; int64_t ready, spawns; } rng_t;
static rng_t main_rng;
static __thread rng_t *cur;
static uint64_t root[4];
static int root_bad;  // TERN_SEED is not an integer: reported at a task's first draw
static pthread_once_t root_once = PTHREAD_ONCE_INIT;

static uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }

static uint64_t rng_mix(uint64_t z) {
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static void seed_state(uint64_t *s, uint64_t x) {
    for (int i = 0; i < 4; i++) s[i] = rng_mix(x += 0x9E3779B97F4A7C15ULL);
}

static rng_t *rng_cur(void) { return cur ? cur : &main_rng; }

int64_t rt_rand_seed(int64_t n) {
    rng_t *r = rng_cur();
    seed_state(r->s, (uint64_t)n);
    r->ready = 1;
    return 0;
}

static void root_init(void) {
    const char *v = getenv("TERN_SEED");
    if (v && *v) {
        const char *d = v + (*v == '+' || *v == '-');
        int ok = *d != 0 && strlen(d) <= 19;
        for (const char *c = d; ok && *c; c++) ok = *c >= '0' && *c <= '9';
        long long n = ok ? strtoll(v, NULL, 10) : 0;
        if (!ok || n > INT_MAX_T || n < -INT_MAX_T) root_bad = 1;
        else seed_state(root, (uint64_t)n);
        return;
    }
    do arc4random_buf(root, sizeof root); while (!(root[0] | root[1] | root[2] | root[3]));
}

static int root_state(uint64_t *s) {  // 0 if TERN_SEED is bad
    pthread_once(&root_once, root_init);
    if (root_bad) return 0;
    memcpy(s, root, sizeof root);
    return 1;
}

static void rng_default_seed(rng_t *r) {
    if (!root_state(r->s)) FAIL("TERN_SEED='%s' is not an integer seed", getenv("TERN_SEED"));
    r->ready = 1;
}

// The state of a task spawned now by the running one (k-th spawn): s[4]; returns 0 (unseeded)
// only for a bad TERN_SEED, which the task's first draw then reports.
int64_t rt_rng_child(uint64_t *s) {
    rng_t *p = rng_cur();
    uint64_t base[4], h = (uint64_t)++p->spawns * 0x9E3779B97F4A7C15ULL;
    if (p->ready) memcpy(base, p->s, sizeof base);
    else if (!root_state(base)) return 0;
    for (int i = 0; i < 4; i++) h = rng_mix(h ^ base[i]);
    seed_state(s, h);
    return 1;
}

// A task's thread: draw from the state rt_rng_child made (kept by the caller, task_main's frame).
void rt_rng_enter(void *r) { cur = r; }

static uint64_t next(void) {
    rng_t *r = rng_cur();
    if (!r->ready) rng_default_seed(r);
    uint64_t *rng = r->s;
    uint64_t result = rotl(rng[1] * 5, 7) * 9, t = rng[1] << 17;
    rng[2] ^= rng[0];
    rng[3] ^= rng[1];
    rng[1] ^= rng[2];
    rng[0] ^= rng[3];
    rng[2] ^= t;
    rng[3] = rotl(rng[3], 45);
    return result;
}

int64_t rt_rand_int(int64_t lo, int64_t hi) {
    if (lo > hi) FAIL("rand_int(%lld, %lld): empty range", (long long)lo, (long long)hi);
    uint64_t r = (uint64_t)hi - (uint64_t)lo + 1, threshold = (0 - r) % r, x;
    do x = next(); while (x < threshold);
    return (int64_t)((uint64_t)lo + x % r);
}

int64_t rt_rand_float(void) { return f_to_bits((double)(next() >> 11) * 0x1p-53); }

int64_t rt_shuffle(list_t *l) {
    for (int64_t i = l->len - 1; i > 0; i--) {
        int64_t j = rt_rand_int(0, i), t = l->items[i];
        l->items[i] = l->items[j];
        l->items[j] = t;
    }
    return 0;
}

int64_t rt_secure_int(int64_t lo, int64_t hi) {
    if (lo > hi) FAIL("secure_int(%lld, %lld): empty range", (long long)lo, (long long)hi);
    uint64_t r = (uint64_t)hi - (uint64_t)lo + 1, threshold = (0 - r) % r, x;
    if (r <= UINT32_MAX) return lo + (int64_t)arc4random_uniform((uint32_t)r);
    do arc4random_buf(&x, sizeof x); while (x < threshold);  // rejection: no modulo bias
    return (int64_t)((uint64_t)lo + x % r);
}

ints_t *rt_secure_bytes(int64_t n) {
    if (n < 0) FAIL("secure_bytes(%lld): negative length", (long long)n);
    unsigned char *buf = malloc(n ? (size_t)n : 1);
    arc4random_buf(buf, (size_t)n);
    return ints_of(buf, (size_t)n);
}

// ---- lists

int64_t rt_list_pop(list_t *l) {  // pop(l): remove and return the last item
    if (l->len == 0) rt_error("pop from an empty list");
    int64_t v = l->items[--l->len];
    l->items[l->len] = 0;  // the slot no longer keeps its object alive
    return v;
}

// ---- time

int64_t rt_now_unix(void) { return (int64_t)time(NULL); }

int rt_gc_is_multi(void);
void rt_gc_enter_safe(void);
void rt_gc_leave_safe(void);

int64_t rt_sleep_ms(int64_t ms) {
    if (ms > 0) {
        struct timespec ts = {(time_t)(ms / 1000), (long)(ms % 1000) * 1000000};
        int safe = rt_gc_is_multi();  // a sleeping task must not hold up a collection (tern/rt_gc.c)
        if (safe) rt_gc_enter_safe();
        while (nanosleep(&ts, &ts) == -1 && errno == EINTR) {}
        if (safe) rt_gc_leave_safe();
    }
    return 0;
}

// ---- standard input, line by line (read_line)

// A line of text from outside checked as files are: UTF-8 without NUL. NULL when fine.
static const char *text_problem(const char *buf, size_t n) {
    if (memchr(buf, 0, n)) return "contains a NUL byte";
    const unsigned char *p = (const unsigned char *)buf, *end = p + n;
    int64_t cp;
    while (p < end) {
        if (*p < 0x80) { p++; continue; }
        size_t k = utf8_decode(p, end, &cp);
        if (!k) return "not valid UTF-8";
        p += k;
    }
    return NULL;
}

// read_line(): the next line of stdin without its "\n" (and a "\r" before it), None at the end of the input.
// stdout is flushed first, so what the program printed (a prompt, a reply) is out before it waits.
int64_t *rt_read_line(void) {
    fflush(stdout);
    char *line = NULL;
    size_t cap = 0;
    int safe = rt_gc_is_multi();  // a task waiting for input must not hold up a collection
    if (safe) rt_gc_enter_safe();
    ssize_t n = getline(&line, &cap, stdin);
    if (safe) rt_gc_leave_safe();
    if (n < 0) {
        free(line);
        return (int64_t *)none_obj;
    }
    size_t k = (size_t)n;
    if (k && line[k - 1] == '\n') k--;
    if (k && line[k - 1] == '\r') k--;
    const char *bad = text_problem(line, k);
    if (bad) {
        free(line);
        FAIL("read_line(): %s", bad);
    }
    const char *s = str_new(line, k);
    free(line);
    return variant(0, (int64_t)s);
}

// ---- TCP connections (tcp_connect, tcp_send, tcp_recv, tcp_close; tern/std/http.tern is HTTP on them)
//
// A connection is a handle (its file descriptor). Failures are Err(message), the message as Python's str() of
// the OSError the interpreter (tern/stdlib.py) gets: "[Errno N] <strerror>", or "timed out".

#ifdef MSG_NOSIGNAL
#define SEND_FLAGS MSG_NOSIGNAL
#else
#define SEND_FLAGS 0
#endif
#define MAX_SOCKS 4096

static int64_t sock_timeout[MAX_SOCKS];  // per open connection: tcp_connect's timeout_ms (0: none)
static unsigned char sock_open[MAX_SOCKS];

static int64_t *sock_err(int e) {
    char err[ERRLEN];
    if (e == EAGAIN || e == EWOULDBLOCK || e == ETIMEDOUT) return ok_or_err("timed out", 0);
    return ok_or_err(ERR("[Errno %d] %s", e, strerror(e)), 0);
}

// Wait until fd is readable (POLLIN) or writable (POLLOUT): 0, or an errno (ETIMEDOUT after timeout_ms > 0).
static int sock_wait(int fd, short events, int64_t timeout_ms) {
    struct pollfd p = {fd, events, 0};
    for (;;) {
        int r = poll(&p, 1, timeout_ms > 0 ? (int)timeout_ms : -1);
        if (r > 0) return 0;
        if (r == 0) return ETIMEDOUT;
        if (errno != EINTR) return errno;
    }
}

static int connect_one(struct addrinfo *a, int64_t timeout_ms, int *err) {  // a connected fd, or -1 and *err
    int fd = socket(a->ai_family, a->ai_socktype, a->ai_protocol);
    if (fd < 0) {
        *err = errno;
        return -1;
    }
#ifdef SO_NOSIGPIPE
    int one = 1;
    setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof one);
#endif
    fcntl(fd, F_SETFL, fcntl(fd, F_GETFL, 0) | O_NONBLOCK);  // connect, send and recv wait in poll (the timeout)
    int e = 0;
    if (connect(fd, a->ai_addr, a->ai_addrlen) != 0) {
        e = errno;
        if (e == EINPROGRESS || e == EINTR) {
            e = sock_wait(fd, POLLOUT, timeout_ms);
            if (!e) {
                socklen_t len = sizeof e;
                if (getsockopt(fd, SOL_SOCKET, SO_ERROR, &e, &len) != 0) e = errno;
            }
        }
    }
    if (!e && fd >= MAX_SOCKS) e = EMFILE;
    if (e) {
        close(fd);
        *err = e;
        return -1;
    }
    return fd;
}

// tcp_connect(host, port, timeout_ms) -> Result[int, str]: a connection to host:port (to the first of
// getaddrinfo's addresses that connects); timeout_ms > 0 bounds the connect and every later send / recv.
int64_t *rt_tcp_connect(const char *host, int64_t port, int64_t timeout_ms) {
    char err[ERRLEN], serv[16];
    if (port < 0 || port > 65535) FAIL("tcp_connect(): port %lld out of range 0..65535", (long long)port);
    snprintf(serv, sizeof serv, "%d", (int)port);
    struct addrinfo hints, *res = NULL;
    memset(&hints, 0, sizeof hints);
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    int safe = rt_gc_is_multi();  // a task waiting for the network must not hold up a collection
    if (safe) rt_gc_enter_safe();
    int g = getaddrinfo(host, serv, &hints, &res), fd = -1, first = 0;
    if (g == 0) {
        for (struct addrinfo *a = res; a && fd < 0; a = a->ai_next) {
            int e = 0;
            fd = connect_one(a, timeout_ms, &e);
            if (fd < 0 && !first) first = e;
        }
        freeaddrinfo(res);
    }
    if (safe) rt_gc_leave_safe();
    if (g != 0) return ok_or_err(ERR("[Errno %d] %s", g, gai_strerror(g)), 0);
    if (fd < 0) return sock_err(first);
    sock_open[fd] = 1;
    sock_timeout[fd] = timeout_ms > 0 ? timeout_ms : 0;
    return variant(0, fd);
}

static int sock_ok(int64_t h) { return h >= 0 && h < MAX_SOCKS && sock_open[h]; }

// tcp_send(h, bytes) -> Result[int, str]: sends all of bytes (an ints of 0..255); Ok(their count).
int64_t *rt_tcp_send(int64_t h, const ints_t *x) {
    unsigned char *buf = bytes_of(x, "tcp_send");
    if (!sock_ok(h)) {
        free(buf);
        return sock_err(EBADF);
    }
    size_t n = (size_t)x->len, done = 0;
    int e = 0, safe = rt_gc_is_multi();
    if (safe) rt_gc_enter_safe();
    while (done < n && !e) {
        ssize_t k = send((int)h, buf + done, n - done, SEND_FLAGS);
        if (k >= 0) done += (size_t)k;
        else if (errno == EAGAIN || errno == EWOULDBLOCK) e = sock_wait((int)h, POLLOUT, sock_timeout[h]);
        else if (errno != EINTR) e = errno;
    }
    if (safe) rt_gc_leave_safe();
    free(buf);
    return e ? sock_err(e) : variant(0, (int64_t)n);
}

// tcp_recv(h, max) -> Result[ints, str]: the next bytes that arrive, 1 to max of them; none at the end of the stream.
int64_t *rt_tcp_recv(int64_t h, int64_t max) {
    if (max < 1) FAIL("tcp_recv(): max %lld must be at least 1", (long long)max);
    if (!sock_ok(h)) return sock_err(EBADF);
    if (max > (1 << 24)) max = 1 << 24;
    unsigned char *buf = malloc((size_t)max);
    ssize_t k;
    int e = 0, safe = rt_gc_is_multi();
    if (safe) rt_gc_enter_safe();
    for (;;) {
        k = recv((int)h, buf, (size_t)max, 0);
        if (k >= 0) break;
        if (errno == EAGAIN || errno == EWOULDBLOCK) e = sock_wait((int)h, POLLIN, sock_timeout[h]);
        else if (errno != EINTR) e = errno;
        if (e) break;
    }
    if (safe) rt_gc_leave_safe();
    if (e) {
        free(buf);
        return sock_err(e);
    }
    return variant(0, (int64_t)ints_of(buf, (size_t)k));
}

// tcp_close(h): closes the connection (a handle that is not an open connection is ignored).
int64_t rt_tcp_close(int64_t h) {
    if (sock_ok(h)) {
        sock_open[h] = 0;
        sock_timeout[h] = 0;
        close((int)h);
    }
    return 0;
}
