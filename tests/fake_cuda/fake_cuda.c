// A stand-in for libcuda.so.1 (the CUDA driver API) for the tests: exactly the entry points tern/rt_cuda.c uses
// (docs/cuda.md). Device memory is host memory (malloc, tracked by base address); cuModuleLoadData keeps the PTX
// text; cuLaunchKernel writes the launch to a temporary directory (module.ptx, launch.json, p<i>.bin: the protocol
// of `python -m tern.ptxsim run DIR`, docs/cuda.md), runs the simulator on it and reads the buffers back.
//
// Which kernel parameters are buffers: the entry's parameter list is parsed from the PTX text (`.entry NAME(`
// ... `)`, types .u64 .s64 .u32 .s32 .f32 / .b64 .b32); a .u64 whose value is the base of a tracked allocation is
// a buffer.
//
// Environment:
//   TERN_FAKE_CUDA_RUNNER   the command run with DIR appended (default: python3 -m tern.ptxsim run)
//   TERN_FAKE_CUDA_ROOT     its working directory, also put first on PYTHONPATH (default: the current directory)
//   TERN_FAKE_CUDA_NODEVICE=1  cuInit fails (CUDA_ERROR_NO_DEVICE)
//   TERN_FAKE_CUDA_LOG=FILE    one line per driver call appended to FILE (cuInit, cuModuleLoadData, ...)
//   TERN_FAKE_CUDA_KEEP=1      keep each launch's directory (its path is logged)
// A failing run (nonzero exit) makes cuLaunchKernel return CUDA_ERROR_LAUNCH_FAILED (719); cuGetErrorString(719)
// then includes the runner's stderr.
//
// Build: clang -shared -fPIC -o libcuda.so.1 fake_cuda.c (for the target: tern.target.cc).
#include <errno.h>
#include <math.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

typedef int CUresult;
typedef int CUdevice;
typedef struct CUctx_st *CUcontext;
typedef struct CUmod_st *CUmodule;
typedef struct CUfunc_st *CUfunction;
typedef struct CUstream_st *CUstream;
typedef unsigned long long CUdeviceptr;

enum {
    CUDA_SUCCESS = 0,
    CUDA_ERROR_INVALID_VALUE = 1,
    CUDA_ERROR_OUT_OF_MEMORY = 2,
    CUDA_ERROR_NOT_INITIALIZED = 3,
    CUDA_ERROR_NO_DEVICE = 100,
    CUDA_ERROR_INVALID_DEVICE = 101,
    CUDA_ERROR_INVALID_IMAGE = 200,
    CUDA_ERROR_INVALID_CONTEXT = 201,
    CUDA_ERROR_INVALID_HANDLE = 400,
    CUDA_ERROR_NOT_FOUND = 500,
    CUDA_ERROR_LAUNCH_FAILED = 719,
};

static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
static int inited;
static char ctx_dummy, last_failure[4096];

static void logf_(const char *fmt, ...) {
    const char *path = getenv("TERN_FAKE_CUDA_LOG");
    if (!path || !*path) return;
    FILE *f = fopen(path, "a");
    if (!f) return;
    va_list ap;
    va_start(ap, fmt);
    vfprintf(f, fmt, ap);
    va_end(ap);
    fputc('\n', f);
    fclose(f);
}

CUresult cuInit(unsigned flags) {
    logf_("cuInit %u", flags);
    const char *nd = getenv("TERN_FAKE_CUDA_NODEVICE");
    if (nd && !strcmp(nd, "1")) return CUDA_ERROR_NO_DEVICE;
    inited = 1;
    return CUDA_SUCCESS;
}

CUresult cuDeviceGet(CUdevice *dev, int ordinal) {
    logf_("cuDeviceGet %d", ordinal);
    if (!inited) return CUDA_ERROR_NOT_INITIALIZED;
    if (ordinal != 0) return CUDA_ERROR_INVALID_DEVICE;
    *dev = 0;
    return CUDA_SUCCESS;
}

CUresult cuDevicePrimaryCtxRetain(CUcontext *ctx, CUdevice dev) {
    logf_("cuDevicePrimaryCtxRetain %d", dev);
    if (!inited) return CUDA_ERROR_NOT_INITIALIZED;
    if (dev != 0) return CUDA_ERROR_INVALID_DEVICE;
    *ctx = (CUcontext)&ctx_dummy;
    return CUDA_SUCCESS;
}

CUresult cuCtxSetCurrent(CUcontext ctx) {
    logf_("cuCtxSetCurrent");
    return ctx == (CUcontext)&ctx_dummy || !ctx ? CUDA_SUCCESS : CUDA_ERROR_INVALID_CONTEXT;
}

CUresult cuCtxSynchronize(void) {
    logf_("cuCtxSynchronize");
    return inited ? CUDA_SUCCESS : CUDA_ERROR_NOT_INITIALIZED;
}

// ---- memory

typedef struct { char *base; size_t size; } alloc_t;
static alloc_t *allocs;
static int nallocs, capallocs;

static alloc_t *find_alloc(CUdeviceptr p) {  // the allocation p is the base of (call with lock held)
    for (int i = 0; i < nallocs; i++)
        if ((CUdeviceptr)(uintptr_t)allocs[i].base == p) return &allocs[i];
    return NULL;
}

static alloc_t *alloc_holding(CUdeviceptr p) {  // the allocation p points into (call with lock held)
    for (int i = 0; i < nallocs; i++) {
        CUdeviceptr b = (CUdeviceptr)(uintptr_t)allocs[i].base;
        if (p >= b && p < b + allocs[i].size) return &allocs[i];
    }
    return NULL;
}

static int in_alloc(CUdeviceptr p, size_t n) {  // whether [p, p + n) is inside one allocation
    for (int i = 0; i < nallocs; i++) {
        CUdeviceptr b = (CUdeviceptr)(uintptr_t)allocs[i].base;
        if (p >= b && p + n <= b + allocs[i].size) return 1;
    }
    return 0;
}

CUresult cuMemAlloc_v2(CUdeviceptr *p, size_t size) {
    logf_("cuMemAlloc_v2 %zu", size);
    if (!size) return CUDA_ERROR_INVALID_VALUE;
    char *m = malloc(size);
    if (!m) return CUDA_ERROR_OUT_OF_MEMORY;
    memset(m, 0xA5, size);  // (garbage, as device memory: a missing HtoD copy shows)
    pthread_mutex_lock(&lock);
    if (nallocs == capallocs) {
        capallocs = capallocs ? 2 * capallocs : 16;
        allocs = realloc(allocs, sizeof *allocs * capallocs);
    }
    allocs[nallocs++] = (alloc_t){m, size};
    pthread_mutex_unlock(&lock);
    *p = (CUdeviceptr)(uintptr_t)m;
    return CUDA_SUCCESS;
}

CUresult cuMemFree_v2(CUdeviceptr p) {
    logf_("cuMemFree_v2");
    pthread_mutex_lock(&lock);
    alloc_t *a = find_alloc(p);
    if (!a) {
        pthread_mutex_unlock(&lock);
        return CUDA_ERROR_INVALID_VALUE;
    }
    free(a->base);
    *a = allocs[--nallocs];
    pthread_mutex_unlock(&lock);
    return CUDA_SUCCESS;
}

CUresult cuMemcpyHtoD_v2(CUdeviceptr dst, const void *src, size_t n) {
    logf_("cuMemcpyHtoD_v2 %zu", n);
    pthread_mutex_lock(&lock);
    int ok = in_alloc(dst, n);
    pthread_mutex_unlock(&lock);
    if (!ok) return CUDA_ERROR_INVALID_VALUE;
    memcpy((void *)(uintptr_t)dst, src, n);
    return CUDA_SUCCESS;
}

CUresult cuMemcpyDtoH_v2(void *dst, CUdeviceptr src, size_t n) {
    logf_("cuMemcpyDtoH_v2 %zu", n);
    pthread_mutex_lock(&lock);
    int ok = in_alloc(src, n);
    pthread_mutex_unlock(&lock);
    if (!ok) return CUDA_ERROR_INVALID_VALUE;
    memcpy(dst, (const void *)(uintptr_t)src, n);
    return CUDA_SUCCESS;
}

// ---- modules and functions

struct CUmod_st { char *ptx; };
struct CUfunc_st { struct CUmod_st *mod; char name[256]; int np; char types[64][8]; };

CUresult cuModuleLoadData(CUmodule *mod, const void *image) {
    logf_("cuModuleLoadData");
    if (!image) return CUDA_ERROR_INVALID_VALUE;
    if (!strstr(image, ".entry") && !strstr(image, ".version")) return CUDA_ERROR_INVALID_IMAGE;
    struct CUmod_st *m = malloc(sizeof *m);
    m->ptx = strdup(image);
    *mod = m;
    return CUDA_SUCCESS;
}

// the parameter list of entry name in ptx: its types (without the dot) in f->types; 0 if not found
static int parse_entry(const char *ptx, const char *name, struct CUfunc_st *f) {
    size_t n = strlen(name);
    for (const char *p = strstr(ptx, ".entry"); p; p = strstr(p + 6, ".entry")) {
        const char *q = p + 6;
        while (*q == ' ' || *q == '\t') q++;
        if (strncmp(q, name, n)) continue;
        q += n;
        while (*q == ' ' || *q == '\t' || *q == '\n' || *q == '\r') q++;
        if (*q != '(') continue;
        const char *end = strchr(q, ')');
        if (!end) return 0;
        f->np = 0;
        for (const char *a = q + 1; a < end && f->np < 64;) {  // one ".param .TYPE [attributes] NAME" per comma
            const char *c = memchr(a, ',', (size_t)(end - a));
            const char *e = c ? c : end;
            const char *t = NULL;
            static const char *types[] = {".u64", ".s64", ".b64", ".u32", ".s32", ".b32", ".f32", ".f64"};
            for (const char *s = a; s < e && !t; s++)
                for (int k = 0; k < 8; k++)
                    if (!strncmp(s, types[k], 4) && (s[4] == ' ' || s[4] == '\t' || s[4] == '\n' || s[4] == '.')) {
                        t = s;
                        break;
                    }
            const char *nonblank = a;
            while (nonblank < e && strchr(" \t\r\n", *nonblank)) nonblank++;
            if (nonblank == e) break;  // (an empty list)
            if (!t) return 0;
            memcpy(f->types[f->np], t + 1, 3);
            f->types[f->np][3] = 0;
            f->np++;
            a = c ? c + 1 : end;
        }
        return 1;
    }
    return 0;
}

CUresult cuModuleGetFunction(CUfunction *fn, CUmodule mod, const char *name) {
    logf_("cuModuleGetFunction %s", name);
    if (!mod || !name) return CUDA_ERROR_INVALID_VALUE;
    struct CUfunc_st *f = calloc(1, sizeof *f);
    if (strlen(name) >= sizeof f->name || !parse_entry(mod->ptx, name, f)) {
        free(f);
        return CUDA_ERROR_NOT_FOUND;
    }
    f->mod = mod;
    strcpy(f->name, name);
    *fn = f;
    return CUDA_SUCCESS;
}

// ---- the launch

static int write_file(const char *path, const void *data, size_t n) {
    FILE *f = fopen(path, "wb");
    if (!f) return 0;
    int ok = fwrite(data, 1, n, f) == n;
    return fclose(f) == 0 && ok;
}

static int read_file(const char *path, void *data, size_t n) {  // exactly n bytes
    FILE *f = fopen(path, "rb");
    if (!f) return 0;
    size_t got = fread(data, 1, n, f);
    int extra = fgetc(f) != EOF;
    fclose(f);
    return got == n && !extra;
}

static void fail(const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(last_failure, sizeof last_failure, fmt, ap);
    va_end(ap);
}

CUresult cuLaunchKernel(CUfunction f, unsigned gx, unsigned gy, unsigned gz, unsigned bx, unsigned by, unsigned bz,
                        unsigned shared, CUstream stream, void **params, void **extra) {
    logf_("cuLaunchKernel %s %u %u %u %u %u %u", f ? f->name : "?", gx, gy, gz, bx, by, bz);
    if (!f || !gx || !gy || !gz || !bx || !by || !bz || shared || stream || extra || (f->np && !params))
        return CUDA_ERROR_INVALID_VALUE;
    const char *tmp = getenv("TMPDIR");
    char dir[4096], path[4200];
    snprintf(dir, sizeof dir, "%s/fake-cuda-XXXXXX", tmp && *tmp ? tmp : "/tmp");
    if (!mkdtemp(dir)) return CUDA_ERROR_OUT_OF_MEMORY;
    snprintf(path, sizeof path, "%s/module.ptx", dir);
    if (!write_file(path, f->mod->ptx, strlen(f->mod->ptx))) return CUDA_ERROR_OUT_OF_MEMORY;
    // launch.json, and a p<i>.bin per buffer
    size_t cap = 4096 + 128 * (size_t)f->np, len = 0;
    char *js = malloc(cap);
    len += snprintf(js + len, cap - len, "{\"entry\": \"%s\", \"grid\": [%u, %u, %u], \"block\": [%u, %u, %u], \"params\": [",
                    f->name, gx, gy, gz, bx, by, bz);
    // a buffer parameter is an address in an allocation; parameters into the same allocation share its file
    // (one p<j>.bin, j the first such parameter) at their offsets, so the simulator sees them aliased
    alloc_t bufs[64];
    int isbuf[64] = {0};
    for (int i = 0; i < f->np; i++) {
        const char *t = f->types[i];
        const void *v = params[i];
        if (i) len += snprintf(js + len, cap - len, ", ");
        if (!strcmp(t, "u64") || !strcmp(t, "b64")) {
            uint64_t u;
            memcpy(&u, v, 8);
            pthread_mutex_lock(&lock);
            alloc_t *a = alloc_holding(u);
            if (a) bufs[i] = *a;
            pthread_mutex_unlock(&lock);
            if (a) {
                int j = 0;
                while (j < i && !(isbuf[j] == 1 && bufs[j].base == bufs[i].base)) j++;
                isbuf[i] = j == i ? 1 : 2;  // 1: the file's owner, 2: shares p<j>.bin
                size_t off = (size_t)(u - (CUdeviceptr)(uintptr_t)bufs[i].base);
                snprintf(path, sizeof path, "%s/p%d.bin", dir, j);
                if (j == i && !write_file(path, bufs[i].base, bufs[i].size)) return CUDA_ERROR_OUT_OF_MEMORY;
                len += snprintf(js + len, cap - len, "{\"kind\": \"buf\", \"file\": \"p%d.bin\", \"offset\": %zu}", j, off);
                continue;
            } else
                len += snprintf(js + len, cap - len, "{\"kind\": \"%s\", \"value\": %llu}", t, (unsigned long long)u);
        } else if (!strcmp(t, "s64")) {
            int64_t s;
            memcpy(&s, v, 8);
            len += snprintf(js + len, cap - len, "{\"kind\": \"s64\", \"value\": %lld}", (long long)s);
        } else if (!strcmp(t, "u32") || !strcmp(t, "b32")) {
            uint32_t u;
            memcpy(&u, v, 4);
            len += snprintf(js + len, cap - len, "{\"kind\": \"%s\", \"value\": %u}", t, u);
        } else if (!strcmp(t, "s32")) {
            int32_t s;
            memcpy(&s, v, 4);
            len += snprintf(js + len, cap - len, "{\"kind\": \"s32\", \"value\": %d}", s);
        } else if (!strcmp(t, "f32")) {
            float x;
            memcpy(&x, v, 4);
            if (x != x) len += snprintf(js + len, cap - len, "{\"kind\": \"f32\", \"value\": NaN}");
            else if (isinf(x))
                len += snprintf(js + len, cap - len, "{\"kind\": \"f32\", \"value\": %sInfinity}", x < 0 ? "-" : "");
            else  // (%.17g: the float32's exact value, as a double)
                len += snprintf(js + len, cap - len, "{\"kind\": \"f32\", \"value\": %.17g}", (double)x);
        } else {  // f64
            double x;
            memcpy(&x, v, 8);
            len += snprintf(js + len, cap - len, "{\"kind\": \"f64\", \"value\": %.17g}", x);
        }
    }
    len += snprintf(js + len, cap - len, "]}\n");
    snprintf(path, sizeof path, "%s/launch.json", dir);
    int ok = write_file(path, js, len);
    free(js);
    if (!ok) return CUDA_ERROR_OUT_OF_MEMORY;
    // run it: sh -c 'cd ROOT; exec RUNNER "$1" 2>"$1/stderr.txt"' sh DIR
    const char *runner = getenv("TERN_FAKE_CUDA_RUNNER");
    const char *root = getenv("TERN_FAKE_CUDA_ROOT");
    if (!runner || !*runner) runner = "python3 -m tern.ptxsim run";
    char cmd[8192];
    snprintf(cmd, sizeof cmd, "exec %s \"$1\" 2>\"$1/stderr.txt\"", runner);
    logf_("run %s", dir);
    pid_t pid = fork();
    if (pid < 0) return CUDA_ERROR_OUT_OF_MEMORY;
    if (!pid) {
        if (root && *root) {
            const char *pp = getenv("PYTHONPATH");
            char *v = malloc(strlen(root) + (pp ? strlen(pp) : 0) + 2);
            sprintf(v, pp && *pp ? "%s:%s" : "%s", root, pp);
            setenv("PYTHONPATH", v, 1);
            if (chdir(root)) _exit(127);
        }
        execl("/bin/sh", "sh", "-c", cmd, "sh", dir, (char *)NULL);
        _exit(127);
    }
    int status;
    while (waitpid(pid, &status, 0) < 0 && errno == EINTR) {}
    CUresult r = CUDA_SUCCESS;
    char err[3800] = "";
    snprintf(path, sizeof path, "%s/stderr.txt", dir);
    FILE *ef = fopen(path, "rb");
    if (ef) {
        size_t n = fread(err, 1, sizeof err - 1, ef);
        err[n] = 0;
        fclose(ef);
        while (n && (err[n - 1] == '\n' || err[n - 1] == ' ')) err[--n] = 0;
    }
    if (!WIFEXITED(status) || WEXITSTATUS(status)) {
        fail("unspecified launch failure (the simulator's exit status %d: %s)",
             WIFEXITED(status) ? WEXITSTATUS(status) : -1, err[0] ? err : "no message");
        r = CUDA_ERROR_LAUNCH_FAILED;
    } else
        for (int i = 0; i < f->np; i++) {
            if (isbuf[i] != 1) continue;  // (a shared file is read back once, by its owner)
            snprintf(path, sizeof path, "%s/p%d.bin", dir, i);
            if (!read_file(path, bufs[i].base, bufs[i].size)) {
                fail("unspecified launch failure (p%d.bin is missing or not %zu bytes after the run)", i, bufs[i].size);
                r = CUDA_ERROR_LAUNCH_FAILED;
                break;
            }
        }
    const char *keep = getenv("TERN_FAKE_CUDA_KEEP");
    if (!(keep && !strcmp(keep, "1"))) {
        static const char *names[] = {"module.ptx", "launch.json", "stderr.txt"};
        for (int k = 0; k < 3; k++) {
            snprintf(path, sizeof path, "%s/%s", dir, names[k]);
            unlink(path);
        }
        for (int i = 0; i < f->np; i++) {
            snprintf(path, sizeof path, "%s/p%d.bin", dir, i);
            unlink(path);
        }
        rmdir(dir);
    }
    return r;
}

CUresult cuGetErrorString(CUresult r, const char **s) {
    if (!s) return CUDA_ERROR_INVALID_VALUE;
    switch (r) {
        case CUDA_SUCCESS: *s = "no error"; break;
        case CUDA_ERROR_INVALID_VALUE: *s = "invalid argument"; break;
        case CUDA_ERROR_OUT_OF_MEMORY: *s = "out of memory"; break;
        case CUDA_ERROR_NOT_INITIALIZED: *s = "initialization error"; break;
        case CUDA_ERROR_NO_DEVICE: *s = "no CUDA-capable device is detected"; break;
        case CUDA_ERROR_INVALID_DEVICE: *s = "invalid device ordinal"; break;
        case CUDA_ERROR_INVALID_IMAGE: *s = "device kernel image is invalid"; break;
        case CUDA_ERROR_INVALID_CONTEXT: *s = "invalid device context"; break;
        case CUDA_ERROR_INVALID_HANDLE: *s = "invalid resource handle"; break;
        case CUDA_ERROR_NOT_FOUND: *s = "named symbol not found"; break;
        case CUDA_ERROR_LAUNCH_FAILED: *s = last_failure[0] ? last_failure : "unspecified launch failure"; break;
        default: *s = NULL; return CUDA_ERROR_INVALID_VALUE;
    }
    return CUDA_SUCCESS;
}
