// A C shim over Core ML for driving the Apple Neural Engine from tern (docs/ane.md).
//
// Loads a compiled Core ML model (.mlmodelc) with fp16 inputs and one fp16 output, keeps its input and output
// buffers (IOSurface-backed when the shape allows, the ANE's zero-copy path), and runs predictions into them.
// Every function takes and returns only int64 / pointers / C strings, so tern's FFI (LANGUAGE.md §16) can call it:
//
//   extern "/path/libane_shim.dylib" {
//       fn ane_open(path: str, units: int) -> ptr       # units: 0 CPU+ANE, 1 CPU, 2 CPU+GPU, 3 all; null on error
//       fn ane_error() -> str
//       fn ane_in_set(h: ptr, i: int, j: int, v: int) -> int     # input i, element j (row-major); 0, or -1 if |v| > 2048
//       fn ane_run(h: ptr) -> int                                 # 0 ok, -1 error
//       fn ane_out_exact(h: ptr, j: int) -> int    # 1 iff output j is an integer the fp16 output holds exactly (|v| <= 2047)
//       fn ane_out_get(h: ptr, j: int) -> int
//       fn ane_in_load_npy(h: ptr, i: int, path: str) -> int     # a whole input from an integer .npy (save_tensor)
//       fn ane_out_save_npy(h: ptr, path: str) -> int    # the output as int16 .npy; returns the not-exact count
//       fn ane_plan_count(path: str, units: int, which: int) -> int   # ops Core ML places on 2 ANE / 1 GPU / 0 CPU
//       fn ane_close(h: ptr)
//   }
//
// A .mlpackage path is compiled on device first (MLModel compileModelAtURL), so no coremltools is needed to run.
// C callers also have ane_open_ex (IOSurface buffers on / off), ane_in_write_i8, ane_out_read_i16, ane_bench.
//
// Integers enter as fp16 (exact for |v| <= 2048) and leave as fp16. ane_out_exact is the per-element check the
// exactness argument needs: a finite output with |r| <= 2047 is the true integer whenever the accumulation was
// exact (docs/ane.md "Arithmetic"); anything else (|r| >= 2048, inf, a fraction) is reported as not exact.
//
// Build: clang -fobjc-arc -dynamiclib -O2 -framework Foundation -framework CoreML -framework CoreVideo \
//            -o libane_shim.dylib ane_shim.m
#import <Foundation/Foundation.h>
#import <CoreML/CoreML.h>
#import <CoreVideo/CoreVideo.h>
#include <mach/mach_time.h>
#include <stdint.h>
#include <string.h>

#define MAXIO 4

typedef struct {
    void *model;                        // MLModel (retained via CFBridgingRetain)
    int nin;
    void *in_names[MAXIO];              // NSString
    void *in[MAXIO];                    // MLMultiArray
    void *out_name;
    void *out;                          // MLMultiArray (the output backing)
    void *opts;                         // MLPredictionOptions
    void *feats;                        // MLDictionaryFeatureProvider
    int out_backed;                     // 1: predictions write into `out`; 0: copied from the result
    int iosurface;                      // 1: buffers are IOSurface-backed pixel buffers
} ane_t;

static char err_buf[1024];

static void set_err(NSString *s) {
    strlcpy(err_buf, s ? s.UTF8String : "unknown error", sizeof err_buf);
}

const char *ane_error(void) { return err_buf; }

static MLMultiArray *alloc_array(NSArray<NSNumber *> *shape, int want_surface, int *got_surface) {
    *got_surface = 0;
    // An IOSurface-backed fp16 array: a OneComponent16Half pixel buffer, width = the last dimension,
    // height = the product of the others (Core ML's zero-copy path into the ANE).
    if (want_surface && shape.count >= 2) {
        size_t w = shape.lastObject.unsignedLongValue, h = 1;
        for (NSUInteger i = 0; i + 1 < shape.count; i++) h *= shape[i].unsignedLongValue;
        NSDictionary *attrs = @{(id)kCVPixelBufferIOSurfacePropertiesKey: @{}};
        CVPixelBufferRef pb = NULL;
        if (CVPixelBufferCreate(kCFAllocatorDefault, w, h, kCVPixelFormatType_OneComponent16Half,
                                (__bridge CFDictionaryRef)attrs, &pb) == kCVReturnSuccess) {
            MLMultiArray *a = [[MLMultiArray alloc] initWithPixelBuffer:pb shape:shape];
            CVPixelBufferRelease(pb);
            if (a) { *got_surface = 1; return a; }
        }
    }
    NSError *e = nil;
    MLMultiArray *a = [[MLMultiArray alloc] initWithShape:shape dataType:MLMultiArrayDataTypeFloat16 error:&e];
    if (!a) set_err(e.localizedDescription);
    return a;
}

// The flat offset (in elements) of row-major element j of array a, through its strides.
static size_t offset_of(MLMultiArray *a, int64_t j) {
    size_t off = 0;
    NSArray<NSNumber *> *sh = a.shape, *st = a.strides;
    for (NSInteger d = (NSInteger)sh.count - 1; d >= 0; d--) {
        int64_t n = sh[d].longLongValue;
        off += (size_t)(j % n) * st[d].unsignedLongValue;
        j /= n;
    }
    return off;
}

static int64_t count_of(MLMultiArray *a) {
    int64_t n = 1;
    for (NSNumber *d in a.shape) n *= d.longLongValue;
    return n;
}

// The data of a, for reading or writing: through the pixel buffer's lock when IOSurface-backed.
static void *lock_data(MLMultiArray *a) {
    if (a.pixelBuffer) {
        CVPixelBufferLockBaseAddress(a.pixelBuffer, 0);
        return CVPixelBufferGetBaseAddress(a.pixelBuffer);
    }
    return a.dataPointer;
}

static void unlock_data(MLMultiArray *a) {
    if (a.pixelBuffer) CVPixelBufferUnlockBaseAddress(a.pixelBuffer, 0);
}

// A pixel buffer's rows may be padded: its strides are not the array's nominal ones. Element j's offset in
// halfs for an IOSurface-backed array: (row-major index / width) * bytesPerRow / 2 + index % width.
static size_t pb_offset(MLMultiArray *a, int64_t j) {
    if (!a.pixelBuffer) return offset_of(a, j);
    size_t w = CVPixelBufferGetWidth(a.pixelBuffer), bpr = CVPixelBufferGetBytesPerRow(a.pixelBuffer);
    return (size_t)(j / (int64_t)w) * (bpr / 2) + (size_t)(j % (int64_t)w);
}

static MLComputeUnits units_of(int64_t units) {
    return units == 1 ? MLComputeUnitsCPUOnly : units == 2 ? MLComputeUnitsCPUAndGPU
         : units == 3 ? MLComputeUnitsAll : MLComputeUnitsCPUAndNeuralEngine;
}

// A .mlpackage / .mlmodel is compiled first (Core ML's public on-device compiler), so no coremltools is needed
// to run one; the compiled .mlmodelc lands in a temporary directory.
static NSURL *compiled_url(const char *path) {
    NSURL *url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:path]];
    if (![url.pathExtension isEqualToString:@"mlpackage"] && ![url.pathExtension isEqualToString:@"mlmodel"])
        return url;
    NSError *e = nil;
    NSURL *c = [MLModel compileModelAtURL:url error:&e];
    if (!c) set_err(e.localizedDescription);
    return c;
}

void *ane_open_ex(const char *path, int64_t units, int64_t surfaces) {
    @autoreleasepool {
        NSURL *url = compiled_url(path);
        if (!url) return NULL;
        MLModelConfiguration *cfg = [MLModelConfiguration new];
        cfg.computeUnits = units_of(units);
        NSError *e = nil;
        MLModel *m = [MLModel modelWithContentsOfURL:url configuration:cfg error:&e];
        if (!m) { set_err(e.localizedDescription); return NULL; }
        MLModelDescription *d = m.modelDescription;
        NSArray<NSString *> *ins = [d.inputDescriptionsByName.allKeys sortedArrayUsingSelector:@selector(compare:)];
        if (ins.count == 0 || ins.count > MAXIO || d.outputDescriptionsByName.count != 1) {
            set_err(@"ane_open: the model needs 1-4 inputs and exactly one output"); return NULL;
        }
        ane_t *h = calloc(1, sizeof *h);
        h->model = (void *)CFBridgingRetain(m);
        h->nin = (int)ins.count;
        NSMutableDictionary *fd = [NSMutableDictionary new];
        int all_surf = 1;
        for (int i = 0; i < h->nin; i++) {
            MLFeatureDescription *fdsc = d.inputDescriptionsByName[ins[i]];
            MLMultiArrayConstraint *c = fdsc.multiArrayConstraint;
            if (!c || c.dataType != MLMultiArrayDataTypeFloat16) {
                set_err([NSString stringWithFormat:@"ane_open: input %@ is not an fp16 multiarray", ins[i]]);
                return NULL;
            }
            int s = 0;
            MLMultiArray *a = alloc_array(c.shape, (int)surfaces, &s);
            if (!a) return NULL;
            all_surf &= s;
            memset(lock_data(a), 0, a.pixelBuffer ? CVPixelBufferGetDataSize(a.pixelBuffer) : count_of(a) * 2);
            unlock_data(a);
            h->in_names[i] = (void *)CFBridgingRetain(ins[i]);
            h->in[i] = (void *)CFBridgingRetain(a);
            fd[ins[i]] = [MLFeatureValue featureValueWithMultiArray:a];
        }
        NSString *on = d.outputDescriptionsByName.allKeys.firstObject;
        MLMultiArrayConstraint *oc = d.outputDescriptionsByName[on].multiArrayConstraint;
        int s = 0;
        MLMultiArray *out = alloc_array(oc.shape, (int)surfaces, &s);
        if (!out) return NULL;
        all_surf &= s;
        h->iosurface = all_surf;
        h->out_name = (void *)CFBridgingRetain(on);
        h->out = (void *)CFBridgingRetain(out);
        MLPredictionOptions *o = [MLPredictionOptions new];
        o.outputBackings = @{on: out};
        h->opts = (void *)CFBridgingRetain(o);
        h->out_backed = 1;
        MLDictionaryFeatureProvider *fp = [[MLDictionaryFeatureProvider alloc] initWithDictionary:fd error:&e];
        if (!fp) { set_err(e.localizedDescription); return NULL; }
        h->feats = (void *)CFBridgingRetain(fp);
        return h;
    }
}

void *ane_open(const char *path, int64_t units) { return ane_open_ex(path, units, 1); }

int64_t ane_iosurface(void *hp) { return ((ane_t *)hp)->iosurface; }
int64_t ane_n_inputs(void *hp) { return ((ane_t *)hp)->nin; }
int64_t ane_in_count(void *hp, int64_t i) { return count_of((__bridge MLMultiArray *)((ane_t *)hp)->in[i]); }
int64_t ane_out_count(void *hp) { return count_of((__bridge MLMultiArray *)((ane_t *)hp)->out); }

int64_t ane_in_set(void *hp, int64_t i, int64_t j, int64_t v) {
    ane_t *h = hp;
    if (v > 2048 || v < -2048) return -1;
    MLMultiArray *a = (__bridge MLMultiArray *)h->in[i];
    _Float16 *p = lock_data(a);
    p[pb_offset(a, j)] = (_Float16)v;
    unlock_data(a);
    return 0;
}

// For C callers: copy n int8 values (row-major) into input i / n int16 values out of the output (exact ones;
// not-exact elements come back as INT16_MIN).
int64_t ane_in_write_i8(void *hp, int64_t i, const int8_t *src, int64_t n) {
    ane_t *h = hp;
    MLMultiArray *a = (__bridge MLMultiArray *)h->in[i];
    _Float16 *p = lock_data(a);
    if (a.pixelBuffer) {
        size_t w = CVPixelBufferGetWidth(a.pixelBuffer), bpr = CVPixelBufferGetBytesPerRow(a.pixelBuffer) / 2;
        for (int64_t j = 0; j < n; j++) p[(j / w) * bpr + j % w] = (_Float16)src[j];
    } else {
        for (int64_t j = 0; j < n; j++) p[offset_of(a, j)] = (_Float16)src[j];
    }
    unlock_data(a);
    return 0;
}

int64_t ane_out_read_i16(void *hp, int16_t *dst, int64_t n) {
    ane_t *h = hp;
    MLMultiArray *a = (__bridge MLMultiArray *)h->out;
    const _Float16 *p = lock_data(a);
    int64_t bad = 0;
    size_t w = a.pixelBuffer ? CVPixelBufferGetWidth(a.pixelBuffer) : 0;
    size_t bpr = a.pixelBuffer ? CVPixelBufferGetBytesPerRow(a.pixelBuffer) / 2 : 0;
    for (int64_t j = 0; j < n; j++) {
        float f = (float)p[a.pixelBuffer ? (j / w) * bpr + j % w : offset_of(a, j)];
        if (f == f && f >= -2047.0f && f <= 2047.0f && f == (float)(int)f) dst[j] = (int16_t)f;
        else { dst[j] = INT16_MIN; bad++; }
    }
    unlock_data(a);
    return bad;
}

int64_t ane_run(void *hp) {
    ane_t *h = hp;
    @autoreleasepool {
        MLModel *m = (__bridge MLModel *)h->model;
        NSError *e = nil;
        id<MLFeatureProvider> r = [m predictionFromFeatures:(__bridge id<MLFeatureProvider>)h->feats
                                                    options:(__bridge MLPredictionOptions *)h->opts error:&e];
        if (!r) { set_err(e.localizedDescription); return -1; }
        MLMultiArray *got = [r featureValueForName:(__bridge NSString *)h->out_name].multiArrayValue;
        MLMultiArray *out = (__bridge MLMultiArray *)h->out;
        if (got != out) {                       // Core ML ignored the backing: copy the result in
            h->out_backed = 0;
            int64_t n = count_of(out);
            _Float16 *dst = lock_data(out);
            for (int64_t j = 0; j < n; j++) dst[pb_offset(out, j)] = (_Float16)[got[j] floatValue];
            unlock_data(out);
        }
        return 0;
    }
}

int64_t ane_out_backed(void *hp) { return ((ane_t *)hp)->out_backed; }

static float out_value(ane_t *h, int64_t j) {
    MLMultiArray *a = (__bridge MLMultiArray *)h->out;
    const _Float16 *p = lock_data(a);
    float f = (float)p[pb_offset(a, j)];
    unlock_data(a);
    return f;
}

int64_t ane_out_exact(void *hp, int64_t j) {
    float f = out_value(hp, j);
    return f == f && f >= -2047.0f && f <= 2047.0f && f == (float)(int)f;
}

int64_t ane_out_get(void *hp, int64_t j) {
    float f = out_value(hp, j);
    return f == f && f > -1e9f && f < 1e9f ? (int64_t)f : 0;
}

// ---- .npy files: how tern hands whole tensors to the shim (save_tensor / load_tensor, LANGUAGE.md §31)

// Reads a C-order integer .npy (int8 / int16 / int32 / int64) of exactly the input's element count into input i.
// Returns 0, or -1 (ane_error says why): unreadable, wrong dtype or size, or a value with |v| > 2048.
int64_t ane_in_load_npy(void *hp, int64_t i, const char *path) {
    ane_t *h = hp;
    MLMultiArray *a = (__bridge MLMultiArray *)h->in[i];
    FILE *f = fopen(path, "rb");
    if (!f) { set_err([NSString stringWithFormat:@"cannot open %s", path]); return -1; }
    unsigned char pre[10];
    if (fread(pre, 1, 10, f) != 10 || memcmp(pre, "\x93NUMPY", 6)) { fclose(f); set_err(@"not a .npy file"); return -1; }
    size_t hl = pre[8] | (pre[9] << 8);
    if (pre[6] >= 2) {                  // version 2+: a 4-byte header length
        unsigned char b2[2];
        if (fread(b2, 1, 2, f) != 2) { fclose(f); return -1; }
        hl = hl | ((size_t)b2[0] << 16) | ((size_t)b2[1] << 24);
    }
    char *hdr = calloc(hl + 1, 1);
    if (fread(hdr, 1, hl, f) != hl) { free(hdr); fclose(f); set_err(@"short .npy header"); return -1; }
    int es = strstr(hdr, "i1'") ? 1 : strstr(hdr, "i2'") ? 2 : strstr(hdr, "i4'") ? 4 : strstr(hdr, "i8'") ? 8 : 0;
    int fortran = strstr(hdr, "'fortran_order': True") != NULL;
    free(hdr);
    int64_t n = count_of(a);
    if (!es || fortran) { fclose(f); set_err(@".npy: want a C-order int8/16/32/64 array"); return -1; }
    void *buf = malloc((size_t)n * es);
    size_t got = fread(buf, es, (size_t)n, f);
    int extra = fgetc(f) != EOF;
    fclose(f);
    if ((int64_t)got != n || extra) {
        free(buf);
        set_err([NSString stringWithFormat:@".npy: %zu+ elements, the input has %lld", got, (long long)n]);
        return -1;
    }
    _Float16 *p = lock_data(a);
    int64_t bad = 0;
    for (int64_t j = 0; j < n; j++) {
        int64_t v = es == 1 ? ((int8_t *)buf)[j] : es == 2 ? ((int16_t *)buf)[j] : es == 4 ? ((int32_t *)buf)[j]
                  : ((int64_t *)buf)[j];
        if (v > 2048 || v < -2048) { bad++; v = 0; }
        p[pb_offset(a, j)] = (_Float16)v;
    }
    unlock_data(a);
    free(buf);
    if (bad) { set_err([NSString stringWithFormat:@"%lld values with |v| > 2048 (not exact in fp16)", (long long)bad]); return -1; }
    return 0;
}

// Writes the output as an int16 .npy of the output's shape; an element that is not an exact integer (|r| > 2047,
// inf / nan, a fraction) is written as INT16_MIN. Returns the number of such elements, or -1 on an I/O error.
int64_t ane_out_save_npy(void *hp, const char *path) {
    ane_t *h = hp;
    MLMultiArray *a = (__bridge MLMultiArray *)h->out;
    int64_t n = count_of(a);
    int16_t *buf = malloc((size_t)n * 2);
    int64_t bad = ane_out_read_i16(hp, buf, n);
    NSMutableString *shape = [NSMutableString string];
    for (NSNumber *d in a.shape) [shape appendFormat:@"%lld, ", d.longLongValue];
    NSString *dict = [NSString stringWithFormat:@"{'descr': '<i2', 'fortran_order': False, 'shape': (%@), }", shape];
    size_t hl = 10 + dict.length + 1, pad = (64 - hl % 64) % 64;
    FILE *f = fopen(path, "wb");
    if (!f) { free(buf); set_err([NSString stringWithFormat:@"cannot write %s", path]); return -1; }
    unsigned char pre[10] = {0x93, 'N', 'U', 'M', 'P', 'Y', 1, 0, (unsigned char)((hl + pad - 10) & 255),
                             (unsigned char)((hl + pad - 10) >> 8)};
    fwrite(pre, 1, 10, f);
    fputs(dict.UTF8String, f);
    for (size_t k = 0; k < pad; k++) fputc(' ', f);
    fputc('\n', f);
    fwrite(buf, 2, (size_t)n, f);
    fclose(f);
    free(buf);
    return bad;
}

// ---- where Core ML runs the model's ops (MLComputePlan, macOS 14.4+): no silent CPU / GPU fallback

// The number of the model's operations whose preferred device is the Neural Engine (which = 2), the GPU (1) or the
// CPU (0), with the given compute units; -1 if the plan can't be loaded. Constants are not counted.
int64_t ane_plan_count(const char *path, int64_t units, int64_t which) {
    if (@available(macOS 14.4, *)) {
        @autoreleasepool {
            NSURL *url = compiled_url(path);
            if (!url) return -1;
            MLModelConfiguration *cfg = [MLModelConfiguration new];
            cfg.computeUnits = units_of(units);
            __block MLComputePlan *plan = nil;
            __block NSError *err = nil;
            dispatch_semaphore_t sem = dispatch_semaphore_create(0);
            [MLComputePlan loadContentsOfURL:url configuration:cfg completionHandler:^(MLComputePlan *p, NSError *e) {
                plan = p; err = e;
                dispatch_semaphore_signal(sem);
            }];
            dispatch_semaphore_wait(sem, DISPATCH_TIME_FOREVER);
            if (!plan) { set_err(err.localizedDescription); return -1; }
            MLModelStructureProgram *prog = plan.modelStructure.program;
            if (!prog) { set_err(@"not an ML program"); return -1; }
            int64_t n = 0;
            for (NSString *fn in prog.functions) {
                for (MLModelStructureProgramOperation *op in prog.functions[fn].block.operations) {
                    MLComputePlanDeviceUsage *u = [plan computeDeviceUsageForMLProgramOperation:op];
                    if (!u) continue;
                    id<MLComputeDeviceProtocol> d = u.preferredComputeDevice;
                    int k = [(NSObject *)d isKindOfClass:[MLNeuralEngineComputeDevice class]] ? 2
                          : [(NSObject *)d isKindOfClass:[MLGPUComputeDevice class]] ? 1 : 0;
                    n += k == which;
                }
            }
            return n;
        }
    }
    set_err(@"MLComputePlan needs macOS 14.4");
    return -1;
}

// Seconds per prediction over n runs (after one warm-up), for the benchmarks.
double ane_bench(void *hp, int64_t n) {
    if (ane_run(hp)) return -1;
    mach_timebase_info_data_t tb;
    mach_timebase_info(&tb);
    uint64_t t0 = mach_absolute_time();
    for (int64_t i = 0; i < n; i++)
        if (ane_run(hp)) return -1;
    uint64_t t1 = mach_absolute_time();
    return (double)(t1 - t0) * tb.numer / tb.denom / 1e9 / (double)n;
}

void ane_close(void *hp) {
    ane_t *h = hp;
    if (!h) return;
    CFBridgingRelease(h->model);
    for (int i = 0; i < h->nin; i++) { CFBridgingRelease(h->in_names[i]); CFBridgingRelease(h->in[i]); }
    CFBridgingRelease(h->out_name);
    CFBridgingRelease(h->out);
    CFBridgingRelease(h->opts);
    CFBridgingRelease(h->feats);
    free(h);
}
