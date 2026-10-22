// Page-locked heap pages for the collector, through the CUDA driver API (Linux; docs/cuda.md).
//
// The GPU backend is transfer-bound, not kernel-bound: one training step of the integer hybrid is
// ~0.6 ms of kernel execution against ~88 ms of PCIe copying. A copy out of page-locked ("pinned")
// host memory runs about 1.7x faster than one out of pageable memory, because the driver can DMA
// out of it instead of staging it through a buffer of its own -- measured here on an RTX 2080
// SUPER (WSL2): 7.0 GB/s pageable against 12.4 GB/s page-locked.
//
// Every tensor a kernel reads or writes is in the GC heap (tern/rt_gc.c), so the heap's pages are
// what need to be page-locked. They cannot be locked after the fact: the heap is a 64 GB reserved
// mapping that is mostly never committed, and cuMemHostRegister refuses the whole of it (out of
// memory) while registering parts of it leaves the driver rejecting copies elsewhere in the same
// mapping. They have to come from the driver already locked, which is what this file provides:
// rt_gc.c calls rt_gc_pin_hook once for an arena, and prefers it afterwards for the allocations a
// kernel may read. rt_gc.c itself never mentions CUDA, and the hook is simply absent on macOS and
// wherever this file is not linked.
//
// As everywhere else in the CUDA layer, the driver is dlopened (libcuda.so.1, or $TERN_LIBCUDA) at
// the first call, so a build links and a program runs with no driver installed. Nothing here
// shares state with tern/rt_cuda.c: both retain the primary context of device 0, which is the same
// context and is reference counted, and the memory is allocated portable so it is usable from any.
//
// It is asked for only when the program is using a GPU (TERN_DEVICE, parsed exactly as
// tern/rt_nogpu.c's device_mode does), because page-locked memory is committed and slow to
// allocate -- ~790 ms per GB here. rt_gc.c decides how much (TERN_GPU_PIN_MB) and when.
#include <dlfcn.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

typedef int CUresult;  // CUDA_SUCCESS = 0
typedef int CUdevice;
typedef struct CUctx_st *CUcontext;

#define CU_MEMHOSTALLOC_PORTABLE 0x01

#define PIN_MIN_BYTES ((size_t)64 << 20)  // below this an arena is not worth having

extern char *(*rt_gc_pin_hook)(size_t *bytes);  // tern/rt_gc.c

// in: the most the collector will use. out: what was allocated. NULL: it does without.
static char *pin_alloc(size_t *bytes) {
    const char *dev = getenv("TERN_DEVICE");
    if (!dev || !*dev || !strcmp(dev, "cpu")) return NULL;  // gpu / auto only (rt_nogpu.c validates it)
    const char *path = getenv("TERN_LIBCUDA");
    void *h = dlopen(path && *path ? path : "libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!h) return NULL;
    CUresult (*HostAlloc)(void **, size_t, unsigned);
    CUresult (*Init)(unsigned);
    CUresult (*DeviceGet)(CUdevice *, int);
    CUresult (*CtxRetain)(CUcontext *, CUdevice);
    CUresult (*CtxSetCurrent)(CUcontext);
#define SYM(field, name) *(void **)&field = dlsym(h, name);
    SYM(HostAlloc, "cuMemHostAlloc")
    if (!HostAlloc) return NULL;  // an older driver, or the stand-in tests/fake_cuda/fake_cuda.c
    SYM(Init, "cuInit")
    SYM(DeviceGet, "cuDeviceGet")
    SYM(CtxRetain, "cuDevicePrimaryCtxRetain")
    SYM(CtxSetCurrent, "cuCtxSetCurrent")
#undef SYM
    if (!Init || !DeviceGet || !CtxRetain || !CtxSetCurrent) return NULL;
    CUdevice d;
    CUcontext ctx;
    if (Init(0) || DeviceGet(&d, 0) || CtxRetain(&ctx, d) || CtxSetCurrent(ctx)) return NULL;
    // Halve on failure rather than give up: the driver may well have less to lock than was asked for.
    for (size_t n = *bytes; n >= PIN_MIN_BYTES; n /= 2) {
        void *p = NULL;
        if (!HostAlloc(&p, n, CU_MEMHOSTALLOC_PORTABLE) && p) {
            *bytes = n;
            return p;
        }
    }
    return NULL;
}

__attribute__((constructor)) static void install_pin_hook(void) { rt_gc_pin_hook = pin_alloc; }
