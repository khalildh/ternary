// GPU batches (tern/rt_gpu_batch.m, docs/gpu_training.md "Batches"): the C side, for the trainer runtimes.
//
// A batch-aware builtin checks rt_batch_on(): if set, it allocates its results, opens an op
// (rt_batch_op: the flag bits its kernels set and the CPU's message for each, in the CPU's order of
// checks), queues its kernels (rt_bq_*, or the rt_metal.m entry points, which take the batch's command
// buffer) and returns at once. Every other builtin of these runtimes calls rt_batch_sync() first, which
// runs the queued work (no-op without any).
#pragma once
#include <stdint.h>

int rt_batch_on(void);
void rt_batch_sync(void);
void rt_batch_wait(void);   // finish queued work, download nothing
void rt_batch_invalidate(const void *lo, const void *hi);  // the host is writing these bytes
int rt_batch_op(uint32_t b0, const char *m0, uint32_t b1, const char *m1, uint32_t b2, const char *m2, uint32_t b3,
                const char *m3);
void rt_batch_keep(const void *p);
void rt_batch_out(const void *p, int bits);  // a queued result and the signed bits its op guarantees (0: none)
void rt_batch_out_n(const void *p, int bits, int64_t bytes);  // the same for any data of `bytes` bytes
int rt_batch_bound(const void *p);           // -1: not a queued result; else its bound (0: unknown)
int rt_batch_writes(const void *lo, const void *hi);  // queued work writes some byte of [lo, hi)
void rt_batch_defer(void (*fn)(void *ctx, int64_t arg, const uint32_t *slot), void *ctx, int64_t arg);

// tern/metal/iops.metal
enum { EW_ADD, EW_ADDC, EW_MUL, EW_SILU, EW_SILU_BWD, EW_MUL_BWD, EW_SATC_RSHR, EW_RSHR };
void rt_bq_check(const int64_t *src, int64_t n, int64_t mul, int64_t lo, int64_t hi, uint32_t bit);
void rt_bq_ew(int op, const int64_t *a, const int64_t *b, const int64_t *c, int64_t c_n, int64_t *y, int64_t *y2,
              int64_t n, int64_t s1, int64_t s2);
void rt_bq_rope(const int64_t *x, const int64_t *tab, int64_t tab_n, int64_t *y, int64_t n, int64_t D, int64_t T,
                int64_t hd, int64_t half, int bwd);
void rt_bq_norm(const int64_t *x, const int64_t *g, int64_t *q, int64_t *a, int64_t *rms, int64_t rows, int64_t n);
void rt_bq_norm_bwd(const int64_t *x, const int64_t *g, const int64_t *dy, int64_t *dx, int64_t *dg, int64_t rows,
                    int64_t n);
void rt_bq_dot(const int64_t *a, const int64_t *b, int64_t n, int64_t shift, int64_t *dst, int64_t dst_n, int64_t k);
void rt_bq_tu_stats(const int64_t *G, int64_t n);
void rt_bq_tu_update(uint8_t *idx, int64_t idx_n, int8_t *acc, int64_t acc_n, const int64_t *G, int64_t rows,
                     int64_t cols, int64_t groups, int64_t K, int64_t S, uint32_t key, int32_t decay, int rowmajor,
                     int frac);

#define BATCH_MAX_N ((int64_t)1 << 31)  // elements a queued elementwise kernel takes (32-bit thread ids)
