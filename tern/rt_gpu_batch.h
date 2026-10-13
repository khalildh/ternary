// GPU batches (tern/rt_gpu_batch.m): shared by tern/rt_metal.m and tern/rt_gpu_batch.m (Objective-C).
#pragma once
#import <Metal/Metal.h>
#include <stdint.h>

// tern/rt_metal.m
int rt_metal_ready(void);
id<MTLDevice> rt_metal_device(void);
id<MTLCommandQueue> rt_metal_queue(void);
id<MTLBuffer> rt_metal_view(const void *p, size_t n, NSUInteger *off);
void rt_metal_wait(id<MTLCommandBuffer> cb);

// tern/rt_gpu_batch.m
int rt_batch_on(void);                    // a batch is open on this thread: queue instead of running
void rt_batch_sync(void);                 // run the queued work, raise its first error (no-op without any)
id<MTLCommandBuffer> rt_batch_cb_peek(void);         // the batch's command buffer if made, else nil
id<MTLComputeCommandEncoder> rt_batch_encoder(void);  // the batch's encoder, after a barrier
id<MTLComputeCommandEncoder> rt_batch_enc_peek(void);
id<MTLCommandBuffer> rt_batch_cb(void);   // the batch's command buffer (made on first use); nil without a batch
id<MTLBuffer> rt_batch_slot(NSUInteger *off);  // the current op's status slot (8 uint32 words)
void rt_batch_keep(const void *p);        // keep the object holding p alive until the batch's work is done
int rt_batch_op(uint32_t b0, const char *m0, uint32_t b1, const char *m1, uint32_t b2, const char *m2, uint32_t b3,
                const char *m3);          // open a queued op (its status slot)
void rt_batch_prof_name(const char *name);  // TERN_GPU_BATCH_PROF=1: the current op's name in the profile
void rt_batch_out_once(const void *p, int64_t bytes);  // [p, p + bytes) may be written by queued work
void rt_batch_sat_buffer(id<MTLBuffer> b, size_t n);  // n uint32 saturation counts, added at the sync
