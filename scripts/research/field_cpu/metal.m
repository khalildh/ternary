// Synchronous bridge for the single-session integer field research driver.
// Keep model buffers resident and reuse shared input/output scratch.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <dlfcn.h>
#include <stdint.h>

static id<MTLDevice> device;
static id<MTLCommandQueue> queue;
static id<MTLComputePipelineState> pipeline;
static id<MTLBuffer> inputs, outputs;
static NSMutableDictionary<NSValue *, id<MTLBuffer>> *matrices;

static void require_metal(BOOL ok, NSString *stage, NSError *error) {
    if (!ok) {
        NSLog(@"Field Metal failure at %@ %@", stage, error);
        abort();
    }
}

static void setup(void) {
    Dl_info info;
    require_metal(dladdr((void *)&setup, &info) != 0, @"library location", nil);
    NSString *dir = [[NSString stringWithUTF8String:info.dli_fname] stringByDeletingLastPathComponent];
    NSURL *url = [NSURL fileURLWithPath:[dir stringByAppendingPathComponent:@"products.metallib"]];
    device = MTLCreateSystemDefaultDevice();
    queue = [device newCommandQueue];
    require_metal(queue != nil, @"device", nil);
    NSError *error = nil;
    id<MTLLibrary> library = [device newLibraryWithURL:url error:&error];
    require_metal(library != nil, @"load shader", error);
    id<MTLFunction> fn = [library newFunctionWithName:@"field_product"];
    require_metal(fn != nil, @"field_product", nil);
    pipeline = [device newComputePipelineStateWithFunction:fn error:&error];
    require_metal(pipeline.maxTotalThreadsPerThreadgroup >= 256, @"pipeline", error);
    matrices = [NSMutableDictionary dictionary];
}

void field_metal_mm(const int8_t *w, const void *x, int32_t *y, int n, int rows, int k, int stride, int cube) {
    @autoreleasepool {
        if (!pipeline) setup();
        NSValue *key = [NSValue valueWithPointer:w];
        if (!matrices[key]) {
            id<MTLBuffer> buf = [device newBufferWithBytes:w length:rows*k options:MTLResourceStorageModeShared];
            require_metal(buf != nil, @"weights", nil);
            matrices[key] = buf;
        }
        NSUInteger inBytes = n * k * (cube ? 2 : 1), outBytes = n * stride * sizeof(int32_t);
        if (inputs.length < inBytes)
            inputs = [device newBufferWithLength:inBytes options:MTLResourceStorageModeShared];
        if (outputs.length < outBytes)
            outputs = [device newBufferWithLength:outBytes options:MTLResourceStorageModeShared];
        require_metal(inputs && outputs, @"scratch", nil);
        memcpy(inputs.contents, x, inBytes);
        id<MTLCommandBuffer> command = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [command computeCommandEncoder];
        require_metal(enc != nil, @"encoder", nil);
        [enc setComputePipelineState:pipeline];
        [enc setBuffer:matrices[key] offset:0 atIndex:0];
        [enc setBuffer:inputs offset:0 atIndex:1];
        [enc setBuffer:inputs offset:0 atIndex:2];
        [enc setBuffer:outputs offset:0 atIndex:3];
        uint32_t params[] = {n, k, stride, cube};
        [enc setBytes:params length:sizeof(params) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(rows/16, (n+15)/16, 1)
             threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
        [enc endEncoding];
        [command commit];
        [command waitUntilCompleted];
        require_metal(command.status == MTLCommandBufferStatusCompleted, @"product", command.error);
        for (int i = 0; i < n; i++)
            memcpy(y + i * stride, (const int32_t *)outputs.contents + i * stride, rows * sizeof(int32_t));
    }
}
