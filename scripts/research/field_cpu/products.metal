#include <metal_stdlib>
using namespace metal;

// Integer products for next6. A 16x16 group shares a tile of 64 input
// columns. All inner lengths are multiples of 64, including the pair codes.
// Each lane computes one output. Pad only the final partial batch of rows.
kernel void field_product(device const char4 *weights [[buffer(0)]],
                          device const char4 *bytes [[buffer(1)]],
                          device const short4 *pairs [[buffer(2)]],
                          device int *out [[buffer(3)]],
                          constant uint4 &params [[buffer(4)]],
                          uint2 lane [[thread_position_in_threadgroup]],
                          uint2 group [[threadgroup_position_in_grid]]) {
    uint r = 16 * group.x + lane.x;
    uint i = 16 * group.y + lane.y;
    uint k4 = params.y / 4;
    threadgroup short4 a[16][16];
    threadgroup char4 b[16][16];
    int4 sum = 0;
    for (uint j = 0; j < k4; j += 16) {
        uint idx = min(i, params.x - 1u) * k4 + j + lane.x;
        a[lane.y][lane.x] = params.w ? pairs[idx] : short4(bytes[idx]);
        b[lane.x][lane.y] = weights[r * k4 + j + lane.y];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint t = 0; t < 16; t++)
            sum += int4(a[lane.y][t]) * int4(b[lane.x][t]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (i < params.x)
        out[i * params.z + r] = sum.x + sum.y + sum.z + sum.w;
}
