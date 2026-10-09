// take_wsum / scatter_wadd on the GPU (tern/rt_tensor.c, docs/LANGUAGE.md §31): the sparse read and write
// of a triadic memory. Embedded into tern/rt_metal.m and compiled with the other kernels.
//
//   take_wsum    out[b][c] = sum_i w[b][i] * tab[idx[b][i]][c]       one thread per (b, c)
//   scatter_wadd o[r][c] = sat(o[r][c] + sum_q w[q] * src[q / K][c])  one thread per (touched row u, c),
//                over the pairs q of row r = rows[u] (pair[start[u] .. start[u + 1]), grouped by the CPU)
//
// Integer sums wrap modulo 2^64 (ulong) and every thread adds its terms in the CPU's order, so the
// results are the CPU's bit for bit. Threads of one row read neighbouring columns (coalesced).

#include <metal_stdlib>
using namespace metal;

struct tw_params {
    uint B, K, N, pad;
};

template <typename T>
kernel void take_wsum(device const T *tab [[buffer(0)]],
                      device const long *idx [[buffer(1)]],
                      device const long *w [[buffer(2)]],
                      device long *out [[buffer(3)]],
                      constant tw_params &p [[buffer(4)]],
                      uint2 g [[thread_position_in_grid]]) {
    uint c = g.x, b = g.y;
    if (c >= p.N || b >= p.B) return;
    ulong acc = 0, base = (ulong)b * p.K;
    for (uint i = 0; i < p.K; i++) {
        long wk = w[base + i];
        if (wk == 0) continue;
        acc += ulong(wk) * ulong(long(tab[ulong(idx[base + i]) * p.N + c]));
    }
    out[(ulong)b * p.N + c] = long(acc);
}

struct sw_params {
    uint U, K, N, pad;
    long lo, hi;  // the dtype's range (saturation)
};

template <typename T>
kernel void scatter_wadd(device T *o [[buffer(0)]],
                         device const long *rows [[buffer(1)]],
                         device const long *start [[buffer(2)]],
                         device const long *pair [[buffer(3)]],
                         device const long *w [[buffer(4)]],
                         device const long *src [[buffer(5)]],
                         constant sw_params &p [[buffer(6)]],
                         uint2 g [[thread_position_in_grid]]) {
    uint c = g.x, u = g.y;
    if (c >= p.N || u >= p.U) return;
    ulong at = ulong(rows[u]) * p.N + c;
    ulong acc = ulong(long(o[at]));
    for (long q = start[u]; q < start[u + 1]; q++) {
        long pq = pair[q];
        acc += ulong(w[pq]) * ulong(src[ulong(pq / p.K) * p.N + c]);
    }
    long v = long(acc);
    o[at] = T(v < p.lo ? p.lo : v > p.hi ? p.hi : v);
}

#define TW(name, T)                                                                                          \
    template [[host_name("take_wsum_" name)]] kernel void take_wsum<T>(device const T *, device const long *, \
        device const long *, device long *, constant tw_params &, uint2);                                    \
    template [[host_name("scatter_wadd_" name)]] kernel void scatter_wadd<T>(device T *, device const long *, \
        device const long *, device const long *, device const long *, device const long *,                  \
        constant sw_params &, uint2);
TW("8", char)
TW("16", short)
TW("32", int)
TW("64", long)
