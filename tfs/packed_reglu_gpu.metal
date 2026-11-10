#include <metal_stdlib>
using namespace metal;

// Signed arithmetic via unsigned bit patterns: no undefined signed overflow.
inline bool affine(device const uint *idx, device const uchar *sign,
                   uint start, uint stop, device const long *v, thread long &result) {
    ulong sum=0;
    for(uint j=start;j<stop;++j) {
        ulong term=as_type<ulong>(v[idx[j]]);
        if((sign[j>>3]>>(j&7))&1) {
            if(term==(1UL<<63))return false;
            term=0UL-term;
        }
        ulong next=sum+term;
        if(((sum^next)&(term^next))>>63)return false;
        sum=next;
    }
    result=as_type<long>(sum);return true;
}

inline bool product(long l,long g,thread long &result) {
    // Exact unsigned 64x64 -> 128 product using four 32-bit limbs.
    ulong a=as_type<ulong>(l);if(l<0)a=0UL-a;
    ulong b=ulong(g),a0=uint(a),a1=a>>32,b0=uint(b),b1=b>>32;
    ulong w0=a0*b0,t=a1*b0+(w0>>32),w1=uint(t),w2=t>>32;
    w1+=a0*b1;
    ulong hi=a1*b1+w2+(w1>>32),lo=(w1<<32)|ulong(uint(w0));
    if(hi || lo>((l<0)?(1UL<<63):((1UL<<63)-1)))return false;
    result=as_type<long>(l<0?0UL-lo:lo);return true;
}

kernel void constants(device const uint *ci [[buffer(0)]],device const long *cv [[buffer(1)]],
                      device long *v [[buffer(12)]],constant uint2 &span [[buffer(16)]],
                      uint i [[thread_position_in_grid]]) {if(i<span.y)v[ci[i]]=cv[i];}
kernel void inputs(device const uint *fw [[buffer(2)]],device long *v [[buffer(12)]],
                   device const long *x [[buffer(13)]],constant uint2 &span [[buffer(16)]],
                   uint i [[thread_position_in_grid]]) {if(i<span.y)v[fw[i]]=x[i];}
kernel void outputs(device const uint *yw [[buffer(10)]],device const long *v [[buffer(12)]],
                    device long *y [[buffer(14)]],constant uint2 &span [[buffer(16)]],
                    uint i [[thread_position_in_grid]]) {if(i<span.y)y[i]=v[yw[i]];}

inline void evaluate(uint row,device const uint *ow,device const uint *lp,device const uint *li,
                     device const uchar *ls,device const uint *gp,device const uint *gi,
                     device const uchar *gs,device long *v,device atomic_uint *status) {
    uint error=0;long l=0,g=0,y=0;
    if(!affine(li,ls,lp[row],lp[row+1],v,l))error=1;
    else if(!affine(gi,gs,gp[row],gp[row+1],v,g))error=2;
    else if(!product(l,max(g,0L),y))error=3;
    if(error)atomic_fetch_min_explicit(status,row*3+error-1,memory_order_relaxed);
    v[ow[row]]=error?0:y;
}

kernel void gates(device const uint *ow [[buffer(3)]],device const uint *lp [[buffer(4)]],
                  device const uint *li [[buffer(5)]],device const uchar *ls [[buffer(6)]],
                  device const uint *gp [[buffer(7)]],device const uint *gi [[buffer(8)]],
                  device const uchar *gs [[buffer(9)]],device const uint *order [[buffer(11)]],
                  device long *v [[buffer(12)]],device atomic_uint *status [[buffer(15)]],
                  constant uint2 &span [[buffer(16)]],uint i [[thread_position_in_grid]]) {
    if(i>=span.y)return;
    evaluate(order[span.x+i],ow,lp,li,ls,gp,gi,gs,v,status);
}

// Exactly one threadgroup owns a consecutive range of narrow levels. This
// avoids thousands of command dispatches; the device-memory barrier orders
// dependent global activation writes/readbacks between levels within that group.
kernel void narrow(device const uint *ow [[buffer(3)]],device const uint *lp [[buffer(4)]],
                   device const uint *li [[buffer(5)]],device const uchar *ls [[buffer(6)]],
                   device const uint *gp [[buffer(7)]],device const uint *gi [[buffer(8)]],
                   device const uchar *gs [[buffer(9)]],device const uint *order [[buffer(11)]],
                   device long *v [[buffer(12)]],device atomic_uint *status [[buffer(15)]],
                   constant uint2 &span [[buffer(16)]],device const uint *offsets [[buffer(17)]],
                   uint tid [[thread_index_in_threadgroup]],uint width [[threads_per_threadgroup]]) {
    for(uint level=span.x;level<span.x+span.y;++level) {
        for(uint i=offsets[level]+tid;i<offsets[level+1];i+=width)
            evaluate(order[i],ow,lp,li,ls,gp,gi,gs,v,status);
        threadgroup_barrier(mem_flags::mem_device);
    }
}
