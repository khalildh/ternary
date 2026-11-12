/* The packed ReGLU evaluator of packed_reglu_cpu.c, returning every wire, with patches (tfs/reglu_lens.py).
 * A patch (wire, value) overrides the wire right after it is written (constant, input or gate output), so every
 * reader sees the patched value. Patches are sorted by wire. Same checked int64 arithmetic and error codes.
 */
#include <stdint.h>

static int affine(const uint32_t *idx, const uint8_t *sign, uint32_t start,
                  uint32_t stop, const int64_t *v, int64_t *result) {
    int64_t sum=0,term;
    for(uint32_t j=start;j<stop;++j) {
        term=v[idx[j]];
        if((sign[j>>3]>>(j&7))&1) {
            if(__builtin_sub_overflow((int64_t)0,term,&term)) return 1;
        }
        if(__builtin_add_overflow(sum,term,&sum)) return 1;
    }
    *result=sum;return 0;
}

/* v: nw wires (all written here). failed: the gate index of an overflow. */
int lens_eval(int64_t nw,int64_t nf,int64_t no,int64_t nc,
    const uint32_t *ci,const int64_t *cv,const uint32_t *fw,const uint32_t *ow,
    const uint32_t *lp,const uint32_t *li,const uint8_t *ls,
    const uint32_t *gp,const uint32_t *gi,const uint8_t *gs,
    const int64_t *inputs,int64_t np,const uint32_t *pw,const int64_t *pv,int64_t *v,int64_t *failed) {
    for(int64_t i=0;i<nw;++i)v[i]=0;
    for(int64_t i=0;i<nc;++i)v[ci[i]]=cv[i];
    for(int64_t i=0;i<nf;++i)v[fw[i]]=inputs[i];
    /* patches of constants and inputs first; gate outputs are written in order below */
    for(int64_t k=0;k<np;++k)v[pw[k]]=pv[k];
    int64_t k=0;
    for(int64_t i=0;i<no;++i) {
        int64_t l,g;
        if(affine(li,ls,lp[i],lp[i+1],v,&l)){*failed=i;return 1;}
        if(affine(gi,gs,gp[i],gp[i+1],v,&g)){*failed=i;return 2;}
        if(g<0)g=0;
        if(__builtin_mul_overflow(l,g,&v[ow[i]])){*failed=i;return 3;}
        while(k<np&&pw[k]<ow[i])++k;
        if(k<np&&pw[k]==ow[i])v[ow[i]]=pv[k];
    }
    return 0;
}
