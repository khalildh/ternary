/* Generic CPU evaluator for head-free integer ReGLU weight programs.
 * No division, square root, normalization, actor or phase algorithms here.
 * Arithmetic is checked: invalid bounds fail instead of invoking signed UB.
 */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

int reglu_eval(int64_t rows, int64_t nw, int64_t nf, int64_t no, int64_t ny,
               const int64_t *initial, const int64_t *fw, const int64_t *ow,
               const int64_t *lp, const int64_t *li, const int64_t *lc,
               const int64_t *gp, const int64_t *gi, const int64_t *gc,
               const int64_t *yw, const int64_t *inputs, int64_t *outputs) {
    int64_t *v = malloc((size_t)nw * sizeof(*v));
    if (!v) return -1;
    for (int64_t row=0; row<rows; ++row) {
        memcpy(v, initial, (size_t)nw * sizeof(*v));
        for (int64_t j=0; j<nf; ++j) v[fw[j]]=inputs[row*nf+j];
        for (int64_t op=0; op<no; ++op) {
            int64_t l=0, g=0, term;
            for (int64_t j=lp[op]; j<lp[op+1]; ++j) {
                if (__builtin_mul_overflow(lc[j],v[li[j]],&term) ||
                    __builtin_add_overflow(l,term,&l)) { free(v); return 1; }
            }
            for (int64_t j=gp[op]; j<gp[op+1]; ++j) {
                if (__builtin_mul_overflow(gc[j],v[gi[j]],&term) ||
                    __builtin_add_overflow(g,term,&g)) { free(v); return 2; }
            }
            if (g<0) g=0;
            if (__builtin_mul_overflow(l,g,&v[ow[op]])) { free(v); return 3; }
        }
        for (int64_t j=0; j<ny; ++j) outputs[row*ny+j]=v[yw[j]];
    }
    free(v);
    return 0;
}
