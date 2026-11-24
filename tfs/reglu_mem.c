/* The ReGLU executor with addressed memory (docs/reglu_incircuit_learn.md, "Addressed memory"): one program, the same
 * every tick, over a register file and a flat int64 memory of regions.
 *
 * A tick: (1) every input port is filled: a register, or `len` cells of its region at the offset in its address
 * register (the previous tick computed it), or zeros when its zero-page register is 1, or the port's benign values
 * when its unit is disabled; reads see the memory as it was at the start of the tick. (2) The program runs (checked
 * int64, as reglu_cpu.c); with skip = 1 a disabled unit's gates are not evaluated and the wires it exports are 0.
 * (3) Every write port whose enable output is 1 writes its block at the offset in its write-address register, after
 * every read; (4) the next registers are the program's register outputs, and dom gains this tick's faults.
 *
 * Faults (counted into dom, never a wrap): a read or write outside its region (the read gets the benign values, the
 * write is dropped); a write into a protected range (dropped); a written cell outside the region's range (the block is
 * dropped); two writes overlapping in one region in one tick (the later one is dropped); a read cell outside the
 * port's domain (the port gets the benign values). A register outside its domain at the start of a tick, an int64
 * overflow in a gate or a non-bit write enable is an error: the tick stops and returns a code.
 */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

enum { IP_FA, IP_FB, IP_KIND, IP_REG, IP_REGION, IP_ADDR, IP_ZP, IP_UNIT, IP_BENIGN, IP_LO, IP_HI, IP_N };
enum { OP_YA, OP_YB, OP_KIND, OP_REG, OP_REGION, OP_WADDR, OP_WEN, OP_N };
enum { RG_OFF, RG_SIZE, RG_LO, RG_HI, RG_N };
enum { UN_OA, UN_OB, UN_EN, UN_XA, UN_XB, UN_N };
enum { F_READ_OOB, F_WRITE_OOB, F_PROTECTED, F_RANGE, F_OVERLAP, F_DOMAIN, F_N };

typedef struct {
    int64_t nw, nf, no, ny, nregs, npi, npo, nr, nprot, nu, dom;
    const int64_t *initial, *fw, *ow, *lp, *li, *lc, *gp, *gi, *gc, *yw;
    const int64_t *reg_lo, *reg_hi, *reg_chk, *pi, *po, *rg, *prot, *un, *exports, *benign;
    int64_t *v, *next, *acc;
} ctx_t;

void *reglu_mem_new(int64_t *dims, const int64_t **arr) {
    ctx_t *c = calloc(1, sizeof(*c));
    if (!c) return NULL;
    c->nw = dims[0]; c->nf = dims[1]; c->no = dims[2]; c->ny = dims[3]; c->nregs = dims[4]; c->npi = dims[5];
    c->npo = dims[6]; c->nr = dims[7]; c->nprot = dims[8]; c->nu = dims[9]; c->dom = dims[10];
    c->initial = arr[0]; c->fw = arr[1]; c->ow = arr[2]; c->lp = arr[3]; c->li = arr[4]; c->lc = arr[5];
    c->gp = arr[6]; c->gi = arr[7]; c->gc = arr[8]; c->yw = arr[9]; c->reg_lo = arr[10]; c->reg_hi = arr[11];
    c->reg_chk = arr[12]; c->pi = arr[13]; c->po = arr[14]; c->rg = arr[15]; c->prot = arr[16]; c->un = arr[17];
    c->exports = arr[18]; c->benign = arr[19];
    c->v = malloc((size_t)c->nw * sizeof(int64_t));
    c->next = malloc((size_t)(c->nregs + 1) * sizeof(int64_t));
    c->acc = malloc((size_t)(3 * c->npo + 3) * sizeof(int64_t));
    if (!c->v || !c->next || !c->acc) { free(c->v); free(c->next); free(c->acc); free(c); return NULL; }
    memcpy(c->v, c->initial, (size_t)c->nw * sizeof(int64_t));
    return c;
}

void reglu_mem_free(void *p) {
    ctx_t *c = p;
    if (!c) return;
    free(c->v); free(c->next); free(c->acc); free(c);
}

static int eval_ops(ctx_t *c, int64_t o0, int64_t o1) {
    int64_t *v = c->v;
    for (int64_t op = o0; op < o1; ++op) {
        int64_t l = 0, g = 0, term;
        for (int64_t j = c->lp[op]; j < c->lp[op + 1]; ++j)
            if (__builtin_mul_overflow(c->lc[j], v[c->li[j]], &term) || __builtin_add_overflow(l, term, &l)) return 1;
        for (int64_t j = c->gp[op]; j < c->gp[op + 1]; ++j)
            if (__builtin_mul_overflow(c->gc[j], v[c->gi[j]], &term) || __builtin_add_overflow(g, term, &g)) return 2;
        if (g < 0) g = 0;
        if (__builtin_mul_overflow(l, g, &v[c->ow[op]])) return 3;
    }
    return 0;
}

static int unit_on(ctx_t *c, const int64_t *regs, int64_t u) {
    return u < 0 || regs[c->un[u * UN_N + UN_EN]] != 0;
}

/* one tick; faults[F_N] receives this tick's fault counts. Returns 0, or an error code. */
int reglu_mem_tick(void *p, int64_t *regs, int64_t *mem, int64_t skip, int64_t *faults) {
    ctx_t *c = p;
    int64_t *v = c->v;
    for (int64_t k = 0; k < F_N; ++k) faults[k] = 0;
    for (int64_t r = 0; r < c->nregs; ++r)
        if (c->reg_chk[r] && (regs[r] < c->reg_lo[r] || regs[r] > c->reg_hi[r])) return 10;
    /* (1) the input ports */
    for (int64_t k = 0; k < c->npi; ++k) {
        const int64_t *q = c->pi + k * IP_N;
        int64_t n = q[IP_FB] - q[IP_FA];
        const int64_t *fw = c->fw + q[IP_FA];
        if (q[IP_KIND] == 0) { for (int64_t j = 0; j < n; ++j) v[fw[j]] = regs[q[IP_REG] + j]; continue; }
        const int64_t *ben = c->benign + q[IP_BENIGN];
        const int64_t *src = ben;
        if (unit_on(c, regs, q[IP_UNIT])) {
            if (q[IP_ZP] >= 0 && regs[q[IP_ZP]]) {
                for (int64_t j = 0; j < n; ++j) v[fw[j]] = 0;
                continue;
            }
            const int64_t *rg = c->rg + q[IP_REGION] * RG_N;
            int64_t off = regs[q[IP_ADDR]];
            if (off < 0 || off > rg[RG_SIZE] - n) faults[F_READ_OOB]++;
            else {
                src = mem + rg[RG_OFF] + off;
                for (int64_t j = 0; j < n; ++j)
                    if (src[j] < q[IP_LO] || src[j] > q[IP_HI]) { faults[F_DOMAIN]++; src = ben; break; }
            }
        }
        for (int64_t j = 0; j < n; ++j) v[fw[j]] = src[j];
    }
    /* (2) the program, unit ranges skipped when asked and disabled */
    int64_t at = 0;
    for (int64_t u = 0; u <= c->nu; ++u) {
        int64_t oa = u < c->nu ? c->un[u * UN_N + UN_OA] : c->no;
        int rc = eval_ops(c, at, oa);
        if (rc) return rc;
        if (u == c->nu) break;
        const int64_t *q = c->un + u * UN_N;
        if (skip && !regs[q[UN_EN]]) {
            for (int64_t j = q[UN_XA]; j < q[UN_XB]; ++j) v[c->exports[j]] = 0;
        } else if ((rc = eval_ops(c, q[UN_OA], q[UN_OB]))) return rc;
        at = q[UN_OB];
    }
    /* (3) the writes, after every read */
    int64_t nacc = 0;
    for (int64_t k = 0; k < c->npo; ++k) {
        const int64_t *q = c->po + k * OP_N;
        if (q[OP_KIND] != 1) continue;
        int64_t en = v[c->yw[q[OP_WEN]]];
        if (en != 0 && en != 1) return 11;
        if (!en) continue;
        int64_t n = q[OP_YB] - q[OP_YA];
        const int64_t *rg = c->rg + q[OP_REGION] * RG_N;
        int64_t off = regs[q[OP_WADDR]];
        if (off < 0 || off > rg[RG_SIZE] - n) { faults[F_WRITE_OOB]++; continue; }
        int bad = 0;
        for (int64_t j = 0; j < c->nprot && !bad; ++j) {
            const int64_t *pr = c->prot + 3 * j;
            if (pr[0] == q[OP_REGION] && off < pr[2] && off + n > pr[1]) bad = 1;
        }
        if (bad) { faults[F_PROTECTED]++; continue; }
        const int64_t *y = c->yw + q[OP_YA];
        for (int64_t j = 0; j < n && !bad; ++j)
            if (v[y[j]] < rg[RG_LO] || v[y[j]] > rg[RG_HI]) bad = 1;
        if (bad) { faults[F_RANGE]++; continue; }
        for (int64_t j = 0; j < nacc && !bad; ++j)
            if (c->acc[3 * j] == q[OP_REGION] && off < c->acc[3 * j + 2] && off + n > c->acc[3 * j + 1]) bad = 1;
        if (bad) { faults[F_OVERLAP]++; continue; }
        c->acc[3 * nacc] = q[OP_REGION]; c->acc[3 * nacc + 1] = off; c->acc[3 * nacc + 2] = off + n; nacc++;
        int64_t *dst = mem + rg[RG_OFF] + off;
        for (int64_t j = 0; j < n; ++j) dst[j] = v[y[j]];
    }
    /* (4) the next registers; dom gains the faults */
    memcpy(c->next, regs, (size_t)c->nregs * sizeof(int64_t));
    for (int64_t k = 0; k < c->npo; ++k) {
        const int64_t *q = c->po + k * OP_N;
        if (q[OP_KIND] == 0)
            for (int64_t j = 0; j < q[OP_YB] - q[OP_YA]; ++j) c->next[q[OP_REG] + j] = v[c->yw[q[OP_YA] + j]];
    }
    int64_t total = 0;
    for (int64_t k = 0; k < F_N; ++k) total += faults[k];
    if (__builtin_add_overflow(c->next[c->dom], total, &c->next[c->dom])) return 12;
    memcpy(regs, c->next, (size_t)c->nregs * sizeof(int64_t));
    return 0;
}

/* the program's outputs of the last tick (observers included), by yw position */
void reglu_mem_outputs(void *p, int64_t *out) {
    ctx_t *c = p;
    for (int64_t j = 0; j < c->ny; ++j) out[j] = c->v[c->yw[j]];
}
