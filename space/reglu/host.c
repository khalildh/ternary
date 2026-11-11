/* The browser's host for the packed recurrent ReGLU toy: tfs/packed_reglu_fast.c (the incremental executor, unchanged,
 * included below) plus the one thing the Python `Run` shell does between microticks (tfs/recurrent_actor.py Run.tick,
 * through PackedNetwork.__call__): the network's first nf outputs are the next state, each port narrowed to its dtype as
 * numpy's astype does (int8 / int32 wrap, bool is x != 0), then fed back as int64.
 *
 * One network at a time (an instance holds one archive: ~137 MB of packed arrays + ~136 MB of executor state).
 * JS owns the packed arrays (h_alloc), writes the prompt into the state, calls h_tick per microtick and reads the
 * observers from h_out.
 */
#include "../../tfs/packed_reglu_fast.c"

static inc_t *net;
static int64_t nf, ny, nports, evaluated, gates;
static const uint32_t *ywires;
static int64_t *state, *out;
static int32_t *pstart, *pstop, *pdtype; /* dtype: 0 int64, 1 int32, 2 int8, 3 bool */

void *h_alloc(int64_t bytes) { return malloc((size_t)(bytes ? bytes : 1)); }
void h_dealloc(void *p) { free(p); }

int h_init(int64_t nw, int64_t nf_, int64_t no, int64_t ny_, int64_t nc, const uint32_t *ci, const int64_t *cv,
           const uint32_t *fw, const uint32_t *ow, const uint32_t *lp, const uint32_t *li, const uint8_t *ls,
           const uint32_t *gp, const uint32_t *gi, const uint8_t *gs, const uint32_t *yw, int64_t np,
           int32_t *start, int32_t *stop, int32_t *dtype) {
    if (net) return -2;
    net = inc_new(nw, nf_, no, nc, ci, cv, fw, ow, lp, li, ls, gp, gi, gs);
    if (!net) return -1;
    nf = nf_, ny = ny_, gates = no, ywires = yw, nports = np, pstart = start, pstop = stop, pdtype = dtype;
    state = calloc((size_t)nf, sizeof(int64_t));
    out = calloc((size_t)ny, sizeof(int64_t));
    if (!state || !out) return -1;
    return 0;
}

int64_t *h_state(void) { return state; }
int64_t *h_out(void) { return out; }
int64_t h_evaluated(void) { return evaluated; }
int64_t h_gates(void) { return gates; }
/* the next step evaluates every gate, as the first step does (the results are equal either way) */
void h_invalidate(void) { if (net) net->valid = 0; }

/* one microtick: out = network(state); state = out[:nf] narrowed per port. 0, or the executors' error code */
int h_tick(void) {
    int64_t stats[1] = {0};
    int r = inc_step(net, ny, ywires, state, out, stats);
    evaluated = stats[0];
    if (r) return r;
    for (int64_t p = 0; p < nports; p++) {
        for (int64_t i = pstart[p]; i < pstop[p]; i++) {
            int64_t x = out[i];
            switch (pdtype[p]) {
            case 1: x = (int64_t)(int32_t)(uint32_t)(uint64_t)x; break;
            case 2: x = (int64_t)(int8_t)(uint8_t)(uint64_t)x; break;
            case 3: x = x != 0; break;
            default: break;
            }
            state[i] = x;
        }
    }
    return 0;
}

void h_free(void) {
    inc_free(net);
    net = 0;
    free(state);
    free(out);
    state = out = 0;
}
