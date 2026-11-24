/* The live viewer's host: the Space's host.c (tfs/packed_reglu_fast.c's incremental executor + the Run shell's state
 * feedback), plus read access for the viewer (space/reglu_live, docs/reglu_live_viewer.md):
 *   h_counters(group, n)  a group id per gate (the provenance node of tfs/reglu_lens.py) and the group count, or 0 to
 *                         turn the counters off; then h_nev / h_nch / h_nnz: per group, the gates the last microtick
 *                         evaluated, changed, and left nonzero (inc_counters); and the kept analysis (inc_keep):
 *                         h_nkeep / h_nkeepo / h_nchkeep, per group the gates kept for the next state, kept for the
 *                         next state or the observers, and changed and kept for the next state; h_live() the per-wire
 *                         kept bits (1 next state, 2 observers)
 *   h_wires()             the executor's wire bank (int64 per wire): the viewer reads its probes (wire ids from the
 *                         provenance lowering) from here; nothing writes it but the executor
 *   h_recount(dst)        per group, the nonzero gate outputs counted from the wire bank (the exactness check of nnz)
 */
#include "../reglu/host.c"

static uint32_t *cnt;   /* 6 * ngroups: evaluated, changed, nonzero, kept, kept incl. observers, changed and kept */
static int64_t ngroups;
static const uint16_t *groups;
static int keep_on;

int h_counters(const uint16_t *group, int64_t n) {
    if (!net) return -1;
    inc_keep(net, 0, 0, 0);
    keep_on = 0;
    inc_counters(net, 0, 0, 0, 0, 0);
    free(cnt);
    cnt = 0, ngroups = 0, groups = 0;
    if (group) {
        cnt = calloc((size_t)(6 * n), sizeof(uint32_t));
        if (!cnt) return -1;
        ngroups = n, groups = group;
        inc_counters(net, group, n, cnt, cnt + n, cnt + 2 * n);
        if (inc_keep(net, cnt + 3 * n, cnt + 4 * n, cnt + 5 * n)) return -1;
        keep_on = 1;
    }
    return 0;
}

uint32_t *h_nev(void) { return cnt; }
uint32_t *h_nch(void) { return cnt ? cnt + ngroups : 0; }
uint32_t *h_nnz(void) { return cnt ? cnt + 2 * ngroups : 0; }
/* the kept analysis on (the default with the counters) or off (it costs about a step's time per microtick); the
 * next step evaluates every gate. 0, or -1 */
int h_keep(int on) {
    if (!net || !cnt) return -1;
    keep_on = on && !inc_keep(net, cnt + 3 * ngroups, cnt + 4 * ngroups, cnt + 5 * ngroups);
    if (!on) inc_keep(net, 0, 0, 0);
    return on && !keep_on ? -1 : 0;
}
int h_keep_on(void) { return keep_on; }

uint32_t *h_nkeep(void) { return cnt ? cnt + 3 * ngroups : 0; }
uint32_t *h_nkeepo(void) { return cnt ? cnt + 4 * ngroups : 0; }
uint32_t *h_nchkeep(void) { return cnt ? cnt + 5 * ngroups : 0; }
const uint8_t *h_live(void) { return net ? inc_live(net) : 0; }
int64_t *h_wires(void) { return net ? net->v : 0; }

void h_recount(uint32_t *dst) {
    memset(dst, 0, (size_t)ngroups * sizeof(uint32_t));
    for (int64_t i = 0; i < gates; i++)
        if (net->v[net->ow[i]]) dst[groups[i]]++;
}
