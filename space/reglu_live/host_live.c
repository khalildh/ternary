/* The live viewer's host: the Space's host.c (tfs/packed_reglu_fast.c's incremental executor + the Run shell's state
 * feedback), plus read access for the viewer (space/reglu_live, docs/reglu_live_viewer.md):
 *   h_counters(group, n)  a group id per gate (the provenance node of tfs/reglu_lens.py) and the group count, or 0 to
 *                         turn the counters off; then h_nev / h_nch / h_nnz: per group, the gates the last microtick
 *                         evaluated, changed, and left nonzero (inc_counters)
 *   h_wires()             the executor's wire bank (int64 per wire): the viewer reads its probes (wire ids from the
 *                         provenance lowering) from here; nothing writes it but the executor
 *   h_recount(dst)        per group, the nonzero gate outputs counted from the wire bank (the exactness check of nnz)
 */
#include "../reglu/host.c"

static uint32_t *cnt;   /* 3 * ngroups: evaluated, changed, nonzero */
static int64_t ngroups;
static const uint16_t *groups;

int h_counters(const uint16_t *group, int64_t n) {
    if (!net) return -1;
    free(cnt);
    cnt = 0, ngroups = 0, groups = 0;
    if (group) {
        cnt = calloc((size_t)(3 * n), sizeof(uint32_t));
        if (!cnt) return -1;
        ngroups = n, groups = group;
        inc_counters(net, group, n, cnt, cnt + n, cnt + 2 * n);
    } else {
        inc_counters(net, 0, 0, 0, 0, 0);
    }
    return 0;
}

uint32_t *h_nev(void) { return cnt; }
uint32_t *h_nch(void) { return cnt ? cnt + ngroups : 0; }
uint32_t *h_nnz(void) { return cnt ? cnt + 2 * ngroups : 0; }
int64_t *h_wires(void) { return net ? net->v : 0; }

void h_recount(uint32_t *dst) {
    memset(dst, 0, (size_t)ngroups * sizeof(uint32_t));
    for (int64_t i = 0; i < gates; i++)
        if (net->v[net->ow[i]]) dst[groups[i]]++;
}
