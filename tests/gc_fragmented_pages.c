// Reproduce a bounded arena with two free workspaces separated by live pages.
// A medium request must not consume the only run that can fit the next large
// tensor. Include the collector to construct the post-sweep layout directly,
// independent of conservative stack roots or the host's virtual memory limit.
#include "../tern/rt_gc.c"
#include <assert.h>

int64_t rt_error_handler;
void rt_error(const char *m) { fprintf(stderr, "%s\n", m); exit(2); }
#if defined(__x86_64__)
static __thread int64_t test_regs[32];
int64_t *rt_x86_regs(void) { return test_regs; }
#endif

int main(void) {
    init();
    rg[R_MAIN].npages = rg[R_MAIN].frontier = 242;
    set_limits();
    bucket_push(0, 80);
    bucket_push(81, 160);
    int fresh;
    uint32_t medium = take_pages(65, 0, &fresh);
    uint32_t large = take_pages(150, 0, &fresh);
    // Both allocations fit without extending the arena or overlapping the
    // live separators. The original last-fit policy fails the second request.
    assert(medium + 65 <= 80);
    assert(large >= 81 && large + 150 <= 241);
    memset(page_addr(medium), 0x35, 65 * PAGE_SIZE);
    memset(page_addr(large), 0x79, 150 * PAGE_SIZE);
    assert((unsigned char)page_addr(medium)[65 * PAGE_SIZE - 1] == 0x35);
    puts("bounded fragmented workspaces fit");
    return 0;
}
