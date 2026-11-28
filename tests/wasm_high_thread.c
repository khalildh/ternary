// Force pthread metadata above 2 GiB without touching a multi-GB data array.
// MEMORY64=2's JS Atomics indices must use unsigned shifts there.
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <pthread.h>
#include <assert.h>
typedef struct { const char *pc; int32_t line; uint32_t col_file; } tern_pos_t;
const tern_pos_t tern_pos_table[1];
const int64_t tern_pos_count = 0;
const char *const tern_pos_files[1];
static void *work(void *value) { return (void *)((uintptr_t)value + 1); }
static void *volatile keep;
int main(void) {
    keep = malloc((size_t)2300 * 1024 * 1024);
    void *reserved = keep;
    assert(reserved);
    pthread_t thread;
    assert(pthread_create(&thread, NULL, work, (void *)41) == 0);
    assert((uintptr_t)thread > UINT32_C(0x80000000));
    void *answer = NULL;
    assert(pthread_join(thread, &answer) == 0 && (uintptr_t)answer == 42);
    free(reserved);
    puts("high-address pthread exact");
    return 0;
}
