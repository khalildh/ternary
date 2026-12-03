#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <emscripten.h>
typedef struct { const char *pc; int32_t line; uint32_t col_file; } tern_pos_t;
const tern_pos_t tern_pos_table[1];
const int64_t tern_pos_count = 0;
const char *const tern_pos_files[1];

EM_ASYNC_JS(int, later, (int x), {
    await new Promise(resolve => setTimeout(resolve, 5));
    return x + 1;
});

int main(void) {
    int x = 0;
    for (int i = 0; i < 3; ++i) x = later(x);
    printf("async result %d\n", x);
    const char *fail = getenv("ASYNC_EXIT_STATUS");
    if (fail) exit(atoi(fail));
    const char *status = getenv("ASYNC_RETURN_STATUS");
    if (status) return atoi(status);
    return x == 3 ? 0 : 1;
}
