// C foreign function interface helpers (tern/ffi.py): C strings returned to tern are copied into
// collector-owned memory, so tern never holds a pointer whose lifetime C controls.
#include <stdint.h>
#include <stdio.h>
#include <string.h>

void *rt_alloc_atomic(size_t n);
void rt_error(const char *msg);

static char *copy(const char *s) {
    size_t n = strlen(s) + 1;
    char *r = rt_alloc_atomic(n);
    memcpy(r, s, n);
    return r;
}

// the str result of an extern function; name is the function's, for the error
char *rt_ffi_str(const char *s, const char *name) {
    if (!s) {
        char buf[256];
        snprintf(buf, sizeof buf, "%s() returned a null string", name);
        rt_error(buf);
    }
    return copy(s);
}

char *rt_ptr_str(const char *p) {
    if (!p) rt_error("ptr_str() of a null pointer");
    return copy(p);
}
