// Exercise the browser storage adapter through libc, including the tensor
// loader's mmap-copy-unmap path. No model arithmetic lives in this fixture.
#include <stdint.h>
#include <stdio.h>
#include <unistd.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <assert.h>
typedef struct { const char *pc; int32_t line; uint32_t col_file; } tern_pos_t;
const tern_pos_t tern_pos_table[1];
const int64_t tern_pos_count = 0;
const char *const tern_pos_files[1];

int main(void) {
    const size_t n = 3 * 1024 * 1024 + 7;
    int fd = open("/input/data", O_RDONLY);
    assert(fd >= 0);
    struct stat s;
    assert(fstat(fd, &s) == 0 && s.st_size == n);
    unsigned char *p = mmap(NULL, n, PROT_READ, MAP_PRIVATE, fd, 0);
    assert(p != MAP_FAILED);
    for (size_t i = 0; i < n; ++i) assert(p[i] == (unsigned char)(i * 13));
    unsigned char tail[8];
    assert(lseek(fd, -7, SEEK_END) == n - 7);
    assert(read(fd, tail, 8) == 7);
    assert(read(fd, tail, 8) == 0);
    int out = open("/output/data", O_CREAT | O_TRUNC | O_RDWR, 0666);
    assert(out >= 0);
    assert(write(out, p, n) == n);
    assert(lseek(out, 10, SEEK_SET) == 10);
    assert(write(out, "abc", 3) == 3);
    assert(lseek(out, 10, SEEK_SET) == 10);
    assert(read(out, tail, 3) == 3 && tail[0] == 'a' && tail[2] == 'c');
    assert(ftruncate(out, n - 1) == 0 && fsync(out) == 0);
    assert(munmap(p, n) == 0);
    close(fd); close(out);
    puts("storage mmap/read/seek/write/truncate passed");
    return 0;
}
