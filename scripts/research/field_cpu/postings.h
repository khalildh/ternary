// Self-contained read-only token segments written by index.py. Local offsets
// and positions are uint32. Search only the selected snapshot's prefix.
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

enum { INDEX_V = 177147 };
typedef struct {
    int start, length;
    const uint32_t *ids, *offset, *positions;
} Segment;

static Segment *segments;
static int nsegments;
static void *mapping;
static size_t mapped_size;

void field_index_close(void) {
    if (mapping)
        munmap(mapping, mapped_size);
    mapping = NULL;
    free(segments);
    segments = NULL;
    nsegments = 0;
}

i64 field_index_open(const char *path, i64 limit) {
    field_index_close();
    FILE *f = fopen(path, "rb");
    if (!f)
        return -1;
    struct stat src;
    if (fstat(fileno(f), &src) || src.st_size < 12 || src.st_size % 4 || limit < 0) {
        fclose(f);
        return -1;
    }
    mapped_size = src.st_size;
    void *data = mmap(NULL, mapped_size, PROT_READ, MAP_PRIVATE, fileno(f), 0);
    fclose(f);
    if (data == MAP_FAILED)
        return -1;
    mapping = data;
    const uint32_t *p = data, *end = p + mapped_size / 4;
    if (memcmp(p, "TERNIDX1", 8))
        goto invalid;
    p += 2;
    segments = calloc(mapped_size / (4 * INDEX_V) + 1, sizeof(*segments));
    if (!segments)
        goto invalid;
    i64 total = 0;
    while (p < end) {
        i64 n = *p++;
        if (!n || total + n > INT32_MAX || end - p < 2 * n + INDEX_V + 1)
            goto invalid;
        const uint32_t *off = p + n;
        if (off[0] || off[INDEX_V] != n)
            goto invalid;
        if (!limit || total < limit) {
            int length = limit && total + n > limit ? limit - total : n;
            segments[nsegments++] = (Segment){total, length, p, off, off + INDEX_V + 1};
        }
        total += n;
        p += 2 * n + INDEX_V + 1;
    }
    if (!nsegments || total < limit)
        goto invalid;
    return limit ? limit : total;
invalid:
    field_index_close();
    return -1;
}

// Restrict a sorted posting list to positions before the visibility cutoff.
static int posting_end(const Segment *s, int tok) {
    uint32_t lo = s->offset[tok], hi = s->offset[tok + 1];
    if (lo > hi || hi > s->offset[INDEX_V])
        return -1;
    while (lo < hi) {
        uint32_t mid = lo + (hi - lo) / 2;
        if (s->positions[mid] < s->length)
            lo = mid + 1;
        else
            hi = mid;
    }
    return lo;
}

// A phrase or selected span can cross an incremental append boundary.
static int token_at(int pos, int part) {
    while (pos < segments[part].start)
        part--;
    while (pos >= segments[part].start + segments[part].length)
        part++;
    return segments[part].ids[pos - segments[part].start];
}

i64 field_lookup(int weighted) {
    used = 0;
    if (!nsegments)
        return -2;
    if (plen < 3)
        return -1;
    const Segment *last = segments + nsegments - 1;
    int limit = last->start + last->length;
    i64 freq[MAX_QUERY] = {0}, best = 0;
    int at = -1, selected = 0;
    for (int part = 0; part < nsegments; part++) {
        Segment *s = segments + part;
        for (int q = 0; q < plen; q++) {
            int end = posting_end(s, prompt[q]);
            if (end < 0)
                return -2;
            freq[q] += end - s->offset[prompt[q]];
        }
    }
    // Every qualifying phrase begins with a trigram. Its rarest member
    // enumerates all possible starts. Verify the entire match against IDs.
    for (int q = 0; q + 2 < plen; q++) {
        int rare = q;
        for (int j = q + 1; j <= q + 2; j++)
            if (freq[j] < freq[rare])
                rare = j;
        int tok = prompt[rare];
        for (int part = 0; part < nsegments; part++) {
            Segment *s = segments + part;
            int end = posting_end(s, tok);
            for (int j = s->offset[tok]; j < end; j++) {
                if (s->positions[j] >= s->length)
                    return -2;
                int pos = s->start + (int)s->positions[j] - (rare - q);
                if (pos < 0 || pos > limit - 3)
                    continue;
                int k = 0;
                while (q + k < plen && k < limit - pos && token_at(pos + k, part) == prompt[q + k])
                    k++;
                if (k < 3)
                    continue;
                i64 score = k;
                if (weighted) {
                    score = 0;
                    for (int t = q; t < q + k; t++)
                        score += ((i64)1 << 32) / (freq[t] ? freq[t] : 1);
                }
                if (score > best || (score == best && pos > at)) {
                    at = pos;
                    selected = part;
                    best = score;
                }
            }
        }
    }
    if (at >= 0) {
        int begin = at > 12 ? at - 12 : 0;
        used = limit - begin < SPAN ? limit - begin : SPAN;
        for (int j = 0; j < used; j++)
            input[j] = token_at(begin + j, selected);
    }
    return at;
}
