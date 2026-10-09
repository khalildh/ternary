// Maps and sets for compiled tern programs (the interpreter's counterpart is tern/maps.py).
//
// An insertion-ordered hash map, like CPython's dict: entries are appended to a dense array
// {key, value, hash, live} in insertion order, and an open-addressing index (linear probing)
// maps a hash to an entry number. Setting an existing key updates its entry in place (it keeps
// its position); removing a key clears `live` and leaves a tombstone in the index; iteration
// walks the entries in order and skips dead ones. So the order of map_keys / map_values /
// map_items / set_items is insertion order, independent of the hash values, and identical to
// the interpreter's (a Python dict).
//
// When the entry array is full it is rebuilt (dropping dead entries) with room for 2x the live
// entries; the index always has at least twice as many slots as the entry array, so a probe
// always finds an empty slot.
//
// Keys and values are 8-byte tern slots. Hashing and equality are per key type: the compiler
// passes the two functions when the map is created (rt_hash_word / rt_eq_word for int, trit,
// logic; rt_hash_str / rt_eq_str for str; generated helpers for tuples and user types, which
// combine their fields' hashes with rt_hash_mix). Hashes use fixed constants, so a program
// behaves the same on every run. A set is a map whose values are unused.
//
// All memory comes from the collector (tern/rt_gc.c): the map header and entries are scanned
// (keys and values may be pointers); the index holds only entry numbers (atomic).

#include <stdint.h>
#include <string.h>

void rt_error(const char *msg);
void *rt_alloc(size_t n);
void *rt_alloc_atomic_zeroed(size_t n);
void rt_list_push(void *l, int64_t v);
void *rt_list_new(void);

typedef int64_t (*hash_fn)(int64_t);
typedef int64_t (*eq_fn)(int64_t, int64_t);  // 1 if equal (the compiler's == helpers return 1 / -1)

typedef struct { int64_t key, val; uint64_t hash; int64_t live; } entry_t;
typedef struct {
    int64_t len;      // live entries
    int64_t used;     // entries used, dead ones included
    int64_t cap;      // entry capacity
    int64_t mask;     // index slots - 1 (a power of two minus one), or -1 before the first insert
    entry_t *entries;
    int32_t *index;   // 0: empty, -1: tombstone, else entry number + 1
    hash_fn hash;
    eq_fn eq;
} map_t;

typedef struct { int64_t len, cap; int64_t *items; } list_t;  // as in tern/rt.c

// ---- hashing (fixed constants: deterministic across runs)

static inline uint64_t mix64(uint64_t x) {  // splitmix64 finalizer
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

int64_t rt_hash_word(int64_t v) { return (int64_t)mix64((uint64_t)v); }
int64_t rt_eq_word(int64_t a, int64_t b) { return a == b ? 1 : -1; }

int64_t rt_hash_str(int64_t v) {  // FNV-1a over the bytes, then mixed
    uint64_t h = 0xcbf29ce484222325ULL;
    for (const unsigned char *p = (const unsigned char *)v; *p; p++) h = (h ^ *p) * 0x100000001b3ULL;
    return (int64_t)mix64(h);
}
int64_t rt_eq_str(int64_t a, int64_t b) { return strcmp((const char *)a, (const char *)b) == 0 ? 1 : -1; }

int64_t rt_hash_mix(int64_t h, int64_t x) {  // combine a running hash with a field's hash
    return (int64_t)mix64((uint64_t)h * 31 + (uint64_t)x);
}

// ---- the table

map_t *rt_map_new(hash_fn hash, eq_fn eq) {
    map_t *m = rt_alloc(sizeof *m);
    m->hash = hash;
    m->eq = eq;
    m->mask = -1;
    return m;
}

static void rebuild(map_t *m, int64_t need) {
    int64_t cap = 8;
    while (cap < need * 2) cap *= 2;
    int64_t slots = cap * 2;
    if (cap > ((int64_t)1 << 30)) rt_error("map too large");
    entry_t *e = rt_alloc((size_t)cap * sizeof *e);
    int32_t *index = rt_alloc_atomic_zeroed((size_t)slots * sizeof *index);
    int64_t n = 0;
    for (int64_t i = 0; i < m->used; i++) {
        if (!m->entries[i].live) continue;
        e[n] = m->entries[i];
        uint64_t s = e[n].hash & (uint64_t)(slots - 1);
        while (index[s]) s = (s + 1) & (uint64_t)(slots - 1);
        index[s] = (int32_t)(n + 1);
        n++;
    }
    m->entries = e;
    m->index = index;
    m->cap = cap;
    m->mask = slots - 1;
    m->used = m->len = n;
}

// The entry number of key k (hash h), or -1.
static int64_t lookup(const map_t *m, int64_t k, uint64_t h) {
    if (m->mask < 0) return -1;
    for (uint64_t s = h & (uint64_t)m->mask;; s = (s + 1) & (uint64_t)m->mask) {
        int32_t x = m->index[s];
        if (x == 0) return -1;
        if (x > 0) {
            const entry_t *e = &m->entries[x - 1];
            if (e->hash == h && m->eq(e->key, k) == 1) return x - 1;
        }
    }
}

void rt_map_set(map_t *m, int64_t k, int64_t v) {
    uint64_t h = (uint64_t)m->hash(k);
    int64_t i = lookup(m, k, h);
    if (i >= 0) {
        m->entries[i].val = v;
        return;
    }
    if (m->used == m->cap) rebuild(m, m->len + 1);
    uint64_t s = h & (uint64_t)m->mask;
    while (m->index[s] > 0) s = (s + 1) & (uint64_t)m->mask;  // first empty or tombstone slot
    i = m->used++;
    m->entries[i] = (entry_t){k, v, h, 1};
    m->index[s] = (int32_t)(i + 1);
    m->len++;
}

int64_t rt_map_has(const map_t *m, int64_t k) { return lookup(m, k, (uint64_t)m->hash(k)) >= 0 ? 1 : -1; }

int64_t rt_map_get_or(const map_t *m, int64_t k, int64_t dflt) {
    int64_t i = lookup(m, k, (uint64_t)m->hash(k));
    return i >= 0 ? m->entries[i].val : dflt;
}

// Some(value) (a new {tag 0, value} object), or none (the static None) if k is absent.
int64_t rt_map_get(const map_t *m, int64_t k, int64_t none) {
    int64_t i = lookup(m, k, (uint64_t)m->hash(k));
    if (i < 0) return none;
    int64_t v = m->entries[i].val;
    int64_t *some = rt_alloc(16);
    some[1] = v;
    return (int64_t)some;
}

int64_t rt_map_remove(map_t *m, int64_t k) {
    uint64_t h = (uint64_t)m->hash(k);
    if (m->mask < 0) return -1;
    for (uint64_t s = h & (uint64_t)m->mask;; s = (s + 1) & (uint64_t)m->mask) {
        int32_t x = m->index[s];
        if (x == 0) return -1;
        if (x > 0) {
            entry_t *e = &m->entries[x - 1];
            if (e->hash == h && m->eq(e->key, k) == 1) {
                m->index[s] = -1;
                e->live = 0;
                e->key = e->val = 0;  // drop the references
                m->len--;
                return 1;
            }
        }
    }
}

int64_t rt_map_len(const map_t *m) { return m->len; }

// what: 0 keys, 1 values, 2 (key, value) tuples
list_t *rt_map_list(const map_t *m, int64_t what) {
    list_t *l = rt_list_new();
    if (m->len) {
        l->items = rt_alloc((size_t)m->len * sizeof(int64_t));
        l->cap = m->len;
    }
    for (int64_t i = 0; i < m->used; i++) {
        const entry_t *e = &m->entries[i];
        if (!e->live) continue;
        int64_t x;
        if (what == 2) {
            int64_t *t = rt_alloc(16);
            e = &m->entries[i];
            t[0] = e->key;
            t[1] = e->val;
            x = (int64_t)t;
        } else {
            x = what ? e->val : e->key;
        }
        l->items[l->len++] = x;
    }
    return l;
}

// map_of(list of (key, value) tuples) / set_of(list of keys)
map_t *rt_map_of(const list_t *items, hash_fn hash, eq_fn eq, int64_t is_set) {
    map_t *m = rt_map_new(hash, eq);
    for (int64_t i = 0; i < items->len; i++) {
        if (is_set) {
            rt_map_set(m, items->items[i], 0);
        } else {
            const int64_t *t = (const int64_t *)items->items[i];
            rt_map_set(m, t[0], t[1]);
        }
    }
    return m;
}

// A copy for a task boundary (tern/rt_conc.c): keys are immutable (hashable types only); each value
// is copied with copy_val(value, val) (the value type's copy descriptor) when val is not NULL.
map_t *rt_map_copy(const map_t *m, int64_t (*copy_val)(int64_t, const int64_t *), const int64_t *val) {
    map_t *c = rt_map_new(m->hash, m->eq);
    if (m->len) {
        rebuild(c, m->len);
        for (int64_t i = 0; i < m->used; i++)
            if (m->entries[i].live) {
                int64_t v = val ? copy_val(m->entries[i].val, val) : m->entries[i].val;
                rt_map_set(c, m->entries[i].key, v);
            }
    }
    return c;
}
