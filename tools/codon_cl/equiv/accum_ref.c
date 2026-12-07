// accum_ref.c - C functional reference for the PulseAccumEqCL pair
// (EQUIV_PLAN.md M1). Untimed semantics: one transaction is one push
// into a freshly reset accumulator; the result is (total, count)
// after that push. This matches the CL model, where the push commits
// two ticks after acceptance and the result output interface then
// delivers (state_total, state_count).
//
// Written in the restricted C dialect of EQUIV_PLAN section 4:
// fixed-width unsigned integers, no heap, no pointer arithmetic
// (state is a single struct passed by pointer), static loop bounds
// only (here: none).

#include <stdint.h>

typedef struct {
    uint64_t total;
    uint64_t count;
    uint64_t mask;
} AccumRef;

static uint64_t accum_mask(uint64_t nbits) {
    return (nbits >= 64) ? UINT64_MAX : ((UINT64_C(1) << nbits) - 1);
}

static void accum_init(AccumRef *a, uint64_t nbits) {
    a->total = 0;
    a->count = 0;
    a->mask = accum_mask(nbits);
}

static uint64_t accum_push(AccumRef *a, uint64_t val) {
    a->total = (a->total + (val & a->mask)) & a->mask;
    a->count += 1;
    return 1;
}

// Transaction entry named by the pair schema: run one push of val
// into a fresh accumulator configured for nbits; results are
// returned through out_total / out_count.
uint64_t accum_txn(uint64_t val, uint64_t nbits,
                   uint64_t *out_total, uint64_t *out_count) {
    AccumRef a;
    accum_init(&a, nbits);
    accum_push(&a, val);
    *out_total = a.total;
    *out_count = a.count;
    return 1;
}
