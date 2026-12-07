/* mul_ref.c - C functional reference for the M2 pair
 * (EQUIV_PLAN.md): the untimed transaction semantics of SeqMulCL.
 *
 * One transaction: the exact product of two nbits operands,
 * truncated to 2*nbits bits (the model's accumulator width). The
 * model's handshake and data-dependent latency are timing, not
 * transaction semantics, so they do not appear here; the checker
 * proves the model's done-with-result outputs equal this function
 * within the schema's N cycles.
 *
 * Written in the restricted dialect of EQUIV_PLAN section 4 on
 * purpose: fixed-width integers, no heap, no unbounded loops, so
 * the -O1 LLVM IR stays inside the encoder's subset.
 */
#include <stdint.h>

typedef struct {
    uint64_t mask;
    uint64_t mask2n;
} MulRef;

static uint64_t mul_mask(uint64_t nbits) {
    if (nbits >= 64) {
        return ~0ULL;
    }
    return (1ULL << nbits) - 1;
}

static uint64_t mul_mask2n(uint64_t nbits) {
    if (nbits >= 32) {
        return ~0ULL;
    }
    return (1ULL << (2 * nbits)) - 1;
}

static void mul_init(MulRef *r, uint64_t nbits) {
    r->mask = mul_mask(nbits);
    r->mask2n = mul_mask2n(nbits);
}

/* Schema entry point: one multiply transaction into a fresh unit.
 * The inputs are masked to nbits first, exactly as the model's
 * push method masks them - so the equivalence is stated over the
 * full 64-bit input words, not a pre-restricted domain.
 * Returns 0 (kept symmetric with the accumulator reference). */
uint64_t mul_txn(uint64_t a, uint64_t b, uint64_t nbits,
                 uint64_t *out_product) {
    MulRef r;
    mul_init(&r, nbits);
    *out_product = ((a & r.mask) * (b & r.mask)) & r.mask2n;
    return 0;
}
