// sm_ref.c - abstract functional reference for StorageManagerCL
// at the M3 schema configuration: depth 4, one thread, FTQ mode
// (cfg_support_squash_at_idx=False), peek port off, int payloads.
//
// This is an ABSTRACT model (M3-3 ruling (a)): per-thread contents
// as a plain order array, free slots as a plain order array. It
// shares no mechanics with the CL model's linked lists and pending
// buffers; it encodes only the observable semantics pinned from
// the spec and the model (EQUIV_PLAN.md section 7):
//
//   - reset free order is 0,1,2,3; alloc takes the head of the
//     free order and appends at the queue tail.
//   - pop_front / release_head free the queue head and return its
//     slot to the FRONT of the free order; the slot's data is
//     freshened (0 in the int configuration).
//   - clear / reset walk the queue head-to-tail returning each
//     slot to the FRONT of the free order, so the freed chain
//     lands reversed ahead of the previous free order; all freed
//     data slots are freshened.
//   - write_entry overwrites any slot's data.
//   - an op whose rdy is low (alloc with no free slot) is a no-op.
// All locals are int64_t (no plain int anywhere) so the compiled
// reference stays inside the encoder's i64-only subset.
//
// State is a flat vector owned by the caller (so the SMT encoder
// can carry it across steps):
//   st[0..3]   data per slot
//   st[4..7]   queue: slot indices in program order
//   st[8]      queue length
//   st[9..12]  free order: slot indices, st[9] allocated next
//   st[13]     free count
//
// One call = one cycle. obs receives 17 values:
//   [0] call return (alloc: the index; anything else: 0)
//   [1] get_oldest present, [2] get_oldest value
//   [3..6]  get_by_index(0..3) data
//   [7..10] next_ptr(0..3)
//   [11] head, [12] tail, [13] free_head
//   [14] count, [15] is_empty, [16] is_full
// Observations are post-tick (committed state after the cycle).
//
// STYLE NOTE (encoder-driven, deliberate): the step works on
// named scalars loaded from the state vector, not on the array,
// and every state-dependent choice is a conditional move, not a
// branch. A data-dependent branch in the compiled IR costs the
// SMT encoder a solver-backed pruning check; the natural
// array-and-loops form needed ~500 such checks per step (the
// profiled hotspot of the M3 proofs). The only branches left are
// the op dispatch and the two rdy guards, both decided by the
// caller's concrete op / the differential corpus' concrete
// counts in most uses. Semantics are unchanged - the
// differential gate (test_sm_ref.py) re-validates this file
// against the PyMTL3 simulator after any edit.

#include <stdint.h>

#define SM_DEPTH 4

enum {
    SM_IDLE = 0, SM_ALLOC = 1, SM_POP = 2, SM_RELEASE = 3,
    SM_WRITE = 4, SM_CLEAR = 5, SM_RESET = 6
};

void sm_ref_init(int64_t *st) {
    for (int64_t i = 0; i < SM_DEPTH; i++) {
        st[i] = 0;                 // data
        st[4 + i] = 0;             // queue (unused slots)
        st[9 + i] = i;             // free order 0,1,2,3
    }
    st[8] = 0;                     // queue length
    st[13] = SM_DEPTH;             // free count
}

// Successor of slot s in an order (a0,a1,a2,a3) of length len:
// a[k+1] when a[k] == s and position k+1 exists, else -1. A slot
// occurs at most once in an order, so at most one rule takes.
static int64_t succ4(int64_t s, int64_t a0, int64_t a1, int64_t a2,
                     int64_t a3, int64_t len) {
    int64_t nxt = -1;
    int64_t take;
    take = (int64_t)(len > 1) & (int64_t)(a0 == s);
    nxt = take ? a1 : nxt;
    take = (int64_t)(len > 2) & (int64_t)(a1 == s);
    nxt = take ? a2 : nxt;
    take = (int64_t)(len > 3) & (int64_t)(a2 == s);
    nxt = take ? a3 : nxt;
    return nxt;
}

void sm_ref_step(int64_t *st, int64_t op, int64_t arg_data,
                 int64_t arg_idx, int64_t *obs) {
    int64_t d0 = st[0], d1 = st[1], d2 = st[2], d3 = st[3];
    int64_t q0 = st[4], q1 = st[5], q2 = st[6], q3 = st[7];
    int64_t qlen = st[8];
    int64_t f0 = st[9], f1 = st[10], f2 = st[11], f3 = st[12];
    int64_t flen = st[13];
    int64_t ret = 0;

    if (op == SM_ALLOC) {
        if (flen > 0) {
            int64_t idx = f0;
            // pop the free head
            f0 = (flen > 1) ? f1 : f0;
            f1 = (flen > 2) ? f2 : f1;
            f2 = (flen > 3) ? f3 : f2;
            flen -= 1;
            // append at the queue tail
            q0 = (qlen == 0) ? idx : q0;
            q1 = (qlen == 1) ? idx : q1;
            q2 = (qlen == 2) ? idx : q2;
            q3 = (qlen == 3) ? idx : q3;
            qlen += 1;
            // the allocated slot's data is the alloc's data
            d0 = (idx == 0) ? arg_data : d0;
            d1 = (idx == 1) ? arg_data : d1;
            d2 = (idx == 2) ? arg_data : d2;
            d3 = (idx == 3) ? arg_data : d3;
            ret = idx;
        }
    } else if (op == SM_POP || op == SM_RELEASE) {
        if (qlen > 0) {
            int64_t idx = q0;
            // pop the queue head
            q0 = (qlen > 1) ? q1 : q0;
            q1 = (qlen > 2) ? q2 : q1;
            q2 = (qlen > 3) ? q3 : q2;
            qlen -= 1;
            // return the slot to the FRONT of the free order
            f3 = (flen >= 3) ? f2 : f3;
            f2 = (flen >= 2) ? f1 : f2;
            f1 = (flen >= 1) ? f0 : f1;
            f0 = idx;
            flen += 1;
            // freshen the freed slot's data
            d0 = (idx == 0) ? 0 : d0;
            d1 = (idx == 1) ? 0 : d1;
            d2 = (idx == 2) ? 0 : d2;
            d3 = (idx == 3) ? 0 : d3;
        }
    } else if (op == SM_WRITE) {
        d0 = (arg_idx == 0) ? arg_data : d0;
        d1 = (arg_idx == 1) ? arg_data : d1;
        d2 = (arg_idx == 2) ? arg_data : d2;
        d3 = (arg_idx == 3) ? arg_data : d3;
    } else if (op == SM_CLEAR || op == SM_RESET) {
        // free the whole queue, head first, each slot to the
        // free front (so the chain lands reversed). Fixed four
        // iterations; each is gated on the queue still being
        // non-empty at that point, as conditional moves only.
        for (int64_t n = 0; n < SM_DEPTH; n++) {
            int64_t live = (qlen > 0);
            int64_t idx = q0;
            // pop transition (ungated values)
            int64_t nq0 = (qlen > 1) ? q1 : q0;
            int64_t nq1 = (qlen > 2) ? q2 : q1;
            int64_t nq2 = (qlen > 3) ? q3 : q2;
            // free-front transition (ungated values)
            int64_t nf3 = (flen >= 3) ? f2 : f3;
            int64_t nf2 = (flen >= 2) ? f1 : f2;
            int64_t nf1 = (flen >= 1) ? f0 : f1;
            // apply, gated on live
            q0 = live ? nq0 : q0;
            q1 = live ? nq1 : q1;
            q2 = live ? nq2 : q2;
            qlen = live ? qlen - 1 : qlen;
            f3 = live ? nf3 : f3;
            f2 = live ? nf2 : f2;
            f1 = live ? nf1 : f1;
            f0 = live ? idx : f0;
            flen = live ? flen + 1 : flen;
            d0 = (live & (idx == 0)) ? 0 : d0;
            d1 = (live & (idx == 1)) ? 0 : d1;
            d2 = (live & (idx == 2)) ? 0 : d2;
            d3 = (live & (idx == 3)) ? 0 : d3;
        }
    }

    st[0] = d0; st[1] = d1; st[2] = d2; st[3] = d3;
    st[4] = q0; st[5] = q1; st[6] = q2; st[7] = q3;
    st[8] = qlen;
    st[9] = f0; st[10] = f1; st[11] = f2; st[12] = f3;
    st[13] = flen;

    int64_t oldest = (q0 == 0) ? d0 : (q0 == 1) ? d1
                   : (q0 == 2) ? d2 : d3;
    int64_t tail = (qlen == 1) ? q0 : (qlen == 2) ? q1
                 : (qlen == 3) ? q2 : q3;
    int64_t nq, nf;
    obs[0] = ret;
    obs[1] = (qlen > 0) ? 1 : 0;
    obs[2] = (qlen > 0) ? oldest : 0;
    obs[3] = d0; obs[4] = d1; obs[5] = d2; obs[6] = d3;
    nq = succ4(0, q0, q1, q2, q3, qlen);
    nf = succ4(0, f0, f1, f2, f3, flen);
    obs[7] = (nq != -1) ? nq : nf;
    nq = succ4(1, q0, q1, q2, q3, qlen);
    nf = succ4(1, f0, f1, f2, f3, flen);
    obs[8] = (nq != -1) ? nq : nf;
    nq = succ4(2, q0, q1, q2, q3, qlen);
    nf = succ4(2, f0, f1, f2, f3, flen);
    obs[9] = (nq != -1) ? nq : nf;
    nq = succ4(3, q0, q1, q2, q3, qlen);
    nf = succ4(3, f0, f1, f2, f3, flen);
    obs[10] = (nq != -1) ? nq : nf;
    obs[11] = (qlen > 0) ? q0 : -1;
    obs[12] = (qlen > 0) ? tail : -1;
    obs[13] = (flen > 0) ? f0 : -1;
    obs[14] = qlen;
    obs[15] = (qlen == 0) ? 1 : 0;
    obs[16] = (flen == 0) ? 1 : 0;
}
