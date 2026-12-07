// ftq_ref.c - abstract functional reference for FTQCL
// (cfg_ftq_entries=4, cfg_max_threads=1), written from the
// semantics pinned in ftq_semantics.md (Part 2 step 1), in
// the restricted C subset of c_encode.py: caller-owned flat
// state vector, one step call per cycle, flat arrays, every
// loop counter/local int64_t, no hidden globals.
//
// The abstraction (M3-3(a) shape): the SM's slot allocation
// order is NOT observable at FTQ's interface, so the queue is
// a plain order array of entries; the two measured latency
// domains are modeled directly -- the SM-domain queue and
// peek cursor apply the current cycle's ops, the FTQ-domain
// count/status/flush record apply LAST cycle's ops from a
// one-deep delay line (pend), which is exactly the model's
// _next_* -> _state_* commit structure.
//
// State layout (int64_t st[64]):
//   st[0..47]   queue entries in order, 12 slots each:
//               [tid, start_pc, end_pc, pred_target,
//                is_branch, term_kind, term_slot, bb_val,
//                bb_present, valid, window_base, slots_valid]
//   st[48]      qlen            (SM domain)
//   st[49]      cursor pos      (valid when mode == SEATED)
//   st[50]      cursor mode: 0 UNSEATED, 1 SEATED, 2 PARKED
//   st[51]      ftq count       (FTQ domain)
//   st[52]      ftq status: 0 INVALID, 1 VALID
//   st[53]      sq_flush bits   (FTQ domain)
//   st[54]      sq_flush seq    (FTQ domain)
//   st[55]      pend squash     (delay line: last cycle's ops)
//   st[56]      pend reset
//   st[57]      pend pop (as issued; control handled first)
//   st[58]      pend insert took (gate + capacity, at issue)
//   st[59]      pend bac took
//   st[60]      pend invalidate-applies (resolved last cycle)
//   st[61]      flush pend valid
//   st[62]      flush pend bits
//   st[63]      flush pend seq
//   st[64]      invalidate flag: the model's _pending_invalidate
//               is consumed ONLY by an apply pass with no
//               same-cycle squash/reset for the tid -- a
//               blocked invalidate is DEFERRED, not dropped,
//               and lands in the first quiet pass after it.
//
// Step inputs: ins / bac are 11-slot request vectors in the
// entry layout minus `valid`:
//   [tid, start_pc, end_pc, pred_target, is_branch,
//    term_kind, term_slot, bb_val, bb_present, window_base,
//    slots_valid]
// flags bits: 1 ins present, 2 bac present, 4 pop, 8 squash,
//   16 reset, 32 invalidate, 64 peek_advance, 128 peek_reset.
// probe_pc: the bb_idx_covering_pc probe for this cycle.
//
// Proof-config constraint: bb_idx < 64 (the flush record is
// a 64-bit mask here; the model's mask is an unbounded int
// over an 8-bit row index -- rows >= 64 are out of scope).
//
// Observations (int64_t obs[19]):
//   [0] size            [1] is_empty     [2] is_full
//   [3] is_ready        [4] is_head_ready
//   [5] num_free_entries
//   [6] sq_flush bits   [7] sq_flush seq
//   [8] bb_idx_covering_pc(probe): bb value, or -1 when no
//       entry covers or the covering entry's bb is absent
//   [9] peek valid
//   [10..18] peek entry as FTQHeadEntry leaves:
//       [bb_val (-1 if absent), start_pc, end_pc,
//        pred_target, is_branch, term_kind, term_slot,
//        window_base, slots_valid]; zero when peek invalid.

#include <stdint.h>

#define DEPTH 4
#define LEAF 12
#define REQ 11

void ftq_ref_init(int64_t *st) {
    for (int64_t i = 0; i < 65; i++) st[i] = 0;
    st[52] = 1;  // status VALID
}

static void append_entry(int64_t *st, const int64_t *req) {
    int64_t qlen = st[48];
    int64_t base = qlen * LEAF;
    st[base + 0] = req[0];
    st[base + 1] = req[1];
    st[base + 2] = req[2];
    st[base + 3] = req[3];
    st[base + 4] = req[4];
    st[base + 5] = req[5];
    st[base + 6] = req[6];
    st[base + 7] = req[7];
    st[base + 8] = req[8];
    st[base + 9] = 1;  // valid
    st[base + 10] = req[9];
    st[base + 11] = req[10];
    if (st[50] == 2) {  // PARKED: append re-seats on the entry
        st[50] = 1;
        st[49] = qlen;
    }
    st[48] = qlen + 1;
}

void ftq_ref_step(int64_t *st, const int64_t *ins,
                  const int64_t *bac, int64_t flags,
                  int64_t probe_pc, int64_t *obs) {
    int64_t f_ins = flags & 1;
    int64_t f_bac = (flags >> 1) & 1;
    int64_t f_pop = (flags >> 2) & 1;
    int64_t f_squash = (flags >> 3) & 1;
    int64_t f_reset = (flags >> 4) & 1;
    int64_t f_inv = (flags >> 5) & 1;
    int64_t f_adv = (flags >> 6) & 1;
    int64_t f_preset = (flags >> 7) & 1;
    int64_t ctrl = (f_squash | f_reset) & 1;

    // -- Phase 1: commit the captured flush record ----------
    if (st[61]) {
        st[53] = st[62];
        st[54] = st[63];
        st[61] = 0;
    }

    // -- Phase 2: FTQ-domain apply of last cycle's ops ------
    if (st[55] | st[56]) {
        st[51] = 0;
        st[52] = 1;
    } else {
        if (st[57]) st[51] -= 1;
        if (st[58]) st[51] += 1;
        if (st[59]) st[51] += 1;
        if (st[60]) st[52] = 0;
    }

    // -- Phase 3: capture this cycle's flush record ---------
    // (walks the incoming SM-domain queue, before any of
    // this cycle's SM effects; surfaces via phase 1 of the
    // next step)
    if (f_squash) {
        int64_t bits = 0;
        for (int64_t i = 0; i < st[48]; i++) {
            if (st[i * LEAF + 8])
                bits |= (int64_t)1 << st[i * LEAF + 7];
        }
        st[61] = 1;
        st[62] = bits;
        st[63] = st[54] + 1;
    }

    // -- Phase 4: insert gates, evaluated at issue time -----
    // status is the post-phase-2 (committed) status; capacity
    // is the incoming SM queue (a same-cycle pop frees
    // nothing: push precedes pop in the SM).
    int64_t ins_took = f_ins & (ctrl ^ 1) & st[52]
                       & (st[48] < DEPTH);
    // (bac's capacity is behind the plain insert's append:
    // the SM processes buffered push_backs in order. The two
    // ports are mutually exclusive per cycle by their rdy, so
    // this only matters out-of-discipline.)
    int64_t bac_took = f_bac & (ctrl ^ 1) & st[52]
                       & (st[48] + ins_took < DEPTH);

    // -- Phase 5: SM-domain apply, SM step order ------------
    // 5a appends (plain insert, then bac)
    if (ins_took) append_entry(st, ins);
    if (bac_took) append_entry(st, bac);
    // 5b pop_front (forwarded iff not suppressed by control)
    int64_t suppress_adv = 0;
    if (f_pop & (ctrl ^ 1) & (st[48] > 0)) {
        if (st[50] == 1) {
            if (st[49] == 0) {
                suppress_adv = 1;  // cursor re-seated on head
            } else {
                st[49] -= 1;
            }
        }
        if (st[48] == 1 && st[50] == 1) {
            // the pop emptied the queue and the cursor named
            // the popped entry: its reseat target is the new
            // head, INVALID, so it becomes never-seated
            // (SM Step 5 seats it on _next_head verbatim);
            // the advance stays suppressed. An unseated or
            // parked cursor is untouched by the pop.
            st[50] = 0;
        }
        for (int64_t i = 0; i + 1 < st[48]; i++) {
            for (int64_t k = 0; k < LEAF; k++)
                st[i * LEAF + k] = st[(i + 1) * LEAF + k];
        }
        st[48] -= 1;
    }
    // 5c peek_advance
    if (f_adv & (suppress_adv ^ 1)) {
        if (st[50] == 2) {
            // parked: no-op
        } else if (st[50] == 0) {
            if (st[48] >= 2) {
                st[50] = 1;
                st[49] = 1;
            } else {
                st[50] = 2;  // seat past head does not exist
            }
        } else {
            if (st[49] == st[48] - 1) {
                st[50] = 2;  // was the tail
            } else {
                st[49] += 1;
            }
        }
    }
    // 5d peek_reset
    if (f_preset) {
        if (st[48] > 0) {
            st[50] = 1;
            st[49] = 0;
        } else {
            st[50] = 0;
        }
    }
    // 5e clear (squash / reset): queue destroyed, cursor
    // never-seated (the FTQ's own peek_reset in the same pass
    // is overwritten by the clear, SM Step 6 after 5c)
    if (ctrl) {
        st[48] = 0;
        st[50] = 0;
    }

    // -- Phase 6: delay line for the next step --------------
    st[55] = f_squash;
    st[56] = f_reset;
    st[57] = f_pop;
    st[58] = ins_took;
    st[59] = bac_took;
    // invalidate resolves against THIS cycle's control: it
    // applies (into the delay line) only in a quiet pass,
    // and the flag itself persists while blocked.
    int64_t inv_in = st[64] | f_inv;
    st[60] = inv_in & (ctrl ^ 1);
    st[64] = inv_in & ctrl;

    // -- Observations ---------------------------------------
    obs[0] = st[51];
    obs[1] = st[51] == 0;
    obs[2] = st[51] >= DEPTH;
    obs[3] = st[52] == 1;
    obs[4] = (st[52] == 1) & (st[51] > 0);
    obs[5] = DEPTH - st[51];
    obs[6] = st[53];
    obs[7] = st[54];
    obs[8] = -1;
    for (int64_t i = 0; i < st[48]; i++) {
        if (st[i * LEAF + 1] <= probe_pc
            && probe_pc < st[i * LEAF + 2]) {
            if (st[i * LEAF + 8]) obs[8] = st[i * LEAF + 7];
            break;
        }
    }
    int64_t pvalid = 0;
    int64_t pbase = 0;
    if (st[50] == 1) {
        pvalid = 1;
        pbase = st[49] * LEAF;
    } else if (st[50] == 0 && st[48] > 0) {
        pvalid = 1;
        pbase = 0;
    }
    obs[9] = pvalid;
    if (pvalid) {
        obs[10] = st[pbase + 8] ? st[pbase + 7] : -1;
        obs[11] = st[pbase + 1];
        obs[12] = st[pbase + 2];
        obs[13] = st[pbase + 3];
        obs[14] = st[pbase + 4];
        obs[15] = st[pbase + 5];
        obs[16] = st[pbase + 6];
        obs[17] = st[pbase + 10];
        obs[18] = st[pbase + 11];
    } else {
        for (int64_t i = 10; i < 19; i++) obs[i] = 0;
    }
}
