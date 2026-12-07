# ftq_invariant.py - the coupling invariant between FTQCL
# (TIR fields, entries=4, threads=1) and its abstract
# reference (the 65-slot state of ftq_ref.c), for the
# inductive proof (Stage A+B ruled 2026-12-03; the step
# checker is ftq_check_ind.py).
#
# BOUNDARY SEMANTICS (from ftq_semantics.md, and the SM
# boundary rule): at a cycle boundary the model's live
# state is the _next_* field set; _state_* lags one tick.
# For FTQ the lag is observable state, not dead state -
# the FTQ-domain views (size, status, flush record) read
# _state_ftq_* directly - so the ftq_lag clause pins both
# the _state_* values (they equal the reference's delayed
# FTQ-domain values) and the _next_* values (they equal
# the reference's delay line applied to those). The SM
# inside FTQ is prefixed sm.: its live state is
# sm._next_*, and observable entry data is
# sm._state_data overridden by sm._next_data_upd_*,
# newest-first, exactly as in sm_invariant.py.
#
# Clause groups:
#   queue_chain  the chain from sm._next_head via
#                sm._next_nxt_ptr enumerates the queue in
#                order (position p's slot is chain[p]);
#                sm._next_count == qlen; head/tail INVALID
#                iff empty; the last link is INVALID. The
#                free chain from sm._next_free_head
#                enumerates the remaining slots, last
#                link INVALID.
#   counts       qlen in [0, 4]; the queue and free
#                positions hold distinct slots in [0, 4)
#                (partition: every slot in exactly one
#                order).
#   payload      the observable entry of the slot at
#                queue position p (update list over
#                sm._state_data) is present and its 11
#                FTQEntry leaves equal the reference
#                entry's 12 slots (bb present/value split;
#                valid set). The observable entry of a
#                free slot is the fresh entry.
#   upd          the data-update list is well-formed:
#                count within capacity (9); entries below
#                the count carry an in-range index (the
#                index list is plain ints with a -1
#                sentinel; the value list is Optional)
#                and a present value.
#   pending      every pending buffer is empty at the
#                boundary: FTQ insert/bac/pop slots
#                absent, squash/reset flags clear, every
#                sm._pending_*_count == 0. (The
#                invalidate flag is NOT here - it persists
#                across boundaries; see inv_flag.)
#   ftq_lag      _state_ftq_count/_status and the visible
#                flush record equal ref st[51..54]; the
#                _next_ values equal the reference delay
#                line (st[55..61]) applied to them; the
#                delay-line slots are 0/1 and the status
#                slot is 0/1.
#   cursor       the SM peek cursor equals the reference
#                cursor (st[50] mode, st[49] position):
#                PARKED = parked flag set and peek head
#                INVALID; UNSEATED = neither; SEATED =
#                peek head is the queue slot at position
#                st[49].
#   inv_flag     _pending_invalidate[0] equals ref
#                st[64]: an invalidate blocked by a
#                same-cycle squash/reset is deferred, not
#                dropped, and the flag is the boundary
#                state that carries it.
#
# test_ftq_inv.py validates every clause group against
# reachable states before any proof relies on it.

import z3

import tir

DEPTH = 4
NUPD = 9

# FTQEntry leaf order (ir.records['FTQEntry']):
#   0 tid, 1 start_pc, 2 end_pc, 3 pred_target, 4 is_branch,
#   5 term_kind, 6 term_slot, 7 bb_idx (Opt), 8 valid,
#   9 window_base, 10 slots_valid
# Reference entry slots (ftq_ref.c, 12 per entry):
#   0 tid, 1 start, 2 end, 3 pred, 4 is_branch, 5 term_kind,
#   6 term_slot, 7 bb_val, 8 bb_present, 9 valid,
#   10 window_base, 11 slots_valid
_NUM_LEAVES = [(0, 0), (1, 1), (2, 2), (3, 3), (5, 5),
               (6, 6), (9, 10), (10, 11)]
_BOOL_LEAVES = [(4, 4), (8, 9)]


def _num(v):
    if isinstance(v, bool):
        return z3.BitVecVal(1 if v else 0, 64)
    if isinstance(v, int):
        return z3.BitVecVal(v, 64)
    return v


def _truth(v):
    if isinstance(v, bool):
        return z3.BoolVal(v)
    if z3.is_bool(v):
        return v
    return v != 0


def _mux(vals, idx):
    idx = _num(idx)
    out = _num(vals[DEPTH - 1])
    for i in range(DEPTH - 2, -1, -1):
        out = z3.If(idx == i, _num(vals[i]), out)
    return out


def _chain(head, nxt):
    c = [_num(head)]
    for _ in range(DEPTH - 1):
        c.append(_mux(nxt, c[-1]))
    return c, _mux(nxt, c[-1])


def _chains(f):
    nxt = f['sm._next_nxt_ptr']
    qc, qpast = _chain(f['sm._next_head'][0], nxt)
    fc, fpast = _chain(f['sm._next_free_head'], nxt)
    return qc, qpast, fc, fpast


def queue_chain(f, r):
    qlen = _num(r[48])
    qc, qpast, fc, fpast = _chains(f)
    head = _num(f['sm._next_head'][0])
    tail = _num(f['sm._next_tail'][0])
    flen = DEPTH - qlen
    out = [_num(f['sm._next_count'][0]) == qlen,
           z3.Implies(qlen == 0, head == -1),
           z3.Implies(qlen == 0, tail == -1),
           z3.Implies(flen == 0, _num(f['sm._next_free_head']) == -1)]
    for k in range(DEPTH):
        out.append(z3.Implies(qlen == k + 1, _mux(
            f['sm._next_nxt_ptr'], qc[k]) == -1))
        out.append(z3.Implies(qlen == k + 1, tail == qc[k]))
        out.append(z3.Implies(flen == k + 1, _mux(
            f['sm._next_nxt_ptr'], fc[k]) == -1))
    out.append(z3.Implies(qlen == DEPTH, qpast == -1))
    out.append(z3.Implies(flen == DEPTH, fpast == -1))
    return z3.And(*out)


def counts(f, r):
    qlen = _num(r[48])
    qc, _, fc, _ = _chains(f)
    out = [qlen >= 0, qlen <= DEPTH]
    for k in range(DEPTH):
        out.append(z3.Implies(qlen > k,
                              z3.And(qc[k] >= 0, qc[k] < DEPTH)))
        out.append(z3.Implies(DEPTH - qlen > k,
                              z3.And(fc[k] >= 0, fc[k] < DEPTH)))
        for j in range(k + 1, DEPTH):
            out.append(z3.Implies(
                z3.And(qlen > k, qlen > j), qc[k] != qc[j]))
            out.append(z3.Implies(
                z3.And(DEPTH - qlen > k, DEPTH - qlen > j),
                fc[k] != fc[j]))
        for j in range(DEPTH):
            out.append(z3.Implies(
                z3.And(qlen > k, DEPTH - qlen > j),
                qc[k] != fc[j]))
    return z3.And(*out)


_FRESH = [0, 0, 0, 0, False, 0, -1, None, False, 0, 0]


def _leaf(entry, j):
    """Leaf j of an entry value; a non-record payload (the
    absent-Optional placeholder 0) yields the fresh leaf -
    such payloads are only read under a present guard."""
    if isinstance(entry, tuple):
        return entry[j]
    if j == 7:
        return tir.OptVal(False, 0)
    return _FRESH[j]


def _bb(leaf):
    """Normalize a bb_idx leaf to (present, value) exprs.
    The leaf arrives as an OptVal in symbolic fields, and
    as a plain int (present) or None (absent) in concrete
    TIR fields - the concrete executor packs record leaves
    verbatim from the request tuple."""
    if hasattr(leaf, 'present'):
        return _truth(leaf.present), _num(leaf.value)
    if leaf is None:
        return z3.BoolVal(False), z3.BitVecVal(0, 64)
    return z3.BoolVal(True), _num(leaf)


def _merge_leaf(j, hit, new, old):
    """Select between two versions of leaf j under hit,
    sort-aware: bb_idx is an Optional, is_branch/valid are
    bools, the rest are 64-bit numbers."""
    if j == 7:
        np_, nv = _bb(new)
        op, ov = _bb(old)
        return tir.OptVal(z3.If(hit, np_, op),
                          z3.If(hit, nv, ov))
    if j in (4, 8):
        return z3.If(hit, _truth(new), _truth(old))
    return z3.If(hit, _num(new), _num(old))


def _obs_entry(f, i):
    """Observable (present, leaves) of data slot i: the
    update list searched newest-first over
    sm._state_data[i] (fold ascending, as sm_invariant)."""
    cnt = _num(f['sm._next_data_upd_count'])
    sd = f['sm._state_data'][i]
    present = _truth(sd.present)
    leaves = [_leaf(sd.value, j) for j in range(11)]
    for k in range(NUPD):
        # upd_idx is a plain int list in the current
        # artifact (the model declares [INVALID] * N, a
        # -1 sentinel): a hit is k < cnt and idx == i.
        # Sound: a recorded index is always a real slot
        # 0..3, and the sentinel - which appears only at
        # positions >= cnt anyway - never equals one.
        idxv = f['sm._next_data_upd_idx'][k]
        valv = f['sm._next_data_upd_val'][k]
        hit = z3.And(cnt > k, _num(idxv) == i)
        present = z3.If(hit, _truth(valv.present), present)
        leaves = [_merge_leaf(j, hit, _leaf(valv.value, j),
                              leaves[j]) for j in range(11)]
    return present, leaves


def _entry_eq(leaves, present, r, base):
    out = [present]
    for lj, rj in _NUM_LEAVES:
        out.append(_num(leaves[lj]) == _num(r[base + rj]))
    for lj, rj in _BOOL_LEAVES:
        out.append(_truth(leaves[lj]) == (_num(r[base + rj]) != 0))
    bp, bv = _bb(leaves[7])
    out.append(bp == (_num(r[base + 8]) != 0))
    out.append(z3.Implies(bp, bv == _num(r[base + 7])))
    return out


def payload(f, r):
    qlen = _num(r[48])
    qc, _, fc, _ = _chains(f)
    obs = [_obs_entry(f, i) for i in range(DEPTH)]
    out = []
    for p in range(DEPTH):
        for chain, guard in ((qc, qlen > p),
                             (fc, DEPTH - qlen > p)):
            slot = chain[p]
            for i in range(DEPTH):
                present, leaves = obs[i]
                if chain is qc:
                    eq = _entry_eq(leaves, present, r, p * 12)
                else:
                    # free slot: the observable entry is the
                    # fresh entry (all-zero leaves, term_slot
                    # -1, bb absent, valid clear)
                    eq = [present]
                    for lj, _rj in _NUM_LEAVES:
                        eq.append(_num(leaves[lj])
                                  == _num(_FRESH[lj]))
                    for lj, _rj in _BOOL_LEAVES:
                        eq.append(_truth(leaves[lj])
                                  == bool(_FRESH[lj]))
                    bp, _bv2 = _bb(leaves[7])
                    eq.append(bp == False)
                out.append(z3.Implies(z3.And(guard, slot == i),
                                      z3.And(*eq)))
    # Bool slots of QUEUE entries are boolean-valued.
    # The coupling above fixes a bool slot's truth value
    # only, but ftq_ref.c copies slot 4 (is_branch) raw
    # into obs[14], so nonzero garbage there would pass
    # this clause yet read differently in the reference.
    # In every reachable state the bool slots are 0/1
    # (append_entry is the only writer of entry slots
    # and writes 0/1; reachability audit over 26,090
    # boundaries found no exception). Slots 8/9 are
    # pinned the same way for hygiene. Positions >= qlen
    # stay free: those slots are never read before an
    # append overwrites them with 0/1.
    for p in range(DEPTH):
        for rj in (4, 8, 9):
            v = _num(r[p * 12 + rj])
            out.append(z3.Implies(qlen > p,
                                  z3.Or(v == 0, v == 1)))
    return z3.And(*out)


def upd(f, r):
    cnt = _num(f['sm._next_data_upd_count'])
    out = [cnt >= 0, cnt <= NUPD]
    for k in range(NUPD):
        idxv = f['sm._next_data_upd_idx'][k]
        valv = f['sm._next_data_upd_val'][k]
        out.append(z3.Implies(
            cnt > k,
            z3.And(_num(idxv) >= 0,
                   _num(idxv) < DEPTH,
                   _truth(valv.present))))
    return z3.And(*out)


def pending(f, r):
    out = [_truth(f['_pending_insert'].present) == False,
           _truth(f['_pending_bac_insert'].present) == False,
           _truth(f['_pending_pop_tid'].present) == False,
           _truth(f['_pending_squash'][0]) == False,
           _truth(f['_pending_reset_state'][0]) == False]
    for k, v in f.items():
        if k.startswith('sm._pending_') and k.endswith('_count'):
            out.append(_num(v) == 0)
    return z3.And(*out)


def ftq_lag(f, r):
    cnt = _num(r[51])
    status = _num(r[52])
    out = [_num(f['_state_ftq_count'][0]) == cnt]
    out.append(_num(f['_state_ftq_status'][0]) == status)
    out.append(_num(f['_state_sq_flush_bits'][0]) == _num(r[53]))
    out.append(_num(f['_state_sq_flush_seq'][0]) == _num(r[54]))
    for i in range(55, 62):
        out.append(z3.Or(_num(r[i]) == 0, _num(r[i]) == 1))
    out.append(z3.Or(status == 0, status == 1))
    ctrl = z3.Or(_num(r[55]) == 1, _num(r[56]) == 1)
    next_cnt = z3.If(ctrl, z3.BitVecVal(0, 64),
                     cnt - _num(r[57]) + _num(r[58]) + _num(r[59]))
    out.append(_num(f['_next_ftq_count'][0]) == next_cnt)
    next_status = z3.If(ctrl, z3.BitVecVal(1, 64),
                        z3.If(_num(r[60]) == 1,
                              z3.BitVecVal(0, 64), status))
    out.append(_num(f['_next_ftq_status'][0]) == next_status)
    out.append(_num(f['_next_sq_flush_bits'][0]) == z3.If(
        _num(r[61]) == 1, _num(r[62]), _num(r[53])))
    out.append(_num(f['_next_sq_flush_seq'][0]) == z3.If(
        _num(r[61]) == 1, _num(r[63]), _num(r[54])))
    return z3.And(*out)


def cursor(f, r):
    mode = _num(r[50])
    pos = _num(r[49])
    ph = _num(f['sm._next_peek_head'][0])
    parked = _truth(f['sm._next_peek_parked'][0])
    qc, _, _, _ = _chains(f)
    out = [z3.Or(mode == 0, mode == 1, mode == 2),
           z3.Implies(mode == 2, z3.And(parked, ph == -1)),
           z3.Implies(mode == 0, z3.And(parked == False, ph == -1)),
           z3.Implies(mode == 1, z3.And(
               parked == False, pos >= 0, pos < _num(r[48]),
               ph == _mux(qc, pos)))]
    return z3.And(*out)


def inv_flag(f, r):
    return z3.And(
        _truth(f['_pending_invalidate'][0]) == (_num(r[64]) != 0),
        z3.Or(_num(r[64]) == 0, _num(r[64]) == 1))


CLAUSES = {
    'queue_chain': queue_chain,
    'counts': counts,
    'payload': payload,
    'upd': upd,
    'pending': pending,
    'ftq_lag': ftq_lag,
    'cursor': cursor,
    'inv_flag': inv_flag,
}


def inv_formula(fields, ref, groups=None):
    groups = groups or list(CLAUSES)
    return z3.And(*[CLAUSES[g](fields, ref) for g in groups])
