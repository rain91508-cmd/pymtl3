# sm_invariant.py - the coupling invariant between StorageManagerCL
# (TIR fields) and its abstract reference (the 14-slot state of
# sm_ref.c) at the M3 schema configuration (depth 4, one thread),
# for the inductive proof in check_ind.py (option (a), ruled
# 2026-12-02).
#
# BOUNDARY SEMANTICS (established by executing the TIR, not
# assumed): at a cycle boundary the model's live state is the
# _next_* field set - callee reads consult _next_*, and the
# observations are computed from it. The _state_* fields lag one
# tick behind: a tick's ff phase copies _next_* into _state_*
# BEFORE _compute_next derives the new _next_* from them, so the
# boundary _state_* values are overwritten before any use and
# the invariant leaves them unconstrained. Observable data has
# no _next_data array: it is _state_data overridden by the
# same-cycle update list (_next_data_upd_*), searched
# newest-first - the data clause folds exactly that lookup.
#
# The invariant is a conjunction of named clause groups, each a
# function (fields, ref) -> z3 Bool over TIR-shaped field values
# (z3 constants, fresh variables, or merged If-chains - the same
# builder serves the reachable-state gate test_sm_inv.py, the
# base case, the step assumption, and the post-state obligation):
#
#   queue_chain  the chain from _next_head via _next_nxt_ptr
#                enumerates the reference's queue order; tail is
#                its last element; the last element's link is
#                INVALID; head/tail INVALID iff empty;
#                _next_count == qlen.
#   free_chain   the chain from _next_free_head enumerates the
#                reference's free order; last link INVALID;
#                free_head INVALID iff no free slots.
#   counts       qlen in [0, 4]; flen == 4 - qlen.
#   partition    defined queue/free positions hold distinct
#                slots in [0, 4) - with counts, every slot is in
#                exactly one order.
#   data         the observable data of every slot (update list
#                over _state_data) is present and equals the
#                reference's data for that slot.
#   pending      every pending-request count is 0 at the cycle
#                boundary (payloads are unconstrained: they are
#                read only under their counts).
#   upd          the data-update list is well-formed: its count
#                is within its capacity.
#   peek_pins    the peek port is disabled in this configuration:
#                live peek head INVALID, not parked.
#
# test_sm_inv.py validates every clause group against reachable
# states (directed + random corpus, TIR vs compiled reference in
# lockstep) before any proof relies on it.

import z3

DEPTH = 4
NUPD = 8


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


def _mux(nxt, idx):
    """Symbolic-index read of the 4-slot link tuple."""
    idx = _num(idx)
    return z3.If(idx == 0, _num(nxt[0]),
                 z3.If(idx == 1, _num(nxt[1]),
                       z3.If(idx == 2, _num(nxt[2]),
                             _num(nxt[3]))))


def _chain(head, nxt):
    """The chain values c[0..3] starting at head, plus the link
    out of c[3]. Entries past the chain's end are unconstrained
    garbage and only used under length guards."""
    c = [_num(head)]
    for _ in range(DEPTH - 1):
        c.append(_mux(nxt, c[-1]))
    return c, _mux(nxt, c[-1])


def queue_chain(f, r):
    nxt = f['_next_nxt_ptr']
    head = _num(f['_next_head'][0])
    tail = _num(f['_next_tail'][0])
    q = [_num(r[4 + i]) for i in range(DEPTH)]
    qlen = _num(r[8])
    c, past = _chain(head, nxt)
    out = [_num(f['_next_count'][0]) == qlen,
           z3.Implies(qlen == 0, head == -1),
           z3.Implies(qlen == 0, tail == -1)]
    for k in range(DEPTH):
        out.append(z3.Implies(qlen > k, c[k] == q[k]))
        out.append(z3.Implies(qlen == k + 1,
                              _mux(nxt, q[k]) == -1))
        out.append(z3.Implies(qlen == k + 1, tail == q[k]))
    out.append(z3.Implies(qlen == DEPTH, past == -1))
    return z3.And(*out)


def free_chain(f, r):
    nxt = f['_next_nxt_ptr']
    fh = _num(f['_next_free_head'])
    fr = [_num(r[9 + i]) for i in range(DEPTH)]
    flen = _num(r[13])
    c, past = _chain(fh, nxt)
    out = [z3.Implies(flen == 0, fh == -1)]
    for k in range(DEPTH):
        out.append(z3.Implies(flen > k, c[k] == fr[k]))
        out.append(z3.Implies(flen == k + 1,
                              _mux(nxt, fr[k]) == -1))
    out.append(z3.Implies(flen == DEPTH, past == -1))
    return z3.And(*out)


def counts(f, r):
    qlen = _num(r[8])
    flen = _num(r[13])
    return z3.And(qlen >= 0, qlen <= DEPTH, flen == DEPTH - qlen)


def partition(f, r):
    q = [_num(r[4 + i]) for i in range(DEPTH)]
    fr = [_num(r[9 + i]) for i in range(DEPTH)]
    qlen = _num(r[8])
    flen = _num(r[13])
    out = []
    for k in range(DEPTH):
        out.append(z3.Implies(qlen > k,
                              z3.And(q[k] >= 0, q[k] < DEPTH)))
        out.append(z3.Implies(flen > k,
                              z3.And(fr[k] >= 0, fr[k] < DEPTH)))
        for j in range(k + 1, DEPTH):
            out.append(z3.Implies(
                z3.And(qlen > k, qlen > j), q[k] != q[j]))
            out.append(z3.Implies(
                z3.And(flen > k, flen > j), fr[k] != fr[j]))
        for j in range(DEPTH):
            out.append(z3.Implies(
                z3.And(qlen > k, flen > j), q[k] != fr[j]))
    return z3.And(*out)


def _obs_data(f, i):
    """Observable (present, value) of data slot i: the update
    list searched newest-first over _state_data[i] (the model
    scans newest-first and its ff commit applies entries in
    order, last write wins - so the highest matching entry is
    the observable one; fold ascending so it lands outermost).
    Duplicate indices never occur on reachable boundaries,
    which is why the reachable-state gate cannot see the
    direction; the inductive step can, and did."""
    cnt = _num(f['_next_data_upd_count'])
    present = _truth(f['_state_data'][i].present)
    value = _num(f['_state_data'][i].value)
    for k in range(NUPD):
        hit = z3.And(cnt > k, _num(f['_next_data_upd_idx'][k]) == i)
        present = z3.If(hit, _truth(f['_next_data_upd_val'][k].present),
                        present)
        value = z3.If(hit, _num(f['_next_data_upd_val'][k].value),
                      value)
    return present, value


def data(f, r):
    out = []
    for i in range(DEPTH):
        present, value = _obs_data(f, i)
        out.append(present)
        out.append(value == _num(r[i]))
    return z3.And(*out)


def pending(f, r):
    out = []
    for k, v in f.items():
        if k.startswith('_pending_') and k.endswith('_count'):
            out.append(_num(v) == 0)
    return z3.And(*out) if out else z3.BoolVal(True)


def upd(f, r):
    cnt = _num(f['_next_data_upd_count'])
    out = [cnt >= 0, cnt <= NUPD]
    for k in range(NUPD):
        # Entries below the count are real recorded writes:
        # their indices are slot indices and their values are
        # present. (An out-of-range index is never matched by
        # the read path's scan but IS applied by the ff commit
        # as a negative-index write - a read/write asymmetry
        # that only unreachable lists can trigger.)
        out.append(z3.Implies(
            cnt > k,
            z3.And(_num(f['_next_data_upd_idx'][k]) >= 0,
                   _num(f['_next_data_upd_idx'][k]) < DEPTH,
                   _truth(f['_next_data_upd_val'][k].present))))
    return z3.And(*out)


def peek_pins(f, r):
    return z3.And(_num(f['_next_peek_head'][0]) == -1,
                  _truth(f['_next_peek_parked'][0]) == False)


CLAUSES = {
    'queue_chain': queue_chain,
    'free_chain': free_chain,
    'counts': counts,
    'partition': partition,
    'data': data,
    'pending': pending,
    'upd': upd,
    'peek_pins': peek_pins,
}


def inv_formula(fields, ref, groups=None):
    """The full invariant over the named clause groups (default:
    all of them)."""
    groups = groups or list(CLAUSES)
    return z3.And(*[CLAUSES[g](fields, ref) for g in groups])
