# ftq_bb_cover.py - the reference bb_idx_covering_pc
# (obs[8]) built directly over the post-step reference
# state, for the inductive step checker (ftq_check_ind.py).
#
# WHY THIS EXISTS (2026-12-06, ruled after the COI-slice
# run): the encoder's obs[8] term is a load chaining
# through the may-alias store history of the whole
# reference step, merged over > 1,019 forked paths whose
# conditions mention all 65 state slots. As a solver term
# it is the adv cell's wall under every query formulation
# tried (monolithic > 3,520 s, case-split > 6,296 s on
# the first case, COI slice aborted on its term-atom
# audit). The covering computation itself is a four-entry
# scan; this module builds exactly that scan as a small
# nested-If walk over the post-step slot terms, the same
# way ftq_invariant.py builds its coupling terms directly
# instead of routing them through an encoder. The general
# encoder (c_encode.py) is untouched; every other
# observation keeps its encoder term. Only the bb_cover
# OBS query in ftq_check_ind.py uses this term.
#
# SEMANTICS - ftq_ref.c, ftq_ref_step, Observations:
#   obs[8] = -1;
#   for (i = 0; i < st[48]; i++)
#       if (st[i*12+1] <= probe_pc && probe_pc < st[i*12+2]) {
#           if (st[i*12+8]) obs[8] = st[i*12+7];
#           break;
#       }
# i.e. queue positions in order; the FIRST entry with
# start_pc <= probe < end_pc (signed int64 comparisons)
# is selected; the result is its bb_val when bb_present
# is nonzero, else -1 (the break happens either way -
# a covering entry with an absent bb does NOT fall
# through to a later covering entry); -1 when no entry
# covers. Positions >= qlen are never selected.
#
# VALIDATION: validate_bb_cover (run at build time,
# 2026-12-06) differentially tested this term against
# BOTH the compiled ftq_ref.c and the encoder's obs[8]
# on concrete reachable states - see
# ftq_invariant_pricing.md, "dedicated ref bb_cover
# term" section, for the counts.

import z3

DEPTH = 4
LEAF = 12

# the post-step slots this term reads: qlen (48) and, per
# queue position, start_pc (1), end_pc (2), bb_val (7),
# bb_present (8) - exactly ftq_check_ind._REF_BB_SLOTS.
SLOTS_READ = {48} | {p * LEAF + j for p in range(DEPTH)
                     for j in (1, 2, 7, 8)}


def _num(v):
    if isinstance(v, bool):
        return z3.BitVecVal(1 if v else 0, 64)
    if isinstance(v, int):
        return z3.BitVecVal(v, 64)
    return v


def ref_bb_cover(rstate, probe):
    """bb_idx_covering_pc over a post-step reference
    state: rstate is the 65-slot term list (z3 BitVec
    terms or plain ints), probe a 64-bit term/int.
    Returns a 64-bit z3 term. z3's BitVec <= is the
    signed comparison, matching the C int64_t scan."""
    probe = _num(probe)
    qlen = _num(rstate[48])
    neg1 = z3.BitVecVal(-1, 64)
    out = neg1
    for p in range(DEPTH - 1, -1, -1):
        base = p * LEAF
        covers = z3.And(qlen > p,
                        _num(rstate[base + 1]) <= probe,
                        probe < _num(rstate[base + 2]))
        val = z3.If(_num(rstate[base + 8]) != 0,
                    _num(rstate[base + 7]), neg1)
        out = z3.If(covers, val, out)
    return out
