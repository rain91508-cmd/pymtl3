# sva_sm_model.py - the Stage 1 proof-of-concept target: SVA
# properties for StorageManagerCL, declared WITHOUT editing the
# model. StorageManagerSVA subclasses the model in this
# equiv-local module; its construct() runs the model's own
# construct and then registers the properties on itself (the
# elaboration stack top is the subclass instance at that point,
# verified). The subclass adds no state fields, so the base
# model's extracted census (64 fields) applies unchanged.
#
# The two properties from the design note (section 8):
#   P1 pop_needs_count    - a pop that is ACCEPTED in a cycle
#                           implies the queue count at that
#                           cycle was > 0. (A pop issued on an
#                           empty queue is silently dropped by
#                           the model - processing skips it when
#                           the head is INVALID - so acceptance,
#                           not issue, is the antecedent. The
#                           harness supplies pop_accepted as an
#                           input leaf: 1 iff the cycle's pop
#                           actually consumed an entry.)
#   P2 reset_empties_next - a reset in a cycle implies the
#                           count is 0 exactly one cycle later
#                           (the |=  / ##1 form).
# Plus a Cover of each antecedent - the vacuity discipline of
# design note 9: an assertion whose antecedent never fires is
# an empty proof, so the covers must hit on the corpus.
#
# The count leaf is _next_count, NOT _state_count: _state_*
# is the committed copy and lags the live value by one tick
# (after a reset tick, count() already reads 0 while
# _state_count still shows the pre-reset value until the next
# flip). The SM coupling invariant is stated over the _next_*
# set for exactly this reason. Sampled at a cycle boundary
# (pre-issue, no pendings outstanding), _next_count[0] equals
# count(0).
#
# Trace convention (the M3 harness convention): one record per
# cycle; field leaves are sampled at the START of the cycle
# (post-tick of the previous cycle, pre-issue), the "op" input
# leaf is the cycle's effective op, and pop_accepted is filled
# in after the tick from the count delta.
#
# P1's disable (op == RESET) never changes a verdict -
# pop_accepted is 0 in reset cycles by construction - it is
# there to exercise the disable-iff path in the evaluator and
# the emitter on a real property.

import os
import sys

sys.path.insert(0, os.path.expanduser("~/gem5/src/cpu/pyo3/pymtl3"))

from o3.storage_manager_cl import StorageManagerCL  # noqa: E402

from sva import Assert, Cover, I, S, fld, inp  # noqa: E402

# Op codes of the M3 harness convention (test_sm_ref.py:
# IDLE, ALLOC, POP, RELEASE, WRITE, CLEAR, RESET = range(7)).
OP_POP = 2
OP_RESET = 6


class StorageManagerSVA(StorageManagerCL):
    def construct(s, *args, **kwargs):
        StorageManagerCL.construct(s, *args, **kwargs)
        count = fld(s, "_next_count", 0)
        op = inp("op")

        Assert(I(inp("pop_accepted")).implies(I(count > 0)),
               disable=(op == OP_RESET),
               label="pop_needs_count")
        Assert(S(op == OP_RESET).implies_next(S(count == 0)),
               label="reset_empties_next")
        Cover(S(op == OP_RESET), label="reset_seen")
        Cover(S(inp("pop_accepted")), label="pop_accepted_seen")
