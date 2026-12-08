# sva_sm_contract.py - the Stage 4 demonstration models for
# StorageManagerCL (pymtl3_sva_design.md, Stage 4): a boundary
# Contract and a layer-bound Probe, declared WITHOUT editing
# the model - each is an equiv-local subclass whose construct()
# runs the model's own construct and then registers its SVA
# declarations on itself. The subclasses add no state fields,
# so the base model's extracted census applies unchanged.
#
# StorageManagerContract carries one contract, "sm_boundary":
#
#   Require env_pop_legal      (environment obligation)
#     an issued pop implies the queue is nonempty at that
#     cycle: I(op == POP) |-> I(count > 0). The model silently
#     drops a pop on an empty queue, so this is a real
#     obligation on the environment, not a model fact - it is
#     violated by the trace [pop] (test_sva_stage4.py).
#   Ensure  pop_always_accepted (component guarantee)
#     an issued pop always consumes an entry:
#     I(op == POP) |-> I(pop_accepted == 1). This is FALSE
#     without the Require (a pop on an empty queue is issued
#     and not accepted) and is proved, in the bounded layers
#     and on the inductive grid, once the Require is conjoined
#     - the Stage 2 P3/A1 dependence, restated as a contract.
#
# A contract here is a grouping + boundary-role discipline
# over the existing Assume/Assert machinery (Require IS an
# Assume, Ensure IS an Assert, each tagged with the contract
# name). It is NOT assume/guarantee composition: the flow has
# no composition theorem and discharges both terms inside one
# pair proof (design note section 7).
#
# StorageManagerProbed carries one probe and one property
# over it:
#
#   Probe head_idx (layer "DV"): the internal head pointer
#     _next_head[0] - not one of the pair's boundary
#     observations (the pair observes head() through the read
#     interface; the raw pointer field is internal state).
#   Assert head_idx_valid: the head pointer is always INVALID
#     (-1) or a valid slot index 0 <= head < depth.
#
# Leaves follow the trace convention of sva_sm_model.py:
# field leaves are the PRE-issue (boundary) values, "op" is
# the cycle's effective op, "pop_accepted" the derived input.

import os
import sys

sys.path.insert(0, os.path.expanduser("~/gem5/src/cpu/pyo3/pymtl3"))

from o3.storage_manager_cl import StorageManagerCL  # noqa: E402

from sva import (Assert, Contract, Ensure, I, Probe, Require,  # noqa: E402
                 fld, inp, prb)

OP_POP = 2
OP_RESET = 6


class StorageManagerContract(StorageManagerCL):
    def construct(s, *args, **kwargs):
        StorageManagerCL.construct(s, *args, **kwargs)
        count = fld(s, "_next_count", 0)
        op = inp("op")
        accepted = inp("pop_accepted")
        with Contract("sm_boundary"):
            Require(I(op == OP_POP).implies(I(count > 0)),
                    label="env_pop_legal")
            Ensure(I(op == OP_POP).implies(I(accepted == 1)),
                   label="pop_always_accepted")


class StorageManagerProbed(StorageManagerCL):
    def construct(s, *args, **kwargs):
        StorageManagerCL.construct(s, *args, **kwargs)
        depth = kwargs.get("cfg_depth", 4)
        Probe("head_idx", fld(s, "_next_head", 0), layer="DV")
        head = prb("head_idx")
        Assert(I((head == -1) | ((head >= 0) & (head < depth))),
               label="head_idx_valid")
