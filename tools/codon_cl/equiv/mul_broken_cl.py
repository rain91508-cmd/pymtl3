# mul_broken_cl.py - NEGATIVE fixture for the equivalence checker
# (EQUIV_PLAN.md): a parameterized sequential shift-add multiplier
# CL model with a real valid/ready handshake and data-dependent
# latency.
#
# Interfaces (both CalleeIfcCL):
#   push(a, b)  - rdy() is True only when the unit can accept a new
#                 transaction: not pending, not busy, and no
#                 unconsumed result waiting. A caller must wait for
#                 rdy; calling push when not rdy is a protocol
#                 violation (the model does not defend against it).
#   result()    - the Q4 done-with-result interface: rdy() is the
#                 done indication; calling it returns (product,)
#                 and clears the indication.
#
# Timing (the demo's two-phase rhythm: @update_once computes
# next_* in one tick, @update_ff commits it the next): tick 1
# computes the start (acc=0, mcand=a, mplier=b), tick 2 commits
# busy and computes the first bit step, each following tick
# consumes one multiplier bit (if the bit is set, acc += mcand;
# mcand <<= 1; mplier >>= 1), and when a compute finds mplier == 0
# it marks done, committed the tick after. Done therefore arrives
# at tick bitlen(b) + 3 - data-dependent: b=0 -> tick 3, b=1 ->
# tick 4, b=255 (nbits=8) -> tick 11. The equivalence bound for
# nbits=8 is N=11, and the exists-t<=N encoding - not a
# fixed-latency assumption - is what the M2 proof exercises.

from pymtl3 import (CalleeIfcCL, Component, DefaultPassGroup, connect,
                    update, update_ff, update_once)


class SeqMulBrokenCL(Component):

    def construct(s, nbits=8):
        s._cfg_nbits = nbits
        s._cfg_mask = (1 << nbits) - 1
        s._cfg_mask2n = (1 << (2 * nbits)) - 1

        # Latched inputs (written by the push method / start logic)
        s._in_a = 0
        s._in_b = 0
        s._pending_valid = False

        # Iteration state (committed)
        s._busy = False
        s._acc = 0
        s._mcand = 0
        s._mplier = 0

        # Next-state (written by @update_once, committed by @update_ff)
        s._next_busy = False
        s._next_acc = 0
        s._next_mcand = 0
        s._next_mplier = 0
        s._next_done = False

        # Result (done) state
        s._result_val = 0
        s._result_valid = False

        def _push_method(a, b):
            s._in_a = a & s._cfg_mask
            s._in_b = b & s._cfg_mask
            s._pending_valid = True

        def _push_rdy():
            return not s._pending_valid and not s._busy \
                and not s._result_valid

        s.push = CalleeIfcCL(method=_push_method, rdy=_push_rdy)

        def _result_method():
            s._result_valid = False
            return (s._result_val,)

        def _result_rdy():
            return s._result_valid

        s.result = CalleeIfcCL(method=_result_method, rdy=_result_rdy)

        @update_once
        def up_compute():
            if s._pending_valid and not s._busy:
                s._next_acc = 0
                s._next_mcand = s._in_a
                s._next_mplier = s._in_b
                s._next_busy = True
                s._next_done = False
                s._pending_valid = False
            elif s._busy:
                if s._mplier == 0:
                    s._next_busy = False
                    s._next_done = True
                else:
                    if s._mplier & 1:
                        s._next_acc = (s._acc + s._mcand) & s._cfg_mask2n
                    else:
                        s._next_acc = s._acc
                    s._next_mcand = (s._mcand << 2) & s._cfg_mask2n  # PLANTED BUG: mcand shifts by 2
                    s._next_mplier = s._mplier >> 1
                    s._next_busy = True
                    s._next_done = False

        @update_ff
        def up_commit():
            if s.reset:
                s._busy = False
                s._acc = 0
                s._mcand = 0
                s._mplier = 0
                s._result_val = 0
                s._result_valid = False
                s._next_done = False
            else:
                s._busy = s._next_busy
                s._acc = s._next_acc
                s._mcand = s._next_mcand
                s._mplier = s._next_mplier
                if s._next_done:
                    s._result_val = s._next_acc
                    s._result_valid = True
                    s._next_done = False

    def line_trace(s):
        return (f"a={s._in_a} b={s._in_b} pend={int(s._pending_valid)} "
                f"busy={int(s._busy)} acc={s._acc} "
                f"done={int(s._result_valid)}")
