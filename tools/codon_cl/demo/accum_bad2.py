"""accum_bad2.py - diagnostics fixture: a PulseAccumCL variant stuffed
with one problem of each kind the generator must report. It elaborates
fine under PyMTL3; the generator must REFUSE it with a locatable
report. Never used as a running model.
"""

from pymtl3 import Bits32, CalleeIfcCL, Component, update_ff, update_once


def _double(x):
    return x * 2


class PulseAccumCL(Component):
    """Accumulator variant with deliberate translation problems."""

    def construct(s, nbits=32):
        s._cfg_nbits = nbits
        s._cfg_mask = (1 << nbits) - 1

        s._state_total = 0
        s._state_count = 0

        # PROBLEM 1: Bits32 field (Grill 3 maps it to UInt[32];
        # this build of the generator does not implement Bits yet)
        s._bits_field = Bits32(0)

        # PROBLEM 2: dict state (Grill 6; not implemented yet)
        s._table = {}

        s._pending_val = 0
        s._pending_valid = False

        s._next_total = 0
        s._next_count = 0
        s._next_valid = False

        def _push_method(val):
            s._pending_val = val & s._cfg_mask
            s._pending_valid = True

        def _push_rdy():
            return not s._pending_valid

        s.push = CalleeIfcCL(method=_push_method, rdy=_push_rdy)

        def _read_method():
            return (s._state_total, s._state_count)

        s.read = CalleeIfcCL(method=_read_method, rdy=lambda: True)

        @update_once
        def up_compute():
            if s._pending_valid:
                # PROBLEM 3: module-level helper call (Grill 8
                # extraction not implemented yet)
                s._next_total = (_double(s._pending_val)
                                 + s._state_total) & s._cfg_mask
                # PROBLEM 4: getattr - dynamic Python, out of dialect
                s._next_count = s._state_count + (
                    1 if getattr(s, "_pending_valid") else 0)
                s._next_valid = True
                s._pending_valid = False

        @update_ff
        def up_commit():
            if s.reset:
                s._state_total = 0
                s._state_count = 0
                s._next_valid = False
            elif s._next_valid:
                s._state_total = s._next_total
                s._state_count = s._next_count
                s._next_valid = False
                # PROBLEM 5: unknown attribute
                s._bogus = 1
                # PROBLEM 6: f-string print (Grill 12 formatting
                # rewrite not implemented yet)
                print(f"total={s._state_total}")
