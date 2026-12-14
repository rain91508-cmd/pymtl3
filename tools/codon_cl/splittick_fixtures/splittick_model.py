"""Split-tick fixture model (T2 arm).

The agent-position shape in miniature
(cycle2133_pricing.md sections 4-5): a component whose
ff phase and update phase both consume a host-written
register, so the position of a delivery relative to
the ff/update seam is observable in the state:

  * up_ff (@update_ff, the ff phase) samples the
    inbox register into _state_ff_saw, latches the
    update phase's output into _state_seen_prev, and
    advances _state_count;
  * up_seen (@update_once, the update phase)
    recomputes _state_seen from the inbox and the
    count;
  * inject() is the host's delivery: a method writing
    the inbox register, the way the compiled-core
    driver's agent phase delivers a response through
    an export.

A delivery made at the seam (after the ff half, before
the update half) must be visible to THIS cycle's
update phase and to the NEXT tick's ff phase, and to
no earlier consumer - the five-requirement position
the split tick exposes.  Boundary reads expose only
ff-owned state (count / ff_saw / inbox), which is
committed identically in the Python and compiled
hosts; _state_seen is read only by the compiled-side
seam probes, where the intra-tick order is the
generated FF / FLIP / UPDATE order itself.
"""
from pymtl3 import CalleeIfcCL, Component, update_ff, update_once


class SplitTickCL(Component):
    def construct(s):
        s._state_count = 0
        s._state_inbox = 0
        s._state_ff_saw = 0
        s._state_seen = 0
        s._state_seen_prev = 0

        @update_ff
        def up_ff():
            if s.reset:
                s._state_count = 0
                s._state_ff_saw = 0
                s._state_seen_prev = 0
            else:
                s._state_ff_saw = s._state_inbox
                s._state_seen_prev = s._state_seen
                s._state_count = s._state_count + 1

        @update_once
        def up_seen():
            s._state_seen = s._state_inbox * 100 + s._state_count

        def _inject(v: int) -> int:
            s._state_inbox = v
            return s._state_inbox

        s.inject = CalleeIfcCL(method=_inject, rdy=lambda: True)

        def _read_count() -> int:
            return s._state_count

        s.read_count = CalleeIfcCL(method=_read_count,
                                   rdy=lambda: True)

        def _read_ff_saw() -> int:
            return s._state_ff_saw

        s.read_ff_saw = CalleeIfcCL(method=_read_ff_saw,
                                    rdy=lambda: True)

        def _read_inbox() -> int:
            return s._state_inbox

        s.read_inbox = CalleeIfcCL(method=_read_inbox,
                                   rdy=lambda: True)

        def _read_seen() -> int:
            return s._state_seen

        s.read_seen = CalleeIfcCL(method=_read_seen,
                                  rdy=lambda: True)

        def _read_seen_prev() -> int:
            return s._state_seen_prev

        s.read_seen_prev = CalleeIfcCL(method=_read_seen_prev,
                                       rdy=lambda: True)
