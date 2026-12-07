"""PulseAccumBrokenCL - demo CL (cycle-level) model, built per the repo's
pymtl3-modeling skill (.trae/skills/pymtl3-modeling/SKILL.md).

A parameterized accumulator with a single push channel:

  Layer 1  CalleeIfcCL methods: push() stores into pending_* (reads
           state_* only via read()); rdy() = pending slot free.
  Layer 2  @update_once: pending_* -> next_* (combinational, plain `=`),
           and clears pending_* (it is the last consumer).
  Layer 5  @update_ff: commits next_* -> state_* at the clock edge;
           synchronous reset clears state_*.

Timing consequence: a value pushed between ticks is visible in
state_* two ticks later (tick 1 computes next_*, tick 2 commits it).

This fixture exists so check_equiv.py can be shown to FAIL:
it must return SAT here, with a replayable counterexample.
Never use it as a model of anything.

Output interface: result is a CalleeIfcCL whose rdy() is True exactly
when a push has committed and its result has not been consumed;
calling result() returns (total, count) at that commit and clears
the indication. This is the done-with-result interface the
equivalence work (../equiv/, EQUIV_PLAN.md Q4) requires of a
verifiable model.
"""

from pymtl3 import CalleeIfcCL, Component, update_ff, update_once


class PulseAccumBrokenCL(Component):
    """Accumulate pushed values into a wrapping nbits total + count."""

    def construct(s, nbits=32):
        s._cfg_nbits = nbits
        s._cfg_mask = (1 << nbits) - 1

        # Layer 5 state (written only by @update_ff)
        s._state_total = 0
        s._state_count = 0

        # Layer 1 pending (written by push(), consumed/cleared by Layer 2)
        s._pending_val = 0
        s._pending_valid = False

        # Layer 2 -> Layer 5 next-state (written by @update_once)
        s._next_total = 0
        s._next_count = 0
        s._next_valid = False

        # Done indication for the result output interface: set by
        # @update_ff when a push commits, cleared by result()/reset.
        s._result_valid = False

        # ------------------------------------------------------------------
        # Layer 1: CalleeIfcCL methods
        # ------------------------------------------------------------------

        def _push_method(val):
            s._pending_val = val & s._cfg_mask
            s._pending_valid = True

        def _push_rdy():
            return not s._pending_valid

        s.push = CalleeIfcCL(method=_push_method, rdy=_push_rdy)

        def _read_method():
            return (s._state_total, s._state_count)

        s.read = CalleeIfcCL(method=_read_method, rdy=lambda: True)

        def _result_method():
            s._result_valid = False
            return (s._state_total, s._state_count)

        def _result_rdy():
            return s._result_valid

        s.result = CalleeIfcCL(method=_result_method, rdy=_result_rdy)

        # ------------------------------------------------------------------
        # Layer 2: @update_once (combinational next-state computation)
        # ------------------------------------------------------------------

        @update_once
        def up_compute():
            if s._pending_valid:
                s._next_total = (s._state_total + s._pending_val) & s._cfg_mask
                s._next_count = s._state_count  # PLANTED BUG: count never increments
                s._next_valid = True
                s._pending_valid = False  # last consumer clears pending_*

        # ------------------------------------------------------------------
        # Layer 5: @update_ff (clock-edge commit)
        # ------------------------------------------------------------------

        @update_ff
        def up_commit():
            if s.reset:
                s._state_total = 0
                s._state_count = 0
                s._next_valid = False
                s._result_valid = False
            elif s._next_valid:
                s._state_total = s._next_total
                s._state_count = s._next_count
                s._next_valid = False
                s._result_valid = True

    def line_trace(s):
        return (
            f"total={s._state_total} count={s._state_count} "
            f"pend={int(s._pending_valid)} done={int(s._result_valid)}"
        )
