"""Source-order wiring fixture model (WIRING-ORDER arm).

The cycle-22 shape in miniature (cycle22_pricing.md
section 4): a parent whose construct creates the wiring
OWNER first and the CALLEE child second, then connects
the owner's caller array to the callee through loop
connects. The callee child's construct builds the state
the wired methods write (a sized rows table); a proxy
bound before the callee's construction captures the
__init__ placeholder instead, and the write faults on
the placeholder's empty state - the cycle-22 signature
(PhysRegFileCL.pending_writes, length 0).

Shapes under test, both harvested by the BT2-1
child-array wiring harvest:

  * loop 1 - the fflags shape (iew_cl.py:762-766):
    a range loop wiring owner.wr[k] //= sink.put[k],
    a plain chain value into a callee-array element;
  * loop 2 - the rf_write shape (iew_cl.py:646-659):
    an enumerate loop over a literal name list wiring
    owner.wr2[k] //= getattr(sink, f"put_{nm}").

Contrast shapes, emitted in source order by the B4 arm
in every translator version: the statement-level named
connects owner.wr_named //= sink.put_a and
owner.total_rd //= sink.total.
"""
from pymtl3 import CalleeIfcCL, CallerIfcCL, Component


class SinkCL(Component):
    """The callee child (the PhysRegFileCL dual): its
    construct builds the rows table its wired methods
    write. The __init__ placeholder carries the zero
    value (an empty list), so a method invoked on the
    placeholder faults - as the real one did."""

    def construct(s):
        s.rows = [[0, 0] for _ in range(3)]

        def _acc(k: int, v: int) -> int:
            s.rows[k][0] = s.rows[k][0] + v
            s.rows[k][1] = s.rows[k][1] + 1
            return s.rows[k][0]

        def _make_put(k):
            def _put(v: int) -> int:
                return _acc(k, v)

            return _put

        s.put = [
            CalleeIfcCL(method=_make_put(_k), rdy=lambda: True)
            for _k in range(3)
        ]

        def _put_a(v: int) -> int:
            return _acc(0, v)

        s.put_a = CalleeIfcCL(method=_put_a, rdy=lambda: True)

        def _put_b(v: int) -> int:
            return _acc(1, v)

        s.put_b = CalleeIfcCL(method=_put_b, rdy=lambda: True)

        def _total() -> int:
            t = 0
            for k in range(3):
                t += s.rows[k][0] + 100 * s.rows[k][1]
            return t

        s.total = CalleeIfcCL(method=_total, rdy=lambda: True)


class OwnerCL(Component):
    """The wiring owner (the WriteBackCL dual): carries
    the caller arrays the parent wires, and fires them."""

    def construct(s):
        # cl_check: const_func
        def _make_wr():
            return [CallerIfcCL() for _ in range(3)]

        s.wr = _make_wr()

        # cl_check: const_func
        def _make_wr2():
            return [CallerIfcCL() for _ in range(2)]

        s.wr2 = _make_wr2()
        s.wr_named = CallerIfcCL()
        s.total_rd = CallerIfcCL()

        def _fire(k: int, v: int) -> int:
            return s.wr[k](v)

        s.fire = CalleeIfcCL(method=_fire, rdy=lambda: True)

        def _fire2(k: int, v: int) -> int:
            return s.wr2[k](v)

        s.fire2 = CalleeIfcCL(method=_fire2, rdy=lambda: True)

        def _fire_named(v: int) -> int:
            return s.wr_named(v)

        s.fire_named = CalleeIfcCL(method=_fire_named,
                                   rdy=lambda: True)

        def _total() -> int:
            return s.total_rd()

        s.total = CalleeIfcCL(method=_total, rdy=lambda: True)


class WiringTopCL(Component):
    """The parent (the IEWCL dual): owner created FIRST,
    callee SECOND - the IEW order (WriteBack before
    PhysRegFile) - and every connect after both
    creations in the source."""

    def construct(s):
        s.owner = OwnerCL()
        s.sink = SinkCL()

        # Statement-level connects (the B4 arm's shapes):
        # emitted in source order in every version.
        s.owner.wr_named //= s.sink.put_a
        s.owner.total_rd //= s.sink.total

        # Loop 1 - the fflags shape.
        for k in range(3):
            s.owner.wr[k] //= s.sink.put[k]

        # Loop 2 - the rf_write shape.
        for k, nm in enumerate(["a", "b"]):
            s.owner.wr2[k] //= getattr(s.sink, f"put_{nm}")

        def _fire(k: int, v: int) -> int:
            return s.owner.fire(k, v)

        s.fire = CalleeIfcCL(method=_fire, rdy=lambda: True)

        def _fire2(k: int, v: int) -> int:
            return s.owner.fire2(k, v)

        s.fire2 = CalleeIfcCL(method=_fire2, rdy=lambda: True)

        def _fire_named(v: int) -> int:
            return s.owner.fire_named(v)

        s.fire_named = CalleeIfcCL(method=_fire_named,
                                   rdy=lambda: True)

        def _total() -> int:
            return s.owner.total()

        s.total = CalleeIfcCL(method=_total, rdy=lambda: True)
