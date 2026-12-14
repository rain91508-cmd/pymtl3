"""Declared-width mechanism fixture model (Route M mechanism).

Shapes under test, each the compiled-land dual of a real
fetch-path carrier (per_thread_fetch_cl / fetch_icache_ifc):

  * LineResp.data - a dataclass field annotated with a
    params-derived declared width, Int[P.CacheBlkSize * 8].
  * SinkCL._buf / _mirror - component state carriers declared
    by a construct AnnAssign at the same width; the response
    value is stored WHOLE (extraction is shift/mask at use).
  * _record(idx, data, fault) - a plain helper called with a
    wide value at one site and the literal 0 at another (the
    _icache_buf_write_response shape).
  * peek(off) - an extraction method whose returns mix the
    literal 0 and a shift/mask expression over the wide
    carrier (the _pending_fetch_buf extraction shape).
  * A dataclass constructed at a call site from a plain int
    (LineResp(data=0) and LineResp(data=<int local>)).
"""
from dataclasses import dataclass
from typing import List

from pymtl3 import CalleeIfcCL, Component


class P:
    """Params stand-in: the width derives from CacheBlkSize,
    exactly as the model's O3Params carries it."""

    CacheBlkSize = 64


class DeclaredInt:
    """Runtime value of an Int[N] annotation: the declared
    width in bits, carried as inert metadata (the model's
    o3.interfaces.types marker, reproduced self-contained)."""

    __slots__ = ("n",)

    def __init__(self, n):
        self.n = n

    def __repr__(self):
        return f"Int[{self.n}]"


class Int:
    """Subscript-only declared-width marker (see DeclaredInt)."""

    def __class_getitem__(cls, n):
        return DeclaredInt(n)


@dataclass
class LineResp:
    data: Int[P.CacheBlkSize * 8] = 0
    ok: bool = False
    txn: int = 0


class SinkCL(Component):
    def construct(s):
        s._buf: List[Int[P.CacheBlkSize * 8]] = [0] * 4
        s._mirror: List[Int[P.CacheBlkSize * 8]] = [0] * 4
        s._state_count = 0

        def _record(idx, data, fault):
            if fault:
                return False
            s._buf[idx] = data
            s._mirror[idx] = s._buf[idx]
            s._state_count += 1
            return True

        def _deliver(resp):
            if resp.ok:
                _record(resp.txn, resp.data, 0)
            else:
                _record(resp.txn, 0, 1)

        s.deliver = CalleeIfcCL(method=_deliver, rdy=lambda: True)

        def _word(i):
            return int((s._buf[0] >> (64 * i)) & 0xFFFFFFFFFFFFFFFF)

        s.word = CalleeIfcCL(method=_word, rdy=lambda: True)

        def _peek(off):
            if s._state_count == 0:
                return 0
            return (s._buf[0] >> (off * 8)) & 0xFFFFFFFF

        s.peek = CalleeIfcCL(method=_peek, rdy=lambda: True)

        def _make(flag):
            if flag:
                return LineResp(data=0, ok=True, txn=1)
            v = 7
            return LineResp(data=v, ok=False, txn=2)

        s.make = CalleeIfcCL(method=_make, rdy=lambda: True)

        def _reseed():
            s._buf = [0] * 4
            s._mirror = [0] * 4

        s.reseed = CalleeIfcCL(method=_reseed, rdy=lambda: True)

        def _hw_of(idx):
            # The Fetch hw shape: an untyped local born from
            # a wide extraction BinOp inside a loop body
            # (absent from the body env), then used in an
            # int context. The local must be born narrowed.
            n = 0
            out = 0
            while n < 1:
                hw = (s._buf[idx] >> 16) & 0xFFFF
                out = (hw & 0x3) + hw
                n += 1
            return out

        s.hw_of = CalleeIfcCL(method=_hw_of, rdy=lambda: True)
