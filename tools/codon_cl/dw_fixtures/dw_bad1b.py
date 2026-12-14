"""Negative fixture 1, case B model: the width expression
evaluates in the defining module's namespace but not to a
positive int (CacheBlkSize is a string here). The
translator's declared-width fold must raise
DeclaredWidthError - a generation failure, never a silent
narrow."""
from dataclasses import dataclass

from pymtl3 import CalleeIfcCL, Component

from dw_model import Int


class P:
    CacheBlkSize = "wide"


@dataclass
class BadResp:
    data: Int[P.CacheBlkSize * 8] = 0


class Bad1bCL(Component):
    def construct(s):
        s._state = 0

        def _deliver(resp):
            s._state = 1 if resp.data else 0

        s.deliver = CalleeIfcCL(method=_deliver, rdy=lambda: True)
