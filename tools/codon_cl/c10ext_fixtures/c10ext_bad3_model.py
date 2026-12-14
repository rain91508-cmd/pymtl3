"""C10ext negative fixture model: the binding is inside
an IF BODY and the test is after the if.

The name is bound exactly once in the body, but the
binding does not execute on every path to the test (the
if may not run), so the tracker records nothing for the
test and generation must REFUSE with a C10 ERROR
(cycle10_record.md section 4: the binding must dominate
the test by statement-list order).
"""
from dataclasses import dataclass
from enum import Enum
from typing import Optional

from pymtl3 import CalleeIfcCL, Component


class MemUopType(Enum):
    NONE = 0
    STA = 1
    STD = 2
    LDA = 3
    AMO = 4
    SC = 5


@dataclass
class Bundle:
    uop_type: Optional[MemUopType] = None
    squashed: bool = False


class BadCL(Component):
    def construct(s):
        s._bundle = Bundle()

        def _classify(flag):
            if flag:
                _mem_skip = (MemUopType.LDA, MemUopType.STA)
            return s._bundle.uop_type not in _mem_skip

        s.classify = CalleeIfcCL(method=_classify,
                                 rdy=lambda: True)
