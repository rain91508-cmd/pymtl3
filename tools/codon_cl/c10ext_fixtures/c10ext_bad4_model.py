"""C10ext negative fixture model: the test comes BEFORE
the binding in the same statement list.

The name is bound exactly once to a literal, but at the
test the binding has not executed yet, so the tracker
records nothing for it and generation must REFUSE with
a C10 ERROR (cycle10_record.md section 4: the test must
be in a LATER statement of the binding's list).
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

        def _classify():
            early = s._bundle.uop_type not in _mem_skip
            _mem_skip = (MemUopType.LDA, MemUopType.STA)
            return early

        s.classify = CalleeIfcCL(method=_classify,
                                 rdy=lambda: True)
