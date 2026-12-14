"""C10ext negative fixture model: a REBOUND name container.

The name is bound twice to tuple literals, so no single
binding is the container on every path to the test - the
tracker records nothing and generation must REFUSE with
a C10 ERROR, never guess one of the bindings
(cycle10_record.md section 4: bound EXACTLY ONCE).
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
            _mem_skip = (MemUopType.LDA, MemUopType.STA)
            _mem_skip = (MemUopType.STD, MemUopType.AMO)
            return s._bundle.uop_type not in _mem_skip

        s.classify = CalleeIfcCL(method=_classify,
                                 rdy=lambda: True)
