"""C10ext negative fixture model: a name bound to a
NON-LITERAL (a call result).

The binding is unique and dominating, but its value is
not a Tuple/List/Set literal, so the container's
elements are not known to the translator - generation
must REFUSE with a C10 ERROR (cycle10_record.md
section 4: the priced shape is the literal binding).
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


def _make_skip():
    return (MemUopType.LDA, MemUopType.STA, MemUopType.STD)


class BadCL(Component):
    def construct(s):
        s._bundle = Bundle()

        def _classify():
            _mem_skip = _make_skip()
            return s._bundle.uop_type not in _mem_skip

        s.classify = CalleeIfcCL(method=_classify,
                                 rdy=lambda: True)
