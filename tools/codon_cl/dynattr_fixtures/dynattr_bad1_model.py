"""SM negative fixture model (Arm T): an in-body getattr on a
fully-declared dataclass field.

The dataclass arm of resolve_introspection would have
resolved this call statically before the static-members
elimination; with the Scanner's resolved-site exemption
deleted, ANY dynamic call in an analyzed body is
OUT_OF_DIALECT, resolvable or not. Generation must REFUSE.
"""
from dataclasses import dataclass

from pymtl3 import CalleeIfcCL, Component


@dataclass
class DynReq:
    x: int = 0
    y: int = 0


class DynBadCL(Component):
    def construct(s):
        def _get():
            r = DynReq(x=3, y=4)
            return getattr(r, "x", -1) + r.y

        s.get = CalleeIfcCL(method=_get, rdy=lambda: True)
