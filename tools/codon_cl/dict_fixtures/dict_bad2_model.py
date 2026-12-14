"""Dict elimination negative fixture model (Route E): a
Dict-typed field on a translated dataclass (a carrier).

Carriers are fixed-shape records; a dict-typed dataclass
field is OUT_OF_DIALECT. Generation must REFUSE.
"""
from dataclasses import dataclass
from typing import Dict

from pymtl3 import CalleeIfcCL, Component


@dataclass
class DictReq:
    payload: Dict[int, int] = None
    tag: int = 0


class DictBad2CL(Component):
    def construct(s):
        def _put(req=None):
            return req.tag if req is not None else -1

        s.put = CalleeIfcCL(method=_put, rdy=lambda: True)
