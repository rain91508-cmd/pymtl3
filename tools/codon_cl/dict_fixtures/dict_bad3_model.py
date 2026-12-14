"""Dict elimination negative fixture model (Route E):
dict-typed component state read through a dict-method call
in a translated body, plus a dict() call bound to a local.

The state declaration itself is only census-WARNING territory
(construct-time), but the in-body .get on the dict-typed state
value and the dict() local are OUT_OF_DIALECT. Generation
must REFUSE.
"""
from pymtl3 import CalleeIfcCL, Component


class DictBad3CL(Component):
    def construct(s):
        s._state_map = {}

        def _get(x=0):
            spare = dict()
            return s._state_map.get(x, 0) + len(spare)

        s.get = CalleeIfcCL(method=_get, rdy=lambda: True)
