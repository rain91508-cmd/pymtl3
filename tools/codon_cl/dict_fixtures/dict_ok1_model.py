"""Dict elimination positive fixture model (Route E): the
same shapes in their converted forms - an indexed list for
the table, list state, no dict forms anywhere.

Generation must SUCCEED with a zero DICT-CONSTRUCT census.
"""
from pymtl3 import CalleeIfcCL, Component

_TABLE = [0, 10, 20]


class DictOk1CL(Component):
    def construct(s):
        s._state_vals = [0, 70]

        def _get(x=0):
            if 0 <= x and x < len(_TABLE):
                return _TABLE[x]
            return 0

        s.get = CalleeIfcCL(method=_get, rdy=lambda: True)
