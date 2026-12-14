"""Dict elimination warning fixture model (Route E): the
forms that stay legal at generation time - a module-constant
dict table (the F10 census class) read from a method, and a
dict literal bound to state in construct.

Generation must SUCCEED, with both forms on the
DICT-CONSTRUCT census (warning only).
"""
from pymtl3 import CalleeIfcCL, Component

_TABLE = {1: 10, 2: 20}


class DictWarn1CL(Component):
    def construct(s):
        s._state_map = {7: 70}

        def _get(x=0):
            return _TABLE.get(x, 0)

        s.get = CalleeIfcCL(method=_get, rdy=lambda: True)
