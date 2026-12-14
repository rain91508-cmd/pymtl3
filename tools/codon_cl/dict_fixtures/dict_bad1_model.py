"""Dict elimination negative fixture model (Route E): a dict
literal built in a CalleeIfcCL method body.

The dict kind is retired for state/carrier/local forms; a
literal in a translated body is OUT_OF_DIALECT. Generation
must REFUSE.
"""
from pymtl3 import CalleeIfcCL, Component


class DictBad1CL(Component):
    def construct(s):
        def _get(x=0):
            m = {1: 10, 2: 20}
            return m.get(x, 0)

        s.get = CalleeIfcCL(method=_get, rdy=lambda: True)
