"""SM flagging fixture model: a retained back-reference
injection - object.__setattr__ with the allowlisted target
member _sb_ref (the IEWCL pattern). The translator flags it
as its own named category: allowlisted by target member
name, listed in the census, never silent, not counted
against the gate. Generation itself is clean.
"""
from pymtl3 import CalleeIfcCL, Component


class DynRefCL(Component):
    def construct(s):
        def _ping():
            return 1

        s.ping = CalleeIfcCL(method=_ping, rdy=lambda: True)


class DynWarn2CL(Component):
    def construct(s):
        s.child = DynRefCL()
        s.ref = DynRefCL()
        # Back-reference injection: a plain assignment would
        # register s.ref as a child of s.child.
        object.__setattr__(s.child, "_sb_ref", s.ref)
