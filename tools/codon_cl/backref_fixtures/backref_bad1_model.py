"""Pattern-A retirement negative fixture model: a direct
object.__setattr__ back-reference declaration in construct -
the shape the retired pattern-A apparatus used to support
(the pre-Route-B IEW _sb_ref / Dispatch _iq_parent_ref
family, in miniature).

Generation must REFUSE (Scanner._check_backref_forms):
OUT_OF_DIALECT naming the pattern-A declaration.
"""
from pymtl3 import CalleeIfcCL, Component


class BackRefTargetCL(Component):
    def construct(s):
        def _ping():
            return 1

        s.ping = CalleeIfcCL(method=_ping, rdy=lambda: True)


class BackRefBad1CL(Component):
    def construct(s):
        s.child = BackRefTargetCL()
        s.peer = BackRefTargetCL()
        # Pattern-A injection: a plain assignment would
        # register s.peer as a child of s.child.
        object.__setattr__(s.child, "_peer", s.peer)
