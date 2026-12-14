"""Pattern-A retirement negative fixture model: the loop
form of the back-reference declaration - an
object.__setattr__ inside a construct loop over a tuple of
s-chains (the pre-Route-B IEW injection loop's shape, in
miniature). The retired census matched this form through
its loop-variable table; the retirement refusal must reach
it through the construct walk just the same.

Generation must REFUSE (Scanner._check_backref_forms):
OUT_OF_DIALECT naming the pattern-A declaration.
"""
from pymtl3 import CalleeIfcCL, Component


class BackRefTargetCL(Component):
    def construct(s):
        def _ping():
            return 1

        s.ping = CalleeIfcCL(method=_ping, rdy=lambda: True)


class BackRefBad2CL(Component):
    def construct(s):
        s.a = BackRefTargetCL()
        s.b = BackRefTargetCL()
        s.peer = BackRefTargetCL()
        for tgt in (s.a, s.b):
            object.__setattr__(tgt, "_peer", s.peer)
