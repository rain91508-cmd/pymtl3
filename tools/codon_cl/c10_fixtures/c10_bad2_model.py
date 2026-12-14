"""C10 negative fixture model (mask arm): a PLAIN-INT
mask with k > 64 - v & ((1 << 128) - 1). Python's mask
preserves bits above 64 that no i64 form can carry, so
eliding it to all-ones would be the same silent
mistranslation the arm exists to fix: generation must
refuse with a C10 mask ERROR (cycle10_pricing.md
section 4(a) as scope-corrected; the pricing's STOP 1).
The k > 64 ERROR is plain-int only - the wide form of
the same shape is the c10_model wide control and
generates clean."""
from pymtl3 import CalleeIfcCL, Component


class Bad2CL(Component):
    def construct(s):
        def _masked(v):
            return v & ((1 << 128) - 1)

        s.masked = CalleeIfcCL(method=_masked,
                               rdy=lambda: True)
