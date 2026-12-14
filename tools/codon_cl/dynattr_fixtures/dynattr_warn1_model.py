"""SM flagging fixture model: a construct-time getattr in
construct() - WARNING-flagged by the translator's
construct-dynamic census, never refused (the translator
also processes roots outside the CL model). The in-body
code is fully static, so generation itself is clean.
"""
from pymtl3 import CalleeIfcCL, Component


class DynWarnCL(Component):
    def construct(s):
        s.base_val = 7
        # Construct-time dynamic form: the census flags this
        # exact site (file, line, form, component).
        if getattr(s, "base_val", 0) == 7:
            s.copied = 7
        else:
            s.copied = 0

        def _get():
            return s.copied

        s.get = CalleeIfcCL(method=_get, rdy=lambda: True)
