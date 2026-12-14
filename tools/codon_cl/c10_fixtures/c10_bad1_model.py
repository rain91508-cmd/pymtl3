"""C10 negative fixture model: the Optional-membership
shape the arm cannot lower - an Optional-widened field
tested with `in` over a NON-LITERAL container (a state
list). The verbatim form is silently wrong in Codon and
the or-chain lowering needs a literal container, so
generation must refuse with a C10 ERROR, never emit the
test verbatim (cycle10_pricing.md section 4, arm (b))."""
from dataclasses import dataclass
from typing import List, Optional

from pymtl3 import CalleeIfcCL, Component

from c10_model import P, StampRec, Snap, opclass_str_for_int


class BadCL(Component):
    def construct(s):
        s._rec = StampRec()
        s._snap = Snap()
        s._opts: List[str] = [P.OpClass_CondBranch,
                              P.OpClass_DirectBranch]

        def _load_rec(has_int, int_val, str_code):
            s._rec.op_class_int = int_val if has_int else None
            if str_code == 1:
                s._rec.op_class_str = P.OpClass_CondBranch
            elif str_code == 2:
                s._rec.op_class_str = P.OpClass_IntAlu
            elif str_code == 3:
                s._rec.op_class_str = P.OpClass_DirectBranch
            else:
                s._rec.op_class_str = None

        s.load_rec = CalleeIfcCL(method=_load_rec,
                                 rdy=lambda: True)

        def _stamp():
            if s._rec.op_class_int is not None:
                resolved = opclass_str_for_int(
                    s._rec.op_class_int)
            elif s._rec.op_class_str is not None:
                resolved = s._rec.op_class_str
            else:
                resolved = P.OpClass_NoOp
            s._snap.op_class = resolved

        s.stamp = CalleeIfcCL(method=_stamp,
                              rdy=lambda: True)

        def _is_branch():
            return s._snap.op_class in s._opts

        s.is_branch = CalleeIfcCL(method=_is_branch,
                                  rdy=lambda: True)
