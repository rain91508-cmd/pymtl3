"""C10 fixture model: the two cycle-10 translator families.

ProbeCL carries both shapes, each the compiled-land dual of
a real site (cycle10_pricing.md section 3):

  * The mask idiom (fu_pool_cl.py:821 and :1108-1110,
    decode_cl.py:1637): (1 << 64) - 1 in the standalone,
    parenthesized-compare, and pc + imm compound forms,
    plus a (1 << 32) - 1 control that must stay verbatim.
    In Codon the k = 64 form evaluates to 0; the translator
    folds it to the all-ones constant -1 - for PLAIN-INT
    operands only. The fold is bit-pattern-faithful, not
    value-faithful (Python's masked value is unsigned; the
    compiled int64 is negative for high-bit patterns), so
    the driver asserts bit patterns.

  * The wide control: an Int[128] carrier masked with
    (1 << 64) - 1 and (1 << 128) - 1. Wide operands are
    never intercepted by the mask arm - _int_wrap's limb
    folding owns the shape at any k - so generation must
    be clean (a type-blind k > 64 refusal would refuse
    it) and the engine text must carry the wrap-path
    forms (a type-blind fold would show & -1 on the wide
    lines). The control is generation + engine text, NOT
    values: the value path for wide constants runs
    through _int_wrap's limb literals, which carry a
    separate probe-proven defect (a limb literal >= 2**63
    is parsed by Codon as a wrapped int64 and
    sign-extended - see the C10 record, section 5) that
    is named and priced outside this landing.

  * The Optional-membership trap (fu_pool_cl.py:985-988):
    Snap.op_class is declared str, but the stamp below
    joins a plain-str producer with StampRec.op_class_str
    (Optional[str]) - the Dispatch stamp shape
    (dispatch_cl.py:464-473, :552) - so the generated field
    is Optional[str] and Codon's `in` over a tuple of plain
    str is constant-False. The translator lowers the test
    to an == or-chain.
"""
from dataclasses import dataclass
from typing import List, Optional

from pymtl3 import CalleeIfcCL, Component


class P:
    """Params stand-in: the op-class string constants, as
    the model's O3Params carries them."""
    OpClass_NoOp = "No_OpClass"
    OpClass_IntAlu = "IntAluOp"
    OpClass_CondBranch = "CondBranchOp"
    OpClass_DirectBranch = "DirectBranchOp"


_OPCLASS_BY_INT = [P.OpClass_NoOp, P.OpClass_IntAlu]


def opclass_str_for_int(i):
    """Plain-str producer (the get_opclass_str_for_int
    shape): always returns a str.  (Dict elimination
    Route E: the dict-literal .get form retired for the
    indexed list, mirroring the real params.py
    conversion in F10.)"""
    return _OPCLASS_BY_INT[i] if 0 <= i and i < 2 \
        else P.OpClass_NoOp


class DeclaredInt:
    """Runtime value of an Int[N] annotation: the declared
    width in bits, carried as inert metadata (the model's
    o3.interfaces.types marker, reproduced self-contained,
    as in the dw fixture)."""

    __slots__ = ("n",)

    def __init__(self, n):
        self.n = n

    def __repr__(self):
        return f"Int[{self.n}]"


class Int:
    """Subscript-only declared-width marker (see
    DeclaredInt)."""

    def __class_getitem__(cls, n):
        return DeclaredInt(n)


@dataclass
class StampRec:
    """The RenameInstRecord stand-in: the op class arrives
    as an Optional int or an Optional str."""
    op_class_int: Optional[int] = None
    op_class_str: Optional[str] = None


@dataclass
class Snap:
    """The InstSnapshot stand-in: op_class DECLARED str."""
    op_class: str = ""


class ProbeCL(Component):
    def construct(s):
        s._rec = StampRec()
        s._snap = Snap()
        s._wide: List[Int[128]] = [0, 0]

        # ---- mask family ---------------------------------
        def _masked(v):
            return v & ((1 << 64) - 1)

        s.masked = CalleeIfcCL(method=_masked,
                               rdy=lambda: True)

        def _mispredict(actual, pred):
            return (actual & ((1 << 64) - 1)) != (
                pred & ((1 << 64) - 1))

        s.mispredict = CalleeIfcCL(method=_mispredict,
                                   rdy=lambda: True)

        def _next_pc(pc, imm):
            return (pc + imm) & ((1 << 64) - 1)

        s.next_pc = CalleeIfcCL(method=_next_pc,
                                rdy=lambda: True)

        def _low32(v):
            return v & ((1 << 32) - 1)

        s.low32 = CalleeIfcCL(method=_low32,
                              rdy=lambda: True)

        # ---- wide control --------------------------------
        def _load_wide(lo, hi):
            # Assembly notes (both pinned by probes, both
            # outside the shape under test):
            #   * the params are pinned to plain-int locals
            #     first: a bare param stored straight into
            #     the wide carrier would be typed Int[128]
            #     by Inference and cross the ABI as limbs.
            #   * the int64 -> Int[128] wrap sign-extends a
            #     negative pattern (the wrap's standing
            #     value-faithful-for-signed semantics), so
            #     the low limb is cleaned WIDE-side by the
            #     k = 64 wide mask - the shape under test
            #     doubling as the assembly primitive. The
            #     high limb's extension bits shift out of
            #     the 128-bit word on the << 64.
            hi64 = hi & ((1 << 64) - 1)
            lo64 = lo & ((1 << 64) - 1)
            s._wide[1] = lo64
            s._wide[0] = hi64
            s._wide[0] = (s._wide[0] << 64) | (
                s._wide[1] & ((1 << 64) - 1))

        s.load_wide = CalleeIfcCL(method=_load_wide,
                                  rdy=lambda: True)

        def _wide_hi_after_mask64():
            # The k = 64 mask on a WIDE operand: the wrap
            # path's Int[128](2**64 - 1) clears the high
            # word. A type-blind fold to -1, wrapped, would
            # be all-ones and leave the high word set.
            return int((s._wide[0] & ((1 << 64) - 1)) >> 64)

        s.wide_hi_after_mask64 = CalleeIfcCL(
            method=_wide_hi_after_mask64, rdy=lambda: True)

        def _wide_hi_after_mask128():
            # The k = 128 mask on a wide operand: identity,
            # and generation must NOT refuse it (the k > 64
            # ERROR is for plain-int operands only).
            return int((s._wide[0] & ((1 << 128) - 1)) >> 64)

        s.wide_hi_after_mask128 = CalleeIfcCL(
            method=_wide_hi_after_mask128, rdy=lambda: True)

        # ---- membership family ----------------------------
        def _load_rec(has_int, int_val, str_code):
            # str_code selects the Optional[str] field's
            # value without a string crossing the ABI:
            # 0 = None, 1/2/3 = the branch/alu constants.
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
            # The Dispatch stamp: one local joined from a
            # plain-str producer, an Optional[str] field,
            # and a params constant, then stored into the
            # str-declared snapshot field.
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
            return s._snap.op_class in (
                P.OpClass_CondBranch, P.OpClass_DirectBranch)

        s.is_branch = CalleeIfcCL(method=_is_branch,
                                  rdy=lambda: True)

        def _not_branch():
            return s._snap.op_class not in (
                P.OpClass_CondBranch, P.OpClass_DirectBranch)

        s.not_branch = CalleeIfcCL(method=_not_branch,
                                   rdy=lambda: True)
