"""C10ext fixture model: the constant-bound name container
(the FUPool _mem_skip shape, fu_pool_cl.py:1993-2081,
priced in cycle10_record.md section 4).

A local name is bound ONCE, as a direct statement of a
method body, to a tuple literal of plain-Enum members;
an Optional[Enum] dataclass field is then tested against
it with `not in` and `in` at several later sites, nested
inside for/if statements of the same body. The verbatim
test is silently wrong in Codon (Codon's `in` does not
unwrap the Optional left against plain-typed elements),
and the membership arm's or-chain lowering needs the
container's element nodes - which a name does not carry
in the translator's records. Inference's sequential
binding tracker (_c10_scan_body) resolves exactly this
shape; the arm then lowers the tests as if the literal
stood at each site.

MemUopType mirrors the model's own plain Enum
(o3/interfaces/iq_issue_ifc.py:15): NONE=0, STA=1, STD=2,
LDA=3, AMO=4, SC=5 - plus FP=6 here so the driver's
matrix has a second non-member alongside NONE.
"""
from dataclasses import dataclass
from enum import Enum
from typing import Optional

from pymtl3 import CalleeIfcCL, Component


class MemUopType(Enum):
    NONE = 0
    STA = 1
    STD = 2
    LDA = 3
    AMO = 4
    SC = 5
    FP = 6


@dataclass
class Bundle:
    """The FUCompleteBundle stand-in (fu_complete_ifc.py:
    uop_type is Optional[MemUopType])."""
    uop_type: Optional[MemUopType] = None
    squashed: bool = False


class ProbeCL(Component):
    def construct(s):
        s._bundle = Bundle()

        def _load(uop_code, squashed):
            # uop_code selects the field's value without an
            # enum crossing the ABI: -1 = None, otherwise
            # the member with that value. (An if/elif chain
            # over member literals, not a MemUopType(...)
            # call: the Enum class itself is not emitted -
            # its members fold to ints - so a constructor
            # call has no engine referent.)
            if uop_code == 0:
                s._bundle.uop_type = MemUopType.NONE
            elif uop_code == 1:
                s._bundle.uop_type = MemUopType.STA
            elif uop_code == 2:
                s._bundle.uop_type = MemUopType.STD
            elif uop_code == 3:
                s._bundle.uop_type = MemUopType.LDA
            elif uop_code == 4:
                s._bundle.uop_type = MemUopType.AMO
            elif uop_code == 5:
                s._bundle.uop_type = MemUopType.SC
            elif uop_code == 6:
                s._bundle.uop_type = MemUopType.FP
            else:
                s._bundle.uop_type = None
            s._bundle.squashed = bool(squashed)

        s.load = CalleeIfcCL(method=_load, rdy=lambda: True)

        def _classify():
            # The _mem_skip shape itself: bound once, as a
            # direct statement of this body, to a tuple
            # literal; tested at four later sites (three
            # `not in`, one `in`), nested in for/if
            # statements of the same body. Each site
            # contributes a distinguishable weight so a
            # wrong lowering at any one site moves the
            # result.
            _mem_skip = (
                MemUopType.LDA,
                MemUopType.STA,
                MemUopType.STD,
                MemUopType.AMO,
                MemUopType.SC,
            )
            hits = 0
            for i in range(3):
                if not s._bundle.squashed \
                        and s._bundle.uop_type not in _mem_skip:
                    hits += 1
            if s._bundle.uop_type in _mem_skip:
                hits += 10
            for i in range(2):
                if s._bundle.uop_type not in _mem_skip:
                    hits += 100
            return hits

        s.classify = CalleeIfcCL(method=_classify,
                                 rdy=lambda: True)
