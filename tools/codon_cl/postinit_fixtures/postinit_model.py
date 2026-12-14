"""Post-init wiring fixture model (PI arm).

Shapes under test, each the compiled-land dual of one of
the model's two real __post_init__ dataclasses:

  * PaddedReq - the IEWToCommitReq shape
    (interfaces/iew_commit_ifc.py:215): per-thread lists
    born empty via default_factory=list and sized by
    __post_init__ from the instance's own max_threads /
    lanes. The component's emit_like performs the exact
    up_emit fault sequence on a fresh req: construct,
    indexed write into req.slots[tid][lane], indexed
    write into req.flags[tid], read both back.
  * NormReq - the FUOperandReq shape
    (interfaces/fu_operand_ifc.py:114): a dataclass
    field defaulting to None, normalized by
    __post_init__ to a fresh Info() when None.
"""
from dataclasses import dataclass, field
from typing import List, Optional

from pymtl3 import CalleeIfcCL, Component


@dataclass
class Info:
    tag: int = 7
    val: int = 0


@dataclass
class NormReq:
    # The real class spells the field "WBInfo" = None;
    # the mirror emits that as a bare WBInfo field with
    # a None default whose omitted-arg path no compiled
    # call site ever realizes (every engine construction
    # passes wbinfo explicitly). The Optional spelling
    # here carries the same born-None semantics in a
    # form compiled call sites can realize; the shape
    # under test - born None, post_init replaces it -
    # is unchanged.
    seq: int = 0
    info: Optional[Info] = None

    def __post_init__(self):
        if self.info is None:
            self.info = Info()


@dataclass
class PaddedReq:
    max_threads: int = 1
    lanes: int = 2
    slots: List[List[Optional[int]]] = field(
        default_factory=list)
    flags: List[Optional[int]] = field(default_factory=list)

    def __post_init__(self):
        while len(self.slots) < self.max_threads:
            self.slots.append([None] * self.lanes)
        for tid in range(self.max_threads):
            row = self.slots[tid]
            while len(row) < self.lanes:
                row.append(None)
        while len(self.flags) < self.max_threads:
            self.flags.append(None)


class PostInitCL(Component):
    def construct(s):
        def _n_threads(mt, lanes):
            r = PaddedReq(max_threads=mt, lanes=lanes)
            return len(r.slots)

        s.n_threads = CalleeIfcCL(method=_n_threads,
                                  rdy=lambda: True)

        def _n_lanes(mt, lanes):
            r = PaddedReq(max_threads=mt, lanes=lanes)
            return len(r.slots[0])

        s.n_lanes = CalleeIfcCL(method=_n_lanes,
                                rdy=lambda: True)

        def _n_flags(mt, lanes):
            r = PaddedReq(max_threads=mt, lanes=lanes)
            return len(r.flags)

        s.n_flags = CalleeIfcCL(method=_n_flags,
                                rdy=lambda: True)

        def _emit_like(mt, lanes, tid, lane, v):
            # The up_emit sequence: fresh req, indexed
            # writes into the post_init-sized lists,
            # read back.
            r = PaddedReq(max_threads=mt, lanes=lanes)
            r.slots[tid][lane] = v
            r.flags[tid] = v + 1
            return r.slots[tid][lane] + r.flags[tid]

        s.emit_like = CalleeIfcCL(method=_emit_like,
                                  rdy=lambda: True)

        def _norm_tag(with_info):
            if with_info:
                r = NormReq(seq=5, info=Info(tag=3))
            else:
                r = NormReq(seq=5)
            return r.info.tag

        s.norm_tag = CalleeIfcCL(method=_norm_tag,
                                 rdy=lambda: True)

        def _norm_val():
            r = NormReq()
            r.info.val = 41
            return r.info.val

        s.norm_val = CalleeIfcCL(method=_norm_val,
                                 rdy=lambda: True)
