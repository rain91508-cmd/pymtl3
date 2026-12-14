"""CFB probe 6: string fields and gentime branching on bundle fields.

cfg_cpred_type / cfg_cpred_l2_type are strings in the real tree,
and Frontend's BAC construction is gated on one. StrMidCL gates a
child construction on a bundle str field and branches on an int
field; the leaf stores the str field through.
"""
from dataclasses import dataclass

from pymtl3 import CalleeIfcCL, Component, update_ff

from cfb1 import BundleLeafCL, LeafCfg


@dataclass(frozen=True)
class StrCfg:
    kind: str = "gshare"
    lanes: int = 2
    leaf: LeafCfg = LeafCfg()


class StrLeafCL(Component):
    def construct(s, cfg=StrCfg()):
        s.cfg = cfg
        s._state_total = 0

        def _kind_method():
            return s.cfg.kind

        s.kind = CalleeIfcCL(method=_kind_method, rdy=lambda: True)

        @update_ff
        def _tick():
            if s.reset:
                s._state_total = 0


class StrMidCL(Component):
    def construct(s, cfg=StrCfg()):
        s.cfg = cfg
        s.leaf = BundleLeafCL(cfg=cfg.leaf)
        if cfg.kind == "gshare":
            s.extra = StrLeafCL(cfg=cfg)
        if cfg.lanes > 1:
            s._state_wide = [0] * cfg.lanes
        else:
            s._state_wide = [0]
