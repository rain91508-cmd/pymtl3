"""CFB probe 2: pass-down and derivation at an intermediate.

MidCfg nests a LeafCfg. BundleMidCL passes cfg.leaf down whole and
derives the second child's bundle by explicit construction.
BundleMidReplaceCL derives via dataclasses.replace instead (kept
as a separate root so a replace failure isolates).
"""
from dataclasses import dataclass, replace

from pymtl3 import Component

from cfb1 import BundleLeafCL, LeafCfg


@dataclass(frozen=True)
class MidCfg:
    leaf: LeafCfg = LeafCfg()
    lanes: int = 2


class BundleMidCL(Component):
    def construct(s, cfg=MidCfg()):
        s.cfg = cfg
        s.leaf = BundleLeafCL(cfg=cfg.leaf)
        s.leaf2 = BundleLeafCL(
            cfg=LeafCfg(
                depth=cfg.leaf.depth + 4,
                width=cfg.leaf.width,
                per_class=cfg.leaf.per_class,
            )
        )


class BundleMidReplaceCL(Component):
    def construct(s, cfg=MidCfg()):
        s.cfg = cfg
        s.leaf = BundleLeafCL(cfg=cfg.leaf)
        s.leaf2 = BundleLeafCL(cfg=replace(cfg.leaf, depth=cfg.leaf.depth + 4))
