"""CFB probe 7: four levels of nesting (Core->Frontend->BAC->BPU
depth analog). Each level passes its nested sub-bundle down whole;
the leaf reads through its own bundle.
"""
from dataclasses import dataclass

from pymtl3 import Component

from cfb1 import BundleLeafCL, LeafCfg


@dataclass(frozen=True)
class L3Cfg:
    leaf: LeafCfg = LeafCfg()
    x3: int = 30


@dataclass(frozen=True)
class L2Cfg:
    l3: L3Cfg = L3Cfg()
    x2: int = 20


@dataclass(frozen=True)
class L1Cfg:
    l2: L2Cfg = L2Cfg()
    x1: int = 10


class L3CL(Component):
    def construct(s, cfg=L3Cfg()):
        s.leaf = BundleLeafCL(cfg=cfg.leaf)


class L2CL(Component):
    def construct(s, cfg=L2Cfg()):
        s.l3 = L3CL(cfg=cfg.l3)


class L1CL(Component):
    def construct(s, cfg=L1Cfg()):
        s.l2 = L2CL(cfg=cfg.l2)
