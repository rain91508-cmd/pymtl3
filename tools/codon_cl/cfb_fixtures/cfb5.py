"""CFB probe 5: one child class, two parent classes, one tree.

BundleRoot3CL constructs BundleMidCL (which constructs leaves with
cfg.leaf bindings) AND a BundleLeafCL directly, bound from a
differently-named root param via a field chain. If the shared
child plan's binding template is first-parent-wins, the direct
leaf's _init_state call will be mis-rendered.
"""
from dataclasses import dataclass

from pymtl3 import Component

from cfb1 import BundleLeafCL
from cfb2 import BundleMidCL, MidCfg


@dataclass(frozen=True)
class Root3Cfg:
    mid: MidCfg = MidCfg()
    seed: int = 3


class BundleRoot3CL(Component):
    def construct(s, root_cfg=Root3Cfg()):
        s.mid = BundleMidCL(cfg=root_cfg.mid)
        s.leaf = BundleLeafCL(cfg=root_cfg.mid.leaf)
