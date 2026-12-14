"""CFB probe 3: the root shapes.

BundleRootCL: one RootCfg containing the MidCfg (nested bundles,
two levels). BundleRoot2CL: the root takes the cluster bundles as
separate construct parameters.
"""
from dataclasses import dataclass

from pymtl3 import Component

from cfb1 import BundleLeafCL, LeafCfg
from cfb2 import BundleMidCL, MidCfg


@dataclass(frozen=True)
class RootCfg:
    mid: MidCfg = MidCfg()
    seed: int = 3


class BundleRootCL(Component):
    def construct(s, cfg=RootCfg()):
        s.cfg = cfg
        s.mid = BundleMidCL(cfg=cfg.mid)


class BundleRoot2CL(Component):
    def construct(s, mid_cfg=MidCfg(), leaf_cfg=LeafCfg()):
        s.mid = BundleMidCL(cfg=mid_cfg)
        s.leaf = BundleLeafCL(cfg=leaf_cfg)
