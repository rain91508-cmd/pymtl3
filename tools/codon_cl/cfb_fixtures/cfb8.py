"""CFB probe 8: a parent constructing a LIST of children in a
gentime loop, each with a per-element derived bundle (the
FetchCL -> PerThreadFetchCL shape: cfg_tid = the loop index).
"""
from dataclasses import dataclass

from pymtl3 import Component

from cfb1 import BundleLeafCL, LeafCfg


@dataclass(frozen=True)
class ManyCfg:
    n: int = 3
    base_depth: int = 8


class ManyCL(Component):
    def construct(s, cfg=ManyCfg()):
        s.cfg = cfg
        s.leaves = [
            BundleLeafCL(
                cfg=LeafCfg(
                    depth=cfg.base_depth + i,
                    width=4,
                    per_class=(16, 32),
                )
            )
            for i in range(cfg.n)
        ]
