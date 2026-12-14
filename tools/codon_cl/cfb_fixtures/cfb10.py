"""CFB probe 10: the B-0 dotted-param mechanism.

ReqRootCL takes a REQUIRED bundle parameter, annotated with its
bundle class (the RASCL / StorageManagerCL / PerThreadFetchCL
shape: the standalone roots whose cfg values run_builds supplies).
Generation with --param cfg.depth=32 must elaborate the root with
DCfg(depth=32) - the dotted override applied to a fresh bundle
instance in gen_engine's main (Python-only code, where
dataclasses.replace is legal). DefRootCL is the same component
with the bundle defaulted at depth 32: the two engines' stored
configuration must agree.
"""
from dataclasses import dataclass

from pymtl3 import Component


@dataclass(frozen=True)
class DCfg:
    depth: int = 8
    width: int = 4


class ReqRootCL(Component):
    def construct(s, cfg: DCfg):
        s._cfg_depth = cfg.depth
        s._cfg_width = cfg.width
        s._state_buf = [0] * cfg.depth


class DefRootCL(Component):
    def construct(s, cfg=DCfg(depth=32)):
        s._cfg_depth = cfg.depth
        s._cfg_width = cfg.width
        s._state_buf = [0] * cfg.depth
