"""Negative fixture 1, case A model: the width expression
names an unbound name - Python raises NameError when the
dataclass is defined."""
from dataclasses import dataclass

from dw_model import Int


@dataclass
class BadResp:
    data: Int[NoSuchParam * 8] = 0
