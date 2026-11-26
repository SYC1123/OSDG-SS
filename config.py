from types import SimpleNamespace
from torch import nn

cfg = SimpleNamespace(MODEL=SimpleNamespace(BNFUNC=nn.BatchNorm2d))
