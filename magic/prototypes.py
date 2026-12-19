"""Cosine classification with class-mean feature prototypes."""
import math

import torch
from torch import nn
from torch.nn import functional as F


class MeanPrototypeHead(nn.Module):
    """A fixed-scale cosine head whose directions are empirical class means."""

    def __init__(self, dim, classes, scale):
        super().__init__()
        if (isinstance(dim, bool) or not isinstance(dim, int) or dim < 1
                or isinstance(classes, bool) or not isinstance(classes, int) or classes < 1):
            raise ValueError('Prototype dimensions and class count must be positive integers')
        if (isinstance(scale, bool) or not isinstance(scale, (int, float))
                or not math.isfinite(scale) or scale <= 0):
            raise ValueError('Prototype cosine scale must be finite and positive')
        # Match the legacy Linear construction's CPU RNG consumption exactly.
        # This temporary module is neither registered nor retained or optimized.
        discarded_linear = nn.Linear(dim, classes, bias=True)
        del discarded_linear
        self.in_features, self.out_features = dim, classes
        self.scale = float(scale)
        self.bias = None
        self.register_buffer('weight', torch.zeros(classes, dim, dtype=torch.float32))
        self.register_buffer('counts', torch.zeros(classes, dtype=torch.long))
        self.register_buffer('updates', torch.zeros((), dtype=torch.long))

    def forward(self, features):
        if int(self.updates) < 1 or not bool((self.counts > 0).all()):
            raise RuntimeError('Initialize every current-class prototype before classification')
        if features.ndim < 2 or features.shape[-1] != self.in_features:
            raise ValueError('Prototype queries must end in the configured feature dimension')
        with torch.autocast(device_type=features.device.type, enabled=False):
            queries = F.normalize(features.float(), dim=-1, eps=1e-6)
            prototypes = F.normalize(self.weight.float(), dim=-1, eps=1e-6)
            return self.scale * F.linear(queries, prototypes)
