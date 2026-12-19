"""DIA bottleneck primitive used by the K/V experts.

Extracted from the actual MIC_Houston_KV_Missing/nets/dia_tsai.py dependency.
It preserves Linear initialization and signature RNG draws exactly.
"""
# Adapted from the existing MIC/DIA experiment sources for repository-local use.
# The corresponding MIT notices are retained in THIRD_PARTY_NOTICES.md.
import torch
from torch import nn


class StageAdapter(nn.Module):
    """One bottleneck and signature for one stage in one transformer block."""

    def __init__(self, dim, rank):
        super().__init__()
        self.down = nn.Linear(dim, rank, bias=False)
        self.up = nn.Linear(rank, dim, bias=False)
        self.signature = nn.Parameter(torch.empty(dim))
        # Reproduction choices. The paper does not specify these distributions.
        # Keep Linear's default uniform down initialization and start at zero residual.
        nn.init.zeros_(self.up.weight)
        nn.init.normal_(self.signature, std=0.02)
