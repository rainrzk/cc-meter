"""Whole-chart event encoder with five axis heads and a linear CC head."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from .events import AXES, TYPES, CURVES, CONTROLS, EASINGS, NUMERIC
from .layers import Attention, Block, AxisHead

class AFFEventEncoder(nn.Module):
    def __init__(self, width=128, latents=64, layers=4, heads=4, dropout=.1):
        super().__init__()
        self.embeddings = nn.ModuleList([nn.Embedding(n, width, padding_idx=0)
            for n in [len(TYPES), len(CURVES), len(CONTROLS), len(EASINGS)]])
        self.register_buffer('frequencies', torch.tensor([.125,.25,.5,1.,2.,4.,8.,16.]))
        self.numerical = nn.Sequential(nn.Linear(2*len(NUMERIC)+48, width), nn.GELU(), nn.Linear(width, width))
        self.input_norm = nn.LayerNorm(width)
        self.latents = nn.Parameter(torch.randn(1, latents, width)*.02)
        self.cross = Attention(width, heads); self.cross_norm = nn.LayerNorm(width)
        self.blocks = nn.ModuleList([Block(width, heads, dropout) for _ in range(layers)])

    def forward(self, numbers, categories, positions, mask):
        coords = positions / positions.new_tensor([1.,128.,4.])
        phase = coords.unsqueeze(-1)*self.frequencies*math.pi
        pos = torch.cat([phase.sin(), phase.cos()], dim=-1).flatten(-2)
        x = self.numerical(torch.cat([numbers, pos], dim=-1))
        for i, embedding in enumerate(self.embeddings): x = x + embedding(categories[:,:,i])
        x = self.input_norm(x); latent = self.latents.expand(len(x), -1, -1)
        latent = latent + self.cross(self.cross_norm(latent), x, mask)
        for block in self.blocks: latent = block(latent)
        return latent

class FiveAxisPredictor(nn.Module):
    def __init__(self, **config):
        super().__init__()
        self.encoder = AFFEventEncoder(**config)
        self.heads = nn.ModuleList([AxisHead(config.get('width',128), config.get('heads',4)) for _ in AXES])

    def forward(self, *inputs):
        latent = self.encoder(*inputs)
        # No sum-to-one, unit-norm, or separate per-axis z-score normalization.
        return torch.stack([head(latent) for head in self.heads], dim=-1)


class NonnegativeLinearCC(nn.Module):
    def __init__(self):
        super().__init__()
        self.raw_weights = nn.Parameter(torch.full((5,), math.log(math.expm1(.2))))
        self.bias = nn.Parameter(torch.zeros(()))

    @property
    def weights(self):
        return F.softplus(self.raw_weights)

    def forward(self, axes):
        if axes.shape[-1] != 5:
            raise ValueError('CC expects exactly five scalars')
        return (axes * self.weights).sum(-1) + self.bias

class CCMeter(nn.Module):
    def __init__(self, width=128, latents=64, layers=4, heads=4, dropout=.1):
        super().__init__()
        self.config = dict(width=width, latents=latents, layers=layers, heads=heads, dropout=dropout)
        self.axes = FiveAxisPredictor(**self.config)
        self.cc = NonnegativeLinearCC()

    def forward(self, numbers, categories, positions, mask):
        axes = self.axes(numbers, categories, positions, mask)
        return axes, self.cc(axes)
