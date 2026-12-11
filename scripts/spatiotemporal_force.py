"""Factorized spatial and temporal blocks for the named HySER wearable electrodes."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from force_signal import FINGERS, HISTORY
from sequence_models import ForceRegressor
from wearable_decoder import DENSE_ELECTRODES, ELECTRODES, GRIDS


MODELS = ("pooled", "spatial", "temporal", "spatiotemporal", "mixed_layout")
SELECTIVE_MODELS = ("selective_ssd", "spatial_selective_ssd")


class SpatialBlock(nn.Module):
    """One shared full-2x2 filter bank, then project back to the four sites of each array."""

    def __init__(self, mixed, components=len(ELECTRODES)):
        super().__init__()
        if components == len(DENSE_ELECTRODES):
            if mixed:
                raise ValueError("The mixed-layout control uses the 16 wearable sites")
            # Four dense 8x8 arrays, each tiled with disjoint physical 2x2 patches.
            sites = torch.arange(components).reshape(4, 4, 2, 4, 2).transpose(2, 3)
        else:
            sites = torch.tensor([[ELECTRODES.index(f"{grid}-{r}-{c}") for r in (3, 6) for c in (3, 6)]
                                  for grid in GRIDS])
            if mixed:
                # Latin-square control: one site from each array and each location per group.
                sites = torch.stack([sites[:, col].roll(-col) for col in range(4)], dim=1)
        order = sites.flatten()
        self.register_buffer("order", order)
        self.register_buffer("restore", order.argsort())
        self.patterns = nn.Sequential(nn.Linear(4, 8), nn.GELU(), nn.Linear(8, 4))

    def forward(self, x):
        groups = x.index_select(-1, self.order).unflatten(-1, (-1, 4))
        correction = self.patterns(groups).flatten(-2).index_select(-1, self.restore)
        return x + correction


class TemporalBlock(nn.Module):
    """Three learned, real diagonal state decays per site, evaluated at the window endpoint."""

    def __init__(self, sites, context):
        super().__init__()
        half_lives = torch.tensor([1., 4., 12.])
        retention = torch.exp(-math.log(2) / half_lives)
        self.logits = nn.Parameter(retention.logit().repeat(sites, 1))
        self.gain = nn.Parameter(torch.full((sites, 3), 0.1))
        self.register_buffer("lags", torch.arange(context - 1, -1, -1, dtype=torch.float32))

    def forward(self, x):
        # Finite-window h[t] = a*h[t-1] + (1-a)*x[t], h[-1] = 0.
        log_a = F.logsigmoid(self.logits)
        kernel = (log_a[:, :, None] * self.lags).exp() * (-log_a.expm1() * self.gain)[:, :, None]
        return torch.einsum("btc,ckt->bck", x, kernel)


class GridForceRegressor(nn.Module):
    def __init__(self, name, components, context=HISTORY):
        super().__init__()
        if name not in MODELS or components not in (len(ELECTRODES), len(DENSE_ELECTRODES)) or context != HISTORY:
            raise ValueError("Expected a grid model and 21 blocks of ordered RMS sites")
        # Keep common weights identically initialized across variants for each seed.
        self.input_projection = nn.Linear(components * 3, 32)
        self.head = nn.Sequential(nn.LayerNorm(32), nn.Linear(32, len(FINGERS)))
        self.spatial = self.temporal = None
        if name in ("spatial", "spatiotemporal", "mixed_layout"):
            self.spatial = SpatialBlock(name == "mixed_layout", components)
        if name in ("temporal", "spatiotemporal", "mixed_layout"):
            self.temporal = TemporalBlock(components, context)
        bands = torch.zeros(3, context)
        for band, window in zip(bands, (slice(-3, None), slice(-9, -3), slice(None, -9)), strict=True):
            band[window] = 1. / len(band[window])
        self.register_buffer("bands", bands)

    def encode(self, history):
        x = self.spatial(history) if self.spatial is not None else history
        features = x.transpose(1, 2) @ self.bands.T
        if self.temporal is not None:
            features = features + self.temporal(x)
        return self.head[0](F.gelu(self.input_projection(features.flatten(1))))

    def forward(self, history):
        return self.head[1](self.encode(history))


class SpatialSelectiveRegressor(ForceRegressor):
    """Test the same local spatial block in front of a content-dependent temporal encoder."""

    def __init__(self, name, components, context=HISTORY):
        super().__init__("ssd", components, context)
        if name not in SELECTIVE_MODELS or components not in (len(ELECTRODES), len(DENSE_ELECTRODES)) or context != HISTORY:
            raise ValueError("Expected a selective encoder and 21 blocks of ordered RMS sites")
        self.spatial = SpatialBlock(False, components) if name == "spatial_selective_ssd" else None

    def encode(self, history):
        if self.spatial is not None:
            history = self.spatial(history)
        return super().encode(history)
