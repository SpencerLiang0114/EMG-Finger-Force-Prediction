"""Causal endpoint encoders for 21-block wearable EMG histories."""

import torch
from torch import nn
from torch.nn import functional as F


class WindowMamba2(nn.Module):
    """Evaluate the two reference Mamba-2 blocks as dense causal SSD on a single short window."""

    def __init__(self, width, context):
        super().__init__()
        from transformers import Mamba2Config, Mamba2Model

        config = Mamba2Config(hidden_size=width, num_hidden_layers=2, expand=2, num_heads=4,
                              head_dim=width // 2, state_size=16, n_groups=1, conv_kernel=4,
                              chunk_size=context, vocab_size=1, use_cache=False)
        self.blocks = Mamba2Model(config).layers
        self.register_buffer("future", torch.ones(context, context, dtype=torch.bool).triu(1), persistent=False)

    def forward(self, tokens):
        length = tokens.shape[1]
        for block in self.blocks:
            m = block.mixer
            gated = m.in_proj(block.norm(tokens))
            gate, xbc, step = gated.split((m.intermediate_size, m.conv_dim, m.num_heads), dim=-1)
            # Evaluate the causal depthwise kernel directly on its four taps.
            taps = F.pad(xbc, (0, 0, m.conv_kernel_size - 1, 0)).unfold(1, m.conv_kernel_size, 1)
            filtered = m.act((taps * m.conv1d.weight[:, 0]).sum(-1) + m.conv1d.bias)
            x, writes, reads = filtered.split((m.intermediate_size, m.ssm_state_size, m.ssm_state_size), dim=-1)
            x = x.unflatten(-1, (m.num_heads, m.head_dim)).transpose(1, 2)
            dt = F.softplus(step + m.dt_bias).transpose(1, 2)
            log_decay = (-dt * m.A_log.exp()[:, None]).cumsum(-1)
            decay = (log_decay.unsqueeze(-1) - log_decay.unsqueeze(-2)).masked_fill(
                self.future[:length, :length], -torch.inf).exp()
            coefficients = (reads @ writes.transpose(1, 2)).unsqueeze(1) * decay
            states = coefficients @ (x * dt.unsqueeze(-1)) + x * m.D[:, None, None]
            mixed = m.norm(states.transpose(1, 2).flatten(-2), gate)
            tokens = tokens + m.out_proj(mixed)
        return tokens


class MultiscaleConv(nn.Module):
    """Evaluate parallel causal convolutions only at the requested endpoint."""

    def __init__(self, width):
        super().__init__()
        self.bottleneck = nn.Linear(width, 8)
        self.lengths = (3, 9, 21)
        self.filters = nn.ModuleList(nn.Linear(k * 8, 16) for k in self.lengths)
        self.out = nn.Linear(48, width)

    def forward(self, tokens):
        x = self.bottleneck(tokens)
        branches = [layer(x[:, -k:].flatten(1)) for k, layer in zip(self.lengths, self.filters, strict=True)]
        return tokens[:, -1] + self.out(F.gelu(torch.cat(branches, dim=-1)))


def ssm_endpoint(values, writes, read, dt, rate, mix=None, angles=None):
    """Contract the zero-initialized recurrence directly at the last sample."""
    # Source i is transported by transitions i+1 through T, excluding its own transition.
    elapsed = dt.cumsum(1)
    decay = torch.exp(-(elapsed[:, -1:] - elapsed) * rate)
    if mix is None:
        mass = dt
    else:
        # A source contributes at its own tick and as the previous source at the next tick.
        next_mass = (1 - mix[:, 1:]) * dt[:, 1:]
        mass = mix * dt + F.pad(next_mass, (0, 0, 0, 1))
        phase = angles.cumsum(1)
        phase = phase[:, -1:] - phase
        a, b = writes.unflatten(-1, (-1, 2)).unbind(-1)
        cosine, sine = phase.cos(), phase.sin()
        writes = torch.stack((a * cosine - b * sine, a * sine + b * cosine), -1).flatten(-2)
    response = (writes * read[:, None]).sum(-1)
    return ((decay * mass * response)[..., None] * values).sum(1)


class SelectiveStateSpace(nn.Module):
    """Single compact SSD block, optionally with a rotating state and trapezoidal input."""

    def __init__(self, width, *, rotating):
        super().__init__()
        self.heads, self.state = 4, 4
        self.rotating = rotating
        self.values = nn.Linear(width, width)
        self.writes = nn.Linear(width, self.heads * self.state)
        self.read = nn.Linear(width, self.heads * self.state)
        self.step = nn.Linear(width, self.heads)
        nn.init.constant_(self.step.bias, -1.5)
        self.log_rate = nn.Parameter(torch.zeros(self.heads))
        if rotating:
            self.mix = nn.Linear(width, self.heads)
            self.frequency = nn.Linear(width, self.heads * (self.state // 2))
        self.gate = nn.Linear(width, width)
        self.out = nn.Linear(width, width)

    def forward(self, tokens):
        last = tokens[:, -1]
        values = self.values(tokens).unflatten(-1, (self.heads, -1))
        writes = self.writes(tokens).unflatten(-1, (self.heads, self.state))
        read = self.read(last).unflatten(-1, (self.heads, self.state))
        dt = F.softplus(self.step(tokens))
        mix = angles = None
        if self.rotating:
            mix = self.mix(tokens).sigmoid()
            angles = self.frequency(tokens).unflatten(-1, (self.heads, -1)) * dt[..., None]
        state = ssm_endpoint(values, writes, read, dt, self.log_rate.exp(), mix, angles)
        return last + self.out((state + values[:, -1]).flatten(1) * F.silu(self.gate(last)))
