"""Causal, fixed-history neural regressors for finger-force prediction."""

from copy import deepcopy
from functools import partial

import numpy as np
import torch
from mambapy.mamba import Mamba, MambaConfig
from torch import nn

from reproduce_random import FINGERS, HISTORY
from temporal_mixers import MultiscaleConv, SelectiveStateSpace, WindowMamba2


BATCH = 128
EPOCHS = 15
STRIDE = 5
SEQUENCE_MODELS = ("mamba", "transformer", "rnn", "lstm", "cnn", "cnn_lstm")
ENDPOINT_MODELS = ("multiscale_conv", "ssd", "rotating_ssm")


class CausalConvBlock(nn.Module):
    """Five-tap residual temporal convolution on oldest-to-newest tokens."""

    def __init__(self, dilation):
        super().__init__()
        self.filter = nn.Sequential(
            nn.ConstantPad1d((4 * dilation, 0), 0.0),
            nn.Conv1d(64, 64, kernel_size=5, dilation=dilation),
            nn.GELU(),
        )

    def forward(self, tokens):
        return tokens + self.filter(tokens.transpose(1, 2)).transpose(1, 2)


class ForceRegressor(nn.Module):
    def __init__(self, name, components, context=HISTORY):
        super().__init__()
        self.name = name
        self.input_projection = nn.Linear(components, 64)
        if name == "mamba":
            self.encoder = Mamba(MambaConfig(d_model=64, n_layers=2, d_state=16,
                                             d_conv=4, expand_factor=2))
        elif name == "mamba2":
            self.encoder = WindowMamba2(64, context)
        elif name == "transformer":
            self.positions = nn.Parameter(torch.empty(context, 64))
            nn.init.normal_(self.positions, std=0.02)
            self.encoder = nn.ModuleList([
                nn.TransformerEncoderLayer(64, 4, 128, dropout=0.1, activation="gelu",
                                           batch_first=True, norm_first=True) for _ in range(2)
            ])
            self.register_buffer("mask", torch.ones(context, context, dtype=torch.bool).triu(1))
        elif name in ("rnn", "lstm", "cnn_lstm"):
            if name == "cnn_lstm":
                self.local = CausalConvBlock(dilation=1)
            recurrent = nn.RNN if name == "rnn" else nn.LSTM
            self.encoder = recurrent(64, 64, batch_first=True)
        elif name == "cnn":
            # The last output covers 1 + 4 + 4*4 = 21 consecutive blocks.
            self.encoder = nn.Sequential(CausalConvBlock(dilation=1), CausalConvBlock(dilation=4))
        elif name == "multiscale_conv":
            if context < 21:
                raise ValueError("Multiscale endpoint convolution needs at least 21 blocks")
            self.encoder = MultiscaleConv(64)
        elif name in ("ssd", "rotating_ssm"):
            self.encoder = SelectiveStateSpace(64, rotating=name == "rotating_ssm")
        else:
            raise ValueError(f"Unknown sequence model: {name}")
        self.head = nn.Sequential(nn.LayerNorm(64), nn.Linear(64, len(FINGERS)))

    def encode(self, history):
        tokens = self.input_projection(history)
        if self.name in ENDPOINT_MODELS:
            return self.head[0](self.encoder(tokens))
        if self.name == "transformer":
            tokens = tokens + self.positions
            for layer in self.encoder:
                tokens = layer(tokens, src_mask=self.mask)
        elif self.name in ("rnn", "lstm", "cnn_lstm"):
            if self.name == "cnn_lstm":
                tokens = self.local(tokens)
            tokens, _ = self.encoder(tokens)
        else:
            tokens = self.encoder(tokens)
        return self.head[0](tokens[:, -1])

    def forward(self, history):
        return self.head[1](self.encode(history))


@torch.inference_mode()
def predict_force(model, mean, sd, windows):
    """Return force in the same units as the training targets."""
    device = model.input_projection.weight.device
    predictions = []
    for start in range(0, len(windows), BATCH):
        batch = torch.from_numpy(windows[start:start + BATCH].astype(np.float32)).to(device)
        predictions.append(model(batch).cpu().numpy())
    return np.concatenate(predictions) * sd + mean


predict_volts = predict_force  # Cross-user models predict transducer voltages.


def fit_sequence(name, train, validate, mean, sd, seed, device, *, model_factory=ForceRegressor):
    """Use the final epoch for a fixed schedule, or select a checkpoint with validate."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    context, components = train[0][0].shape[1:]
    model = model_factory(name, components, context).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
    predict = partial(predict_force, model, mean, sd)
    best_score = np.inf
    for epoch in range(1, EPOCHS + 1):
        # Rotate offsets through overlapping histories to visit every training label.
        offset = (epoch - 1) % STRIDE
        inputs = np.concatenate([x[offset::STRIDE] for x, _ in train], dtype=np.float32)
        targets = np.concatenate([y[offset::STRIDE] for _, y in train])
        targets = ((targets - mean) / sd).astype(np.float32)
        order = rng.permutation(len(targets))
        model.train()
        for start in range(0, len(order), BATCH):
            ids = order[start:start + BATCH]
            x = torch.from_numpy(inputs[ids]).to(device)
            y = torch.from_numpy(targets[ids]).to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.mse_loss(model(x), y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        model.eval()
        if validate is None:
            continue
        score = validate(predict)
        if not np.isfinite(score):
            raise ValueError(f"Nonfinite validation error for {name}, seed {seed}, epoch {epoch}")
        if score < best_score:
            best_score, best_epoch, best_state = score, epoch, deepcopy(model.state_dict())
        print(f"{name} seed {seed}, epoch {epoch:2d}, validation {score:.6f} V", flush=True)
    if validate is None:
        return model, EPOCHS
    model.load_state_dict(best_state)
    return model, best_epoch
