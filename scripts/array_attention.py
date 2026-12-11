"""Softmax attention over the four array contributions to a directional force decoder."""

from typing import NamedTuple

import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax

from force_signal import FINGERS
from wearable_decoder import GRIDS


class ArrayFeatures(NamedTuple):
    activity: np.ndarray       # time × array, from the most recent RMS band
    contribution: np.ndarray   # time × finger × direction (flex, ext) × array
    bias: np.ndarray           # time × finger × direction


def electrode_groups(electrodes, *, mixed=False):
    groups = np.array([GRIDS.index(name.split("-")[0]) for name in electrodes])
    if mixed:
        # Put equally many electrodes from each physical grid in every control group.
        rng = np.random.default_rng(17)
        ids = groups.copy()
        for g in range(len(GRIDS)):
            channels = rng.permutation(np.flatnonzero(groups == g))
            ids[channels] = np.arange(len(channels)) % len(GRIDS)
        return ids
    return groups


def array_features(model, features, groups):
    z = (features - model.mean) / model.scale
    array_columns = np.tile(groups, z.shape[1] // len(groups))
    parts = []
    activity = []
    for g in range(len(GRIDS)):
        keep = array_columns == g
        parts.append(z[:, keep] @ model.weights[keep])
        activity.append(z[:, :len(groups)][:, groups == g].mean(axis=1))
    values = np.stack(parts, axis=-1).reshape(len(z), 2, len(FINGERS), len(GRIDS)).swapaxes(1, 2)
    bias = np.broadcast_to(model.bias.reshape(2, len(FINGERS)).T, values.shape[:-1])
    return ArrayFeatures(np.tanh(np.column_stack(activity)), values, bias)


def gate_design(features, dynamic):
    ones = np.ones((len(features.activity), 1))
    return np.column_stack((ones, features.activity)) if dynamic else ones


def gated_heads(design, features, coefficients):
    logits = (design @ coefficients.reshape(len(coefficients), -1)).reshape(
        len(design), coefficients.shape[1], len(GRIDS))
    shares = softmax(logits, axis=-1)
    weighted = (features.contribution * (len(GRIDS) * shares[:, :, None, :])).sum(axis=-1)
    return features.bias + weighted, shares


def signed_force(heads):
    flex, ext = np.moveaxis(np.maximum(heads, 0), -1, 0)
    return ext - flex


def gate_loss(coefficients, shape, design, features, target, scale):
    coef = coefficients.reshape(shape)
    heads, shares = gated_heads(design, features, coef)
    error = (signed_force(heads) - target) / scale
    # Shrink every gate toward equal array multipliers. Average over fingers for either sharing rule.
    penalty = 0.02 / shape[1]
    loss = np.mean(error**2) + penalty * np.sum(coef**2)
    d_force = (2. / error.size) * error / scale
    d_heads = d_force[:, :, None] * (heads > 0) * np.array([-1., 1.])
    d_shares = len(GRIDS) * np.einsum("tfd,tfda->tfa", d_heads, features.contribution)
    if shape[1] == 1:
        d_shares = d_shares.sum(axis=1, keepdims=True)
    d_logits = shares * (d_shares - (shares * d_shares).sum(axis=-1, keepdims=True))
    gradient = (design.T @ d_logits.reshape(len(design), -1)).reshape(shape) + 2 * penalty * coef
    return loss, gradient.ravel()


def fit_gate(features, target, scale, *, dynamic, per_finger):
    design = gate_design(features, dynamic)
    shape = (design.shape[1], len(FINGERS) if per_finger else 1, len(GRIDS))
    result = minimize(gate_loss, np.zeros(shape).ravel(), args=(shape, design, features, target, scale),
                      jac=True, method="L-BFGS-B", options={"maxiter": 1000, "maxls": 50, "ftol": 1e-10})
    if not result.success:
        raise RuntimeError(f"Array attention fit failed: {result.message}")
    return result.x.reshape(shape)
