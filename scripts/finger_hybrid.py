"""Within-person FIR and Transformer experts with a force-dependent gate per finger."""

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial

import numpy as np
from scipy.optimize import minimize

from force_signal import FINGERS
from reproduce_random import TRIM, pca_from_training


KNOTS = (0., 10., 30.)  # Absolute predicted force in %MVC on each expert's axis.


def _histories(features, pca, trim):
    from compare_models import histories

    mean, sd, axes = pca
    return histories(((features - mean) / sd) @ axes, trim=trim)


@dataclass
class FIRTransformer:
    pca: tuple
    fir: Callable
    transformer: Callable

    @classmethod
    def fit(cls, trials, *, device="cpu", seed=17):
        """Fit both branches on (full trial EMG features, benchmark-aligned %MVC targets) pairs."""
        from compare_models import fit_linear
        from sequence_models import fit_sequence, predict_force

        trials = list(trials)
        mean, sd, axes = pca_from_training([features for features, _ in trials])
        pca = (mean, sd, np.ascontiguousarray(axes))
        train = [(_histories(features, pca, TRIM), y) for features, y in trials]
        observed = np.concatenate([y for _, y in train])
        target_mean, target_sd = observed.mean(axis=0), observed.std(axis=0, ddof=1)
        target_sd[target_sd == 0] = 1
        _, _, _, _, fir = next(fit_linear(("fir",), train, None))
        model, _ = fit_sequence("transformer", train, None, target_mean, target_sd, seed, device)
        return cls(pca, fir, partial(predict_force, model, target_mean, target_sd))

    def predict_experts(self, features):
        """Predict from 21 or more consecutive EMG feature blocks of one trial."""
        x = _histories(features, self.pca, trim=0)
        return self.fir(x), self.transformer(x)

    def predict(self, features, table):
        fir, transformer = self.predict_experts(features)
        return predict_hybrid(fir, transformer, table)


def _amplitude_basis(force):
    magnitude = np.abs(force)
    low, middle, high = KNOTS
    quiet = np.clip((middle - magnitude) / (middle - low), 0, 1)
    strong = np.clip((magnitude - middle) / (high - middle), 0, 1)
    return np.stack((quiet, 1 - quiet - strong, strong), axis=-1)


def _basis(fir, transformer):
    return _amplitude_basis(fir)[..., :, None] * _amplitude_basis(transformer)[..., None, :]


def fir_fraction(fir, transformer, table):
    """Bilinearly interpolate the FIR fraction from the two current predicted magnitudes."""
    fir, transformer = np.asarray(fir), np.asarray(transformer)
    if fir.shape != transformer.shape or fir.shape[-1:] != (len(FINGERS),):
        raise ValueError("Expected aligned FIR and Transformer predictions ending in five fingers")
    table = np.asarray(table)
    if table.shape != (len(FINGERS), len(KNOTS), len(KNOTS)) or not np.all((0 <= table) & (table <= 1)):
        raise ValueError("Expected a 5 × 3 × 3 table of FIR fractions between zero and one")
    return np.einsum("...fij,fij->...f", _basis(fir, transformer), table)


def predict_hybrid(fir, transformer, table):
    """Combine signed predictions for one timestamp or a batch using a fitted table."""
    fraction = fir_fraction(fir, transformer, table)
    return fraction * fir + (1 - fraction) * transformer


def trial_moments(measured, fir, transformer, *, adaptive):
    """Each trial/finger Gram matrix gives its exact MSE for any set of mixture weights."""
    measured, fir, transformer = (np.asarray(a, dtype=np.float64) for a in (measured, fir, transformer))
    if measured.shape != fir.shape or fir.shape != transformer.shape or fir.ndim != 3:
        raise ValueError("Expected matching trial × timestamp × finger arrays")
    difference = (fir - transformer)[..., None]
    if adaptive:
        difference = difference * _basis(fir, transformer).reshape(*fir.shape, -1)
    # For weights w the error is (Transformer - measured) + design @ w.
    design = np.concatenate(((transformer - measured)[..., None], difference), axis=-1)
    design = design.swapaxes(1, 2)
    return (design.swapaxes(-1, -2) @ design) / measured.shape[1]


def _fit_weights(moments):
    def loss_and_gradient(weights):
        coefficients = np.r_[1., weights]
        products = moments @ coefficients
        # Smooth the derivative at an exactly fitted trial by at most 0.00001 %MVC.
        rmse = np.sqrt(np.maximum(products @ coefficients, 0.) + 1e-10)
        slopes = products[:, 1:] / rmse[:, None]
        return rmse.mean(), slopes.mean(axis=0)

    size = moments.shape[-1] - 1
    solution = minimize(loss_and_gradient, np.full(size, 0.5), method="L-BFGS-B", jac=True,
                        bounds=[(0., 1.)] * size, options=dict(ftol=1e-12, gtol=1e-8, maxiter=500, maxls=50))
    if not solution.success:
        raise RuntimeError(f"Could not fit hybrid weights: {solution.message}")
    return solution.x


def fit_gate(adaptive):
    return np.stack([_fit_weights(x).reshape(len(KNOTS), len(KNOTS)) for x in adaptive.swapaxes(0, 1)])


def fit_tables(constant, adaptive):
    """Fit one shared fraction, five finger-specific fractions and five adaptive tables."""
    shared = _fit_weights(constant.reshape(-1, 2, 2))[0]
    finger = np.array([_fit_weights(x)[0] for x in constant.swapaxes(0, 1)])
    return shared, finger, fit_gate(adaptive)
