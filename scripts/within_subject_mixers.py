# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.3.5", "scipy==1.15.3", "wfdb==6.2.0", "torch==2.8.0", "mambapy==1.2.0", "transformers==4.56.2"]
# ///
"""Score the wearable architectures on the 256-electrode within-person paper folds."""

import argparse
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import numpy as np
import torch

from compare_models import histories, pca_histories, project
from evaluate_directional_calibration import OPPOSITE_PENALTY, fit_population_heads
from evaluate_finger_hybrid import DATA, OUTPUT as HYBRID, SEED
from evaluate_wearable import ALPHAS
from reproduce_random import FINGERS, TRIM, metrics, pca_from_training, session_trials
from result_io import save_csv
from sequence_models import EPOCHS, ForceRegressor, fit_sequence, predict_force
from spatiotemporal_force import GridForceRegressor, SpatialSelectiveRegressor
from wearable_decoder import DENSE_ELECTRODES, ForceDecoder, pool_histories
from within_subject_models import report_comparison


PCA_MODELS = ("multiscale_conv", "mamba2")
GRID_MODELS = ("temporal", "spatiotemporal", "selective_ssd", "spatial_selective_ssd")
MODELS = ("directional", "transformer", *PCA_MODELS, *GRID_MODELS)
OUTPUT = Path("results/within_subject_mixers.csv")


def scale_from_training(values):
    mean, sd = values.mean(axis=0), values.std(axis=0, ddof=1)
    sd[sd == 0] = 1
    return mean, sd


def directional_fits(bands, targets, train, alphas):
    x = np.concatenate([bands[i] for i in train])
    y = np.concatenate([targets[i] for i in train])
    mean, sd = scale_from_training(x)
    base = ForceDecoder(DENSE_ELECTRODES, mean, sd, np.zeros((x.shape[1], len(FINGERS))),
                        np.zeros(len(FINGERS)), 0.)
    for _, _, model, _ in fit_population_heads(base, x, y, (("anatomical", OPPOSITE_PENALTY),), alphas):
        yield model


def fit_directional(bands, targets):
    """Select alpha on the four training trials and refit the ten heads on all four."""
    ids = range(len(bands))
    errors = []
    for valid in ids:
        candidates = directional_fits(bands, targets, [i for i in ids if i != valid], ALPHAS)
        errors.append([metrics(m.predict(bands[valid]), targets[valid])[0].mean() for m in candidates])
    alpha = ALPHAS[np.argmin(np.mean(errors, axis=0))]
    model, = directional_fits(bands, targets, ids, [alpha])
    return alpha, model


def directional_predictions(rms, targets):
    bands = [pool_histories(histories(x)) for x in rms]
    for test in range(len(bands)):
        train = [i for i in range(len(bands)) if i != test]
        alpha, model = fit_directional([bands[i] for i in train], [targets[i] for i in train])
        yield alpha, model.predict(bands[test])


def rms_bands(features, trim):
    return pool_histories(histories(features[:, :len(DENSE_ELECTRODES)], trim=trim))


@dataclass
class TransformerDirectionalRidge:
    """Two same-wearer branches. Inputs use the benchmark's named 256-electrode feature order."""

    pca: tuple
    transformer: Callable
    directional: ForceDecoder

    @classmethod
    def fit(cls, trials, *, device="cpu"):
        trials = list(trials)
        if len(trials) != 4:
            raise ValueError("The within-person protocol trains on four trials from one wearer and day")
        features, targets = zip(*trials, strict=True)
        center, scale, axes = pca_from_training(features)
        pca = center, scale, np.ascontiguousarray(axes)
        train = [(pca_histories(x, pca, TRIM), y) for x, y in trials]
        mean, sd = scale_from_training(np.concatenate(targets))
        neural, _ = fit_sequence("transformer", train, None, mean, sd, SEED, device)
        _, ridge = fit_directional([rms_bands(x, TRIM) for x in features], targets)
        return cls(pca, partial(predict_force, neural, mean, sd), ridge)

    def predict(self, features):
        """Return signed %MVC from 21 or more consecutive feature blocks of a single trial."""
        neural = self.transformer(pca_histories(features, self.pca, 0))
        ridge = self.directional.predict(rms_bands(features, 0))
        return (neural + ridge) / 2


def scores(name, prediction, actual, tag, alpha):
    rmse, mae, r2 = metrics(prediction, actual)
    for i, finger in enumerate(FINGERS):
        yield dict(**tag, model=name, seed="" if name == "directional" else SEED,
                   epochs="" if name == "directional" else EPOCHS, ridge_alpha=alpha,
                   finger=finger, n_windows=len(actual), rmse_pct_mvc=rmse[i], mae_pct_mvc=mae[i], r2=r2[i])


def score_session(root, subject, session, models, device, archive):
    features, targets = session_trials(root, subject, session, electrodes=DENSE_ELECTRODES)
    # emg_features stores RMS first, in the requested physical electrode order.
    rms = [x[:, :len(DENSE_ELECTRODES)] for x in features]
    for test, (alpha, ridge) in enumerate(directional_predictions(rms, targets)):
        train = [i for i in range(len(features)) if i != test]
        actual = targets[test]
        tag = dict(subject=subject, session=session, test_trial=test + 1)
        mean, sd = scale_from_training(np.concatenate([targets[i] for i in train]))
        if "directional" in models:
            yield from scores("directional", ridge, actual, tag, alpha)
        if set(models).intersection(PCA_MODELS):
            pca = pca_from_training([features[i] for i in train])
            projected = project(dict(enumerate(zip(features, targets, strict=True))), pca)
            pca_inputs = [histories(x) for x, _ in projected.values()]
        if set(models).intersection(GRID_MODELS):
            center, scale = scale_from_training(np.concatenate([rms[i] for i in train]))
            grid_inputs = [histories(((x - center) / scale).astype(np.float32)) for x in rms]
        for name in models:
            if name == "directional":
                continue
            if name == "transformer":
                measured, prediction = archive[subject, session, test + 1]
                np.testing.assert_array_equal(measured, actual.astype(measured.dtype))
            else:
                if name in PCA_MODELS:
                    x, factory = pca_inputs, ForceRegressor
                else:
                    x = grid_inputs
                    factory = GridForceRegressor if name in ("temporal", "spatiotemporal") else SpatialSelectiveRegressor
                model, _ = fit_sequence(name, [(x[i], targets[i]) for i in train], None,
                                        mean, sd, SEED, device, model_factory=factory)
                prediction = predict_force(model, mean, sd, x[test])
            yield from scores(name, prediction, actual, tag, "")
            yield from scores(name + "_blend", (prediction + ridge) / 2, actual, tag, alpha)
        print(f"Scored participant {subject:02d}, day {session}, trial {test + 1}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--subjects", nargs="+", type=int, choices=range(1, 21), default=range(1, 21))
    parser.add_argument("--sessions", nargs="+", type=int, choices=(1, 2), default=(1, 2))
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"))
    args = parser.parse_args()
    device = args.device or ("cuda" if torch.cuda.is_available() else
                             "mps" if torch.backends.mps.is_available() else "cpu")
    torch.set_num_threads(1)
    archive = {}
    if "transformer" in args.models:
        with np.load(HYBRID / "expert_predictions.npz") as data:
            if int(data["seed"]) != SEED or tuple(data["fingers"]) != FINGERS:
                raise ValueError("Archived Transformer does not match benchmark seed and finger order")
            archive = dict(zip(map(tuple, data["keys"]), zip(data["measured"], data["transformer"], strict=True),
                               strict=True))
    rows = []
    for subject in sorted(set(args.subjects)):
        for session in sorted(set(args.sessions)):
            rows.extend(score_session(args.data, subject, session, list(dict.fromkeys(args.models)), device, archive))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    report_comparison(rows)
    save_csv(args.output, rows)
    print(f"Saved {len(rows)} trial–finger scores to {args.output}.")


if __name__ == "__main__":
    main()
