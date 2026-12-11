# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.3.5", "scipy==1.15.3", "wfdb==6.2.0", "torch==2.8.0", "mambapy==1.2.0"]
# ///
"""Train the population Transformer for sparse, new-wearer calibration on causal 16-site EMG."""

import argparse
import csv
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from evaluate_context_models import Observations, encode_windows, fit_profile
from evaluate_sparse_calibration import fit_pairs, scheduled_measurements
from evaluate_wearable import DATA, grouped_folds, load_session
from finger_hybrid import fir_fraction
from force_signal import EMG_HZ, FINGERS, HISTORY, WINDOW
from result_io import save_npz
from sequence_models import ForceRegressor, fit_sequence
from sparse_calibration import CalibrationModel, guarded_blocks, match_windows
from wearable_decoder import ELECTRODES, ForceDecoder, pool_histories

OUTPUT = Path("results/calibration_hybrid")
SEED = 17
BUDGETS = (0, 5, 25)
GATES = ("directional", "transformer", "equal", "shared", "finger", "amplitude", "personal")
UPDATE_RULES = ("half_update", "update_shared", "update_finger")
LEARNED_UPDATES = ("update_grid01", "update_continuous", "update_adaptive", "update_rotated")


class Features(NamedTuple):
    pooled: np.ndarray
    states: np.ndarray
    base: np.ndarray

    def take(self, rows):
        return Features(*(field[rows] for field in self))


class Support(NamedTuple):
    features: Features
    volts: np.ndarray
    ends: np.ndarray  # Exclusive raw-sample ends of the matched EMG histories.

    def take(self, rows):
        return Support(self.features.take(rows), self.volts[rows], self.ends[rows])


@dataclass
class WearableTransformer:
    network: ForceRegressor
    rms_mean: np.ndarray
    rms_sd: np.ndarray
    target_mean: np.ndarray
    target_sd: np.ndarray

    @classmethod
    def fit(cls, training, device):
        trials = [trial for session in training for trial in session]
        current = np.concatenate([trial.scored_x[:, -1] for trial in trials])
        rms_mean, rms_sd = current.mean(axis=0), current.std(axis=0)
        rms_sd[rms_sd == 0] = 1
        observed = np.concatenate([trial.scored_v for trial in trials])
        target_mean, target_sd = observed.mean(axis=0), observed.std(axis=0, ddof=1)
        target_sd[target_sd == 0] = 1
        pairs = [(((trial.scored_x - rms_mean) / rms_sd).astype(np.float32), trial.scored_v) for trial in trials]
        network, _ = fit_sequence("transformer", pairs, None, target_mean, target_sd, SEED, device)
        return cls(network, rms_mean, rms_sd, target_mean, target_sd)

    def encode(self, histories):
        standardized = (histories - self.rms_mean) / self.rms_sd
        states, base = encode_windows(self.network, standardized, self.target_mean, self.target_sd)
        return Features(pool_histories(histories), states, base)

    def save(self, path, train):
        state = {f"net.{k}": v.detach().cpu().numpy() for k, v in self.network.state_dict().items()}
        save_npz(path, train=train, seed=SEED, electrodes=ELECTRODES, rms_mean=self.rms_mean, rms_sd=self.rms_sd,
                 target_mean=self.target_mean, target_sd=self.target_sd, **state)

    @classmethod
    def load(cls, path, device="cpu"):
        with np.load(path) as data:
            if tuple(data["electrodes"]) != ELECTRODES or int(data["seed"]) != SEED:
                raise ValueError("Unexpected wearable electrode layout or training seed")
            network = ForceRegressor("transformer", len(ELECTRODES))
            network.load_state_dict({k[4:]: torch.from_numpy(data[k]) for k in data.files if k.startswith("net.")})
            return cls(network.to(device).eval(), data["rms_mean"], data["rms_sd"], data["target_mean"],
                       data["target_sd"]), tuple(data["train"])


def sparse_histories(trial, seconds):
    """Return the observed trial-1 histories, their five raw voltages and the matching sample ends."""
    samples, volts = scheduled_measurements(trial.force, seconds, 5)
    ends = (np.arange(len(trial.features)) + HISTORY) * WINDOW
    ids, volts = match_windows(ends, np.arange(len(ends)), samples, volts)
    return trial.features[ids], volts, ends[ids]


def sparse_support(encoder, trial, seconds):
    if seconds == 0:
        return None
    histories, volts, ends = sparse_histories(trial, seconds)
    return Support(encoder.encode(histories), volts, ends)


def head_update(support, target_sd, penalty):
    if support is None:
        return None
    x = support.features
    weights, bias = fit_profile("head", Observations(x.states, x.base, support.volts), target_sd, penalty)
    return np.vstack((weights, bias)) * target_sd


def neural_force(features, delta):
    return features.base if delta is None else features.base + features.states @ delta[:-1] + delta[-1]


@dataclass
class PersonalBranches:
    directional: ForceDecoder
    delta: np.ndarray | None

    @classmethod
    def fit(cls, model, support, target_sd, penalty):
        linear = model.base if support is None else fit_pairs(model, (support.features.pooled, support.volts))
        return cls(linear, head_update(support, target_sd, penalty))

    def predict(self, features):
        return self.directional.predict(features.pooled), neural_force(features, self.delta)


def heldout_branches(model, support, target_sd, penalty):
    for train, holdout in guarded_blocks(support.ends):
        features = support.features.take(holdout)
        branches = PersonalBranches.fit(model, support.take(train), target_sd, penalty)
        yield features, support.volts[holdout], *branches.predict(features)


def personal_fractions(model, support, target_sd, penalty, prior):
    """Update each validation-derived directional fraction on blocked out-of-fit personal predictions."""
    if support is None:
        return prior.copy()
    # Five unit-disagreement observations anchor each finger to its population mixing weight.
    cross = 5. * prior.copy()
    energy = np.full(len(FINGERS), 5.)
    for _, volts, linear, neural in heldout_branches(model, support, target_sd, penalty):
        contrast = (linear - neural) / target_sd
        cross += (contrast * ((volts - neural) / target_sd)).sum(axis=0)
        energy += (contrast**2).sum(axis=0)
    return np.clip(cross / energy, 0, 1)


def wearer_update_moments(model, support, target_sd, penalty):
    """Trial-1 least squares for alpha on guarded, out-of-fit personal corrections in volts."""
    cross, energy = np.zeros((2, len(FINGERS)))
    for features, volts, linear, neural in heldout_branches(model, support, target_sd, penalty):
        initial = .5 * (model.base.predict(features.pooled) + features.base)
        correction = .5 * (linear + neural) - initial
        cross += (correction * (volts - initial)).sum(axis=0)
        energy += (correction**2).sum(axis=0)
    return cross, energy


def adapt_update(prior, moments, wearer_mix):
    cross, energy = moments
    personal = np.divide(cross, energy, out=prior.copy(), where=energy > 0).clip(0., 1.)
    return prior + wearer_mix * (personal - prior)


def mix_force(linear, neural, fractions, target_sd):
    if np.ndim(fractions) == 3:
        # The original gate's 0, 10, 30 knots correspond to 0, 1, 3 training force SDs here.
        fractions = fir_fraction(10 * linear / target_sd, 10 * neural / target_sd, fractions)
    return fractions * linear + (1 - fractions) * neural


def gate_weights(name, rules, model, support, target_sd, penalty):
    if name == "personal":
        return personal_fractions(model, support, target_sd, penalty, rules["finger"])
    if name in ("directional", "transformer", "equal"):
        return {"directional": 1., "transformer": 0., "equal": .5}[name]
    return rules[name]


@dataclass
class HybridProfile:
    encoder: WearableTransformer
    branches: PersonalBranches
    fractions: float | np.ndarray
    population: ForceDecoder | None = None
    update_fraction: float | np.ndarray = 1.

    def predict(self, histories):
        """Predict five voltages for one RMS history or a batch of histories."""
        histories = np.asarray(histories)
        single = histories.ndim == 2
        x = self.encoder.encode(histories[None] if single else histories)
        linear, neural = self.branches.predict(x)
        estimate = mix_force(linear, neural, self.fractions, self.encoder.target_sd)
        if self.population is not None:
            initial = .5 * (self.population.predict(x.pooled) + x.base)
            estimate = initial + self.update_fraction * (estimate - initial)
        return estimate[0] if single else estimate


def calibrate_hybrid(directory, fold, seconds, histories, volts, ends, *, device="cpu", gate="selected"):
    """Fit a released fold model using aligned sparse trial-1 pairs and their EMG sample ends."""
    directory = Path(directory)
    if seconds not in BUDGETS or gate not in (*GATES, *UPDATE_RULES, *LEARNED_UPDATES, "selected"):
        raise ValueError("Unknown calibration budget or gate")
    histories, volts, ends = map(np.asarray, (histories, volts, ends))
    if (ends.ndim != 1 or ends.dtype.kind not in "iu" or np.any(ends[1:] <= ends[:-1])
            or histories.shape != (len(ends), HISTORY, len(ELECTRODES)) or volts.shape != (len(ends), len(FINGERS))
            or (seconds > 0 and not len(ends)) or len(ends) > seconds * 5
            or np.any((ends < HISTORY * WINDOW) | (ends > seconds * EMG_HZ))
            or not np.isfinite(volts).all() or not np.isfinite(histories).all()):
        raise ValueError("Expected aligned readings and increasing EMG sample ends within the calibration budget")
    encoder, _ = WearableTransformer.load(directory / f"encoder_{fold}.npz", device)
    model = CalibrationModel.load(directory / f"directional_{fold}.npz")
    with np.load(directory / f"gates_{fold}.npz") as settings:
        i = list(settings["budgets"]).index(seconds)
        penalty = settings["head_penalty"][i]
        if gate == "selected":
            gate = str(settings["selected"][i])
        rules = {name: settings[name][i] for name in ("shared", "finger", "amplitude")}
        update_fraction = settings[gate][i] if gate in ("update_shared", "update_finger") else .5
    support = Support(encoder.encode(histories), volts, ends) if len(ends) else None
    branches = PersonalBranches.fit(model, support, encoder.target_sd, penalty)
    if gate in LEARNED_UPDATES:
        update_fraction = np.zeros(len(FINGERS))
        if seconds:
            with (directory / "update_weights.csv").open() as stream:
                rows = {r["finger"]: r for r in csv.DictReader(stream)
                        if int(r["fold"]) == fold and int(r["calibration_s"]) == seconds}
            column = "update_continuous" if gate == "update_adaptive" else gate
            update_fraction = np.array([float(rows[f][column]) for f in FINGERS])
            if gate == "update_adaptive":
                moments = wearer_update_moments(model, support, encoder.target_sd, penalty)
                update_fraction = adapt_update(update_fraction, moments, float(rows[FINGERS[0]]["wearer_mix"]))
        return HybridProfile(encoder, branches, .5, model.base, update_fraction)
    if gate in UPDATE_RULES:
        return HybridProfile(encoder, branches, .5, model.base, update_fraction)
    fractions = gate_weights(gate, rules, model, support, encoder.target_sd, penalty)
    return HybridProfile(encoder, branches, fractions)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"))
    args = parser.parse_args()
    device = args.device or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    args.output.mkdir(parents=True, exist_ok=True)

    @cache
    def day_one(person):
        return load_session(args.data, person, 1, ELECTRODES, ordered=True)

    for fold, (train, _, _) in enumerate(grouped_folds(), 1):
        model = WearableTransformer.fit([day_one(s) for s in train], device)
        model.save(args.output / f"encoder_{fold}.npz", train)
        print(f"Trained fold {fold} on day-one participants {train}.", flush=True)


if __name__ == "__main__":
    main()
