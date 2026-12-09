"""Force-response metrics on aligned, signed %MVC reference and prediction traces."""

import numpy as np

from force_signal import EMG_HZ, WINDOW


def runs(mask):
    boundaries = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return boundaries.reshape(-1, 2)


def force_response(reference, prediction):
    """Match sustained 5% MVC crossings after rest, and measure force within each contraction."""
    rest = np.abs(reference) <= 2
    quiet = runs(rest)
    quiet_ends = quiet[quiet[:, 1] - quiet[:, 0] >= 3, 1]
    events, crossings = [], []
    for sign in (-1, 1):
        for start, stop in runs(sign * reference >= 5):
            if stop - start >= 3:
                events.append((start, stop, sign))
        for start, stop in runs(sign * prediction >= 5):
            if start > 0 and stop - start >= 3:
                crossings.append((start, sign))
    # Require a new sustained rest for each event and a transition out of it within 0.5 s.
    last_onset = -1
    previous_crossing = -1
    errors, delays = [], []
    for start, stop, sign in sorted(events):
        i = np.searchsorted(quiet_ends, start, side="right") - 1
        if i < 0 or quiet_ends[i] <= last_onset or start - quiet_ends[i] > 25:
            continue
        last_onset = start
        peak = np.max(sign * reference[start:stop])
        estimate = max(0, np.max(sign * prediction[start:stop]))
        errors.append(peak - estimate)
        # Match the nearest same-direction transition, allowing 0.25 s lead and 0.5 s lag.
        eligible = [t for t, direction in crossings if direction == sign and t > previous_crossing
                    and -12 <= t - start <= 25 and t < stop]
        if eligible:
            match = min(eligible, key=lambda t: (abs(t - start), t))
            previous_crossing = match
            delays.append((match - start) * WINDOW / EMG_HZ * 1000)
    return dict(rest_windows=int(rest.sum()), rest_abs_sum_pct_mvc=np.abs(prediction[rest]).sum(),
                onsets=len(errors), detected_onsets=len(delays), delay_sum_ms=sum(delays),
                peak_attenuation_sum_pct_mvc=sum(errors))
