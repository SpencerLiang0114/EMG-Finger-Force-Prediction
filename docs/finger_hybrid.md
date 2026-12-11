# A per-finger FIR–Transformer hybrid

This study documents the earlier learned FIR–Transformer blend. The featured 256-electrode model now averages the Transformer with directional ridge and scored **6.3577% MVC RMSE** after population pretraining and personal fine-tuning, evaluated on the same 200 held-out trials. [Current model](within_subject_mixers.md)

The hybrid achieved **7.0848% MVC RMSE** across 200 held-out HySER Random trials. Relative to the Transformer, error fell **4.34%** overall and the mean improved for each finger. The paired reduction was **0.322 MVC points** with a 95% participant-bootstrap interval of **0.238–0.412**. The little finger had the largest absolute reduction and remained the hardest to predict. [Paired comparisons](../results/within_subject_hybrid/paired.csv)

| Mean held-out RMSE (%MVC) | Thumb | Index | Middle | Ring | Little | All |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FIR | 8.026 | 8.630 | 7.592 | 7.234 | 11.391 | 8.5745 |
| Transformer | 6.453 | 7.285 | 6.447 | 6.534 | 10.313 | 7.4065 |
| Equal blend | 6.731 | 7.277 | 6.255 | 6.250 | 10.113 | 7.3252 |
| One learned weight for the hand | 6.456 | 7.089 | 6.133 | 6.206 | 10.012 | 7.1792 |
| One learned weight per finger | 6.408 | 7.092 | 6.136 | 6.208 | 10.014 | 7.1718 |
| **Force-dependent weight per finger** | **6.363** | **7.029** | **6.057** | **6.134** | **9.841** | **7.0848** |

A 50/50 blend raised thumb RMSE. Learning a single weight for the hand gave most of the improvement over the Transformer. Allowing each finger’s weight to vary with the predictions gained another 0.087 points over a constant per-finger blend, with a paired 95% interval of 0.062–0.116. All 20 participants improved on that constant blend. The adaptive gate’s average FIR share was 18% for the thumb, 26% for the index, 30% for the middle, 36% for the ring and 33% for the little finger. [Trial scores, MAE and R²](../results/within_subject_hybrid/scores.csv)

![Participant-level change in RMSE for each finger and the learned FIR fractions at nine pairs of predicted force magnitudes](../results/within_subject_hybrid/finger_hybrid.png)

## Where each model won

- **When FIR was originally better**, the hybrid beat the Transformer on 279 of those 280 trial–finger pairs and beat FIR itself on 142. Across all 1,000 pairs, it beat the Transformer on 713 and both individual branches on 576.
- **Across wearers**, the hybrid lowered hand-average error for 19 of 20 participants against the Transformer and all 20 against FIR. Participant 09’s hand-average error increased by 0.037 MVC points. Their ring-finger RMSE rose from 6.15 to 7.16. In the within-person trace for participant 18, day 1, trial 2, the little finger scored 13.21 with the Transformer, 12.87 with the hybrid and 11.58 with FIR.
- **For the worst finger on each trial**, mean RMSE fell from 14.25 with FIR and 12.21 with the Transformer to 11.73 with the hybrid. The paired reduction against the Transformer was 0.48 points [0.23, 0.79]. [Paired comparisons](../results/within_subject_hybrid/paired.csv)
- **With one gate frozen across six wearers**, training the gate on participants 01–14 gave 8.13% MVC on participants 15–20, compared with 8.53 for the Transformer and 9.68 for FIR. All six people improved on the Transformer for each finger when averaging their ten trials. [Fixed-gate comparisons](../results/within_subject_hybrid/paired.csv)

The largest gains occurred at lower measured forces. The table pools timestamps within each participant, finger and magnitude band, then averages the 100 participant–finger RMSEs in that band. At or above 30% MVC, the hybrid increased thumb error from 19.10 to 19.77 and little-finger error from 22.87 to 23.81 relative to the Transformer. [Errors by force magnitude](../results/within_subject_hybrid/force_bands.csv)

| Absolute measured force | Finger–timestamps | FIR | Transformer | Hybrid |
| --- | ---: | ---: | ---: | ---: |
| Below 10% MVC | 714,766 | 7.29 | 6.07 | 5.52 |
| 10 to below 30% MVC | 266,068 | 10.01 | 8.78 | 8.67 |
| At least 30% MVC | 79,166 | 17.89 | 16.36 | 16.31 |

## Architecture

The FIR and causal Transformer each predict five signed fingertip forces in percent of maximum voluntary contraction (%MVC). Both use HySER’s preprocessed 256-channel EMG, the same 200-component PCA and the same 21-block history, about 410 ms. The FIR applies fixed linear coefficients to the history. The Transformer uses two causal attention layers. [Standalone models and preprocessing](reproduction.md#within-subject-neural-comparison)

At each timestamp, finger $f$ receives the prediction $w_f F_f + (1-w_f)T_f$, where $F_f$ and $T_f$ are the two signed estimates. Each finger has a 3 × 3 table of FIR weights. The row comes from the magnitude of the FIR prediction and the column from the magnitude of the Transformer prediction. Both axes have knots at 0, 10 and 30% MVC. Bilinear interpolation makes the weight change continuously between knots. Magnitudes above 30 use the edge weight. The weighted sum uses the original signed forces, including values above 30% MVC. The 45 weights lie between zero and one. [Model and inference API](../scripts/finger_hybrid.py)

## How the recordings were held out

1. For each person and session, fit feature scaling, PCA and both branches on four Random trials. Predict the fifth trial. Rotate through all five trials, both sessions and all 20 people. Each branch produces predictions for the same 1,060 timestamps on each of 200 trials. The Transformer uses seed 17 and the original fixed 15-epoch schedule.
2. To fit a gate for a scored person, use only the other 19 participants’ held-out branch predictions and measured forces. This gives the gate examples of the errors the branches make on recordings outside their own training data. Both sessions of the scored wearer are excluded from gate fitting. The branches still get four labeled trials from that wearer in the same session.
3. Fit the tables to minimize the mean of the individual trial–finger RMSEs. Each finger has its own objective. The optimizer smooths the RMSE at zero on a scale of 0.00001% MVC. Uncertainty intervals resample participants with all their scored trials together, holding predictions fixed, using 20,000 paired bootstrap draws and seed 17. The per-finger intervals are pointwise. A separate check fits one gate on participants 01–14 and applies it to participants 15–20 in the same cohort. [Evaluation runner](../scripts/evaluate_finger_hybrid.py)

The float32 prediction archive reproduces all 2,000 standalone trial–finger RMSEs to within 0.00000023 MVC points. The hybrid’s mean trial–finger MAE was 5.408% MVC and its mean R² was 0.465, compared with 5.655 and 0.387 for the Transformer. A second fit from the archive produced byte-identical scores, paired comparisons, force-band results and weights. An independent bilinear interpolator reproduced all 1,000 hybrid RMSEs from the saved gates. [Reconstruction test](../tests/test_finger_hybrid.py)

## Reproduce and predict

Refit the gates, repeat both evaluations and regenerate the figure from the bundled branch predictions.

```sh
uv run --python 3.12 scripts/evaluate_finger_hybrid.py --score-only
uv run --python 3.12 scripts/report_finger_hybrid.py
```

For a full refit from the HySER recordings, run the following commands. The reported neural fits used PyTorch’s Metal backend on an Apple M5 Pro.

```sh
bash scripts/download_hyser.sh --paper
uv run --python 3.12 scripts/evaluate_finger_hybrid.py
```

This example predicts participant 18’s second trial using their four other trials and the gate fitted on the other 19 participants. Run it with the evaluator’s dependencies and `PYTHONPATH=scripts`.

```python
from pathlib import Path
import numpy as np
from finger_hybrid import FIRTransformer
from reproduce_random import TRIM, session_trials

features, targets = session_trials(Path("data/hyser/2.0.0"), 18, 1)
model = FIRTransformer.fit([(features[i], targets[i]) for i in (0, 2, 3, 4)], device="mps")
with np.load("results/within_subject_hybrid/gates.npz") as gates:
    index = list(gates["held_out_subjects"]).index(18)
    predicted = model.predict(features[1][TRIM:-TRIM], gates["held_out_tables"][index])
```

`predict` accepts 21 or more consecutive feature blocks from one trial. Each output uses the preceding 20 blocks and the current one. For a new wearer with labeled branch-training trials, use `deployment_table`, fitted on all 20 benchmark participants. The archive also includes `fixed_table`, the single gate tested on participants 15–20. [Fitted weights](../results/within_subject_hybrid/gates.npz) · [Held-out branch predictions and measurements](../results/within_subject_hybrid/expert_predictions.npz)
