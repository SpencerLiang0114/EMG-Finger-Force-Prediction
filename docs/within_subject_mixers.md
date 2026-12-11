# Transformer + directional ridge for within-person force prediction

The 50/50 blend of a population-pretrained Transformer and personal directional ridge scored **6.3577% MVC RMSE** on the 200 held-out trials. Training the Transformer only on four same-day trials gave 6.6184. Pretraining followed by personal fine-tuning lowered all 20 participant means and each of the five finger means. The reduction was 0.2606 MVC points (3.94%, participant-paired 95% interval 0.1930–0.3307). [All six training schedules](training_strategies.md) · [Trial and finger scores](../results/directional_transfer/within_scores.csv)

| Model | Standalone RMSE (% MVC) | 50/50 with directional ridge |
|---|---:|---:|
| Directional ridge | **6.8569** | — |
| Pretrained and fine-tuned Transformer | 6.9528 | **6.3577** |
| Personal-only Transformer | 7.4065 | 6.6184 |
| Mamba-2 | 9.8823 | 7.5479 |
| Multiscale convolution | 8.3709 | 7.0100 |
| Diagonal SSM | 8.0141 | 6.9293 |
| Spatial + diagonal SSM | 7.7376 | 6.8419 |
| Selective SSD | 10.2712 | 7.7737 |
| Spatial + selective SSD | 8.6939 | 7.1981 |

Directional ridge had the lowest standalone error. Adding the pretrained, fine-tuned Transformer lowered its mean error by a further 0.4992 points (95% interval 0.3893–0.6308). Among the state-space models, spatial + diagonal SSM was strongest both alone and blended. Adding the spatial block lowered standalone error for every participant in both paired comparisons, by 0.276 points on average for diagonal SSM and 1.577 for selective SSD.

## Fixed and learned blend weights

The Transformer contributes a fraction *w* of each signed force prediction and ridge contributes *1 − w*. The featured model fixes *w* at 0.5. We tested fitting one weight for the hand and one per finger, each constrained to [0, 1] and fitted by minimizing mean trial–finger RMSE.

| Weight rule | Mean RMSE (% MVC) | Change from 50/50, MVC points (95% interval) | Wearers improved |
| --- | ---: | ---: | ---: |
| Fixed 50/50 | **6.3577** | Reference | — |
| One shared weight | 6.3702 | +0.0125 (−0.0031 to +0.0384) | 10/20 |
| One weight per finger | 6.3836 | +0.0259 (+0.0069 to +0.0505) | 7/20 |

The shared Transformer weight averaged 0.480 and ranged from 0.372 to 0.562 across wearer-specific fits. Equal weighting had the lowest observed error. The paired intervals resample the 20 participants 20,000 times at seed 17, conditional on these fits and this split. [Fitted weights](../results/directional_transfer/blend_weights.csv) · [Paired outcomes](../results/directional_transfer/blend_paired.csv)

For weight fitting, we split the wearers into four consecutive groups of five. For each group, a validation Transformer pretrained on the 15 outside wearers, then fine-tuned on four same-day trials before predicting each validation trial. Each test wearer's weights used only the other four group members’ 40 held-out trials and their matched directional ridge predictions. The test wearer was excluded from validation preprocessing, pretraining and weight fitting. All three rules then used the same final branch predictions on that wearer's ten scored trials. [Experiment](../scripts/evaluate_blend_weights.py) · [Trial and finger scores](../results/directional_transfer/blend_scores.csv)

## How the models were compared

Each fold used four full personal trials from one day and predicted the fifth with fixed weights. For the pretrained model, all 190 trials from the other 19 wearers supplied the Transformer’s feature standardization, PCA, target scaling and initial training. The target wearer’s other day stayed outside the fold. All 20 participants contributed five held-out trials on each of two days. Every model used the same 1,060 timestamps and five signed force targets per trial. The table averages 1,000 trial–finger RMSEs per row and readout. Paired intervals resample the 20 participants 20,000 times with seed 17, keeping their trials and fingers together. The intervals describe variation between participants for these fits at one training seed. [Paper benchmark protocol](reproduction.md#protocol)

- **Transformer, Mamba-2 and multiscale convolution** used the paper benchmark’s 21-block histories and 200 PCA components derived from four features per electrode. The original personal-only models fitted feature scaling, PCA and target normalization on the four personal trials. Their Transformer predictions came from the archived seed-17 benchmark. The runner checks the held-out force sequence against the archive before blending. The new neural fits used the same seed, 15 epochs and final checkpoint. [Training schedule](../scripts/sequence_models.py)
- **Diagonal SSM and selective SSD** used the RMS feature from each of the same 256 preprocessed EMG channels. Each spatial variant applied a shared filter to 64 physical 2×2 patches across the four 8×8 arrays. Its standalone control used identical electrode inputs and training settings. Comparisons between the PCA and electrode-space families include the input representation as well as the encoder. [Grid models](../scripts/spatiotemporal_force.py)
- **Directional ridge** fitted separate flexion and extension heads to three time-band means per electrode. Its penalty was selected by leaving one of the four training trials out in turn. The original and replay calibration rules share this single ridge prediction when no calibration update is applied. Each blend averaged the signed ridge and neural predictions in % MVC at each timestamp before scoring. [Fold runner](../scripts/within_subject_mixers.py)

## Predict with the fitted branches

The full-coverage schedule sees every source window once, then each personal training window three times with a fresh optimizer. Its test predictions and the corresponding personal ridge outputs are bundled. This reproduces the index-finger trace in the demo for participant 2, day 1, trial 4. Run from the repository root with NumPy installed.

```python
import numpy as np

with (np.load("results/within_person_transfer/full_predictions.npz") as neural,
      np.load("results/directional_transfer/within_ridge.npz") as linear):
    np.testing.assert_array_equal(neural["keys"], linear["keys"])
    i, = np.flatnonzero((neural["keys"] == (2, 1, 4)).all(axis=1))
    force = (neural["pretrain_finetune_full"][i] + linear["ridge"][i]) / 2
    index_finger = force[:, 1]  # 1,060 signed forces in % MVC
```

The demo selects the wearer with the lowest mean blend RMSE, then their lowest-error trial–finger trace where the blend beats both branches. The displayed index-finger RMSE is **2.2666** for the blend, **2.3959** for ridge and **2.6447** for the fine-tuned Transformer. The cohort headline averages all 1,000 trial–finger scores. The original four-trial personal-only fitting API remains available as `TransformerDirectionalRidge.fit`. [Training code](../scripts/compare_training_strategies.py) · [Personal baseline](../scripts/within_subject_mixers.py)

## Reproduce

Run from the repository root with the HySER paper recordings and the bundled Transformer prediction archive. The reported neural fits used PyTorch 2.8.0 on Apple Metal. The bundled prediction archives allow the replay to be regenerated without retraining.

```sh
bash scripts/download_hyser.sh --paper
OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 \
  uv run --python 3.12 scripts/within_subject_mixers.py --device mps
uv run --python 3.12 scripts/compare_training_strategies.py --full
uv run --python 3.12 scripts/evaluate_directional_transfer.py
uv run --python 3.12 scripts/evaluate_blend_weights.py
uv run --python 3.12 scripts/export_benchmark_replay.py
uv run --python 3.12 scripts/report_dense_calibration.py
```

To rebuild the Pipeline page’s raw-versus-filtered waveform, also download the raw EMG. The exporter reads the participant, day and trial from the regenerated replay.

```sh
bash scripts/download_hyser.sh --wearable
uv run --python 3.12 scripts/export_preprocessing_example.py
```

For 5- or 25-second personal calibration on this architecture, see the [dense calibration protocol and commands](dense_calibration.md).
