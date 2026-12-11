# Transformer + directional ridge for within-person force prediction

The best of the 23 within-person benchmark entries was the equal-weight Transformer and directional ridge blend. It scored **6.6184% MVC RMSE** across 200 held-out trials. The previous FIR–Transformer hybrid scored **7.0848%**. The new blend lowered mean error by **0.4664 MVC points (6.58%)** and improved on the earlier hybrid for **18 of 20 participants**. The paired 95% participant-bootstrap interval for the reduction was 0.339–0.590 points. [Trial and finger scores](../results/within_subject_mixers.csv) · [Earlier hybrid scores](../results/within_subject_hybrid/scores.csv)

| Model | Standalone RMSE (% MVC) | 50/50 with directional ridge |
|---|---:|---:|
| Directional ridge | **6.8569** | — |
| Causal Transformer | 7.4065 | **6.6184** |
| Mamba-2 | 9.8823 | 7.5479 |
| Multiscale convolution | 8.3709 | 7.0100 |
| Diagonal SSM | 8.0141 | 6.9293 |
| Spatial + diagonal SSM | 7.7376 | 6.8419 |
| Selective SSD | 10.2712 | 7.7737 |
| Spatial + selective SSD | 8.6939 | 7.1981 |

Directional ridge had the lowest standalone error. Adding the Transformer lowered its mean error by a further 0.239 points (95% interval 0.126–0.373). Among the state-space models, spatial + diagonal SSM was strongest both alone and blended. Adding the spatial block lowered standalone error for every participant in both paired comparisons, by 0.276 points on average for diagonal SSM and 1.577 for selective SSD.

## How the models were compared

Each fold trained on four full trials from one person on one day and predicted the fifth with fixed weights. All 20 participants contributed five held-out trials on each of two days. Every model used the same 1,060 timestamps and five signed force targets per trial. The table averages 1,000 trial–finger RMSEs per row and readout. Paired intervals resample the 20 participants 20,000 times with seed 17, keeping their trials and fingers together. The intervals describe variation between participants for these fits at one training seed. [Paper benchmark protocol](reproduction.md#protocol)

- **Transformer, Mamba-2 and multiscale convolution** used the paper benchmark’s 21-block histories and 200 PCA components derived from four features per electrode. Each fold fitted feature scaling, PCA and target normalization on its training trials. The Transformer predictions came from the archived seed-17 benchmark. The runner checks the held-out force sequence against the archive before blending. The new neural fits used the same seed, 15 epochs and final checkpoint. [Training schedule](../scripts/sequence_models.py)
- **Diagonal SSM and selective SSD** used the RMS feature from each of the same 256 preprocessed EMG channels. Each spatial variant applied a shared filter to 64 physical 2×2 patches across the four 8×8 arrays. Its standalone control used identical electrode inputs and training settings. Comparisons between the PCA and electrode-space families include the input representation as well as the encoder. [Grid models](../scripts/spatiotemporal_force.py)
- **Directional ridge** fitted separate flexion and extension heads to three time-band means per electrode. Its penalty was selected by leaving one of the four training trials out in turn. The original and replay calibration rules share this single ridge prediction when no calibration update is applied. Each blend averaged the signed ridge and neural predictions in % MVC at each timestamp before scoring. [Fold runner](../scripts/within_subject_mixers.py)

## Predict with the winning model

One fit uses four full same-day training trials. The inputs are 1,024 features per block from the named 256-electrode montage. Each prediction call accepts 21 or more consecutive blocks from one recording. This example reproduces the middle-finger replay shown in Results. [Branch diagrams and training protocol](pipeline.md#model-architectures)

```python
# Run with scripts/ on PYTHONPATH in the benchmark environment.
from within_subject_mixers import DATA, DENSE_ELECTRODES, TRIM, TransformerDirectionalRidge, session_trials

features, targets = session_trials(DATA, subject=2, session=2, electrodes=DENSE_ELECTRODES)
model = TransformerDirectionalRidge.fit(zip(features[:4], targets[:4]), device="mps")
predicted = model.predict(features[4][TRIM:-TRIM])  # 1,060 timestamps × five signed forces
```

The demo selects the participant with the lowest average blend RMSE, then the lowest-error trial–finger trace for that participant where the blend beats both branches. For participant 2, day 2, trial 5, middle-finger RMSE was **1.9210% MVC** for the blend, **2.0266** for ridge and **2.3390** for the Transformer. The 6.6184 headline includes every participant, finger and held-out trial.

## Reproduce

Run from the repository root with the HySER paper recordings and the bundled Transformer prediction archive. The reported neural fits used PyTorch 2.8.0 on Apple Metal.

```sh
bash scripts/download_hyser.sh --paper
OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 \
  uv run --python 3.12 scripts/within_subject_mixers.py --device mps
uv run --python 3.12 scripts/export_benchmark_replay.py
```

To rebuild the Pipeline page’s raw-versus-filtered waveform, also download the raw EMG. The exporter reads the participant, day and trial from the regenerated replay.

```sh
bash scripts/download_hyser.sh --wearable
uv run --python 3.12 scripts/export_preprocessing_example.py
```
