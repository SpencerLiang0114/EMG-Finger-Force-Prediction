# Does training on other wearers improve finger-force predictions?

Full population pretraining followed by personal fine-tuning was the best of the six schedules for both the Transformer and its 50/50 blend with directional ridge. With directional ridge as the second branch, it lowered same-day RMSE from **6.6184 to 6.3577% MVC**. All 20 wearers had lower blend error than with personal training alone. [Trial scores](../results/within_person_transfer/scores.csv) · [Paired comparisons](../results/within_person_transfer/paired.csv)

## Results

Each entry is mean trial–finger RMSE in %MVC across the same 200 held-out trials. Lower is better.

| Training strategy | Transformer | With directional ridge, 50/50 |
| --- | ---: | ---: |
| Four personal trials | 7.4065 | 6.6184 |
| Pooled, short budget | 10.0787 | 7.5680 |
| Balanced mix, short budget | 7.8113 | 6.6870 |
| Pretrain and fine-tune, short budget | 7.2239 | 6.5054 |
| Pooled, full coverage | 8.4575 | 6.8739 |
| **Pretrain and fine-tune, full coverage** | **6.9528** | **6.3577** |

For the directional blend, pretraining and fine-tuning reduced RMSE by **0.2606 MVC points (3.94%)** versus personal training, with a paired 95% interval of **0.1930–0.3307**. MAE fell from 5.0199 to 4.7978 and mean trial–finger R² rose from 0.5002 to 0.5587. In the short matched-example control, staging the updates lowered the directional blend’s error by 0.1816 points (0.1237–0.2341) compared with shuffling the same examples. [Paired comparisons](../results/within_person_transfer/paired.csv)

The standalone Transformer also improved with pretraining, reducing mean error by 0.4536 points (95% interval 0.3166–0.6011) and improving 19 of 20 people. With identical short-budget examples, staged training lowered standalone Transformer error by 0.5874 points (0.4516–0.7156) compared with shuffling source and personal examples together. [Per-finger scores](../results/within_person_transfer/comparison.csv)

![Participant-level RMSE for personal training, full pooled training and full pretraining with personal fine-tuning](../results/within_person_transfer/participants.png)

## Evaluation

All strategies predict the same 200 HySER Random trials. Each of 20 people contributed five trials on each of two days. For a given test trial, the personal training set contains the other four trials from that day. The population training set contains all 190 trials from the other 19 people. No training stage uses the test trial or the target person's other day. Each trial contributes 1,060 predictions for each of five fingers.

The personal baseline uses the archived seed-17 predictions from the original 256-electrode benchmark. The population variants use the same two-layer causal Transformer, 21-block histories, 200 PCA components and signed %MVC targets. For each target person, the new models use one shared feature standardization, PCA basis and target normalization fitted on the 19 source people. The original personal baseline fits its preprocessing on the four personal trials. Comparisons against that baseline include this preprocessing difference.

The six schedules reuse each fold’s personal directional ridge prediction and blend it 50/50 with the corresponding Transformer. The directional evaluator checks the personal-training baseline against the archived scores for every trial and finger. Sparse calibration uses a separate participant split, with trial 1 reserved for the wearer’s force readings. [Directional scores](../results/directional_transfer/within_scores.csv) · [Sparse-calibration results](dense_calibration.md)

## Training schedules

Each population strategy starts from seed 17. The optimizer is AdamW with learning rate 0.001, weight decay 0.01, gradient norm clipping at 1.0 and a maximum batch size of 128. Both phases use the same learning rate, and every two-phase run resets the optimizer at the same boundary within its budget. We score the final model. No scored trial selected a checkpoint or hyperparameter.

| Training strategy | First phase | Second phase | Training windows presented per fold |
|---|---|---|---:|
| Personal baseline | Original 15-epoch schedule on four personal trials | — | 12,720 |
| Pooled, short budget | Randomly mix samples from all 194 training trials, proportional to trial count | Continue mixing | 25,440 |
| Balanced mix, short budget | Shuffle the exact source and personal examples used by short pretraining and fine-tuning together | Continue mixing | 25,440 |
| Pretrain and fine-tune, short budget | 12,720 source windows, spread across all 190 source trials | 12,720 personal windows | 25,440 |
| Pooled, full coverage | Shuffle every training window plus 8,480 extra windows distributed across all 194 trials | Continue mixing | 214,120 |
| Pretrain and fine-tune, full coverage | All 201,400 source windows once | 12,720 personal windows | 214,120 |

A personal fine-tuning phase visits each of the 4,240 distinct personal windows three times, matching the original personal schedule. In the short pooled run each trial contributes 131 or 132 distinct windows. In the short pretraining run each source trial contributes 66 or 67. These source samples are drawn from disjoint time bins within each recording. Short-budget training uses 105 optimizer updates per phase. The balanced-mix control matches the samples, their frequencies, initial weights, normalization, step count and optimizer resets of the short staged run. Their order differs. The two full-coverage strategies have the same number of training examples and updates, but the staged strategy gives the target person's examples more weight and presents them last.

RMSE is calculated separately for each trial and finger, then averaged. Paired intervals use 20,000 participant-level bootstrap draws with seed 17, retaining each person's ten trials and five fingers together. They describe between-participant uncertainty for the fitted models at this seed. The paired intervals are pointwise.

## Reproduction

Run these commands from the repository root with the complete HySER Random and MVC downloads available. The original and new neural predictions used the Apple Metal backend.

```sh
uv run --python 3.12 scripts/compare_training_strategies.py
uv run --python 3.12 scripts/compare_training_strategies.py --full
uv run --python 3.12 scripts/evaluate_directional_transfer.py
uv run --python 3.12 scripts/report_training_strategies.py
```

The reporting command works directly from the archived predictions. It checks all original trial–finger Transformer and hybrid scores against the published CSV before writing the comparisons. Training saves each completed person's predictions in a temporary cache. Pass `--resume` to continue an interrupted run with the same code, data and device.
