# Recurrent and convolutional models for five-finger force prediction

The causal CNN was the strongest of the four new models on the within-person HySER Random benchmark. It scored **7.6736% MVC RMSE**, a 10.5% reduction from the published FIR baseline. The 50/50 Transformer + directional ridge blend now leads the within-person benchmark at **6.6184% MVC RMSE**. The standalone Transformer scored **7.4065%** and the FIR–Transformer hybrid scored **7.0848%**. On three new wearers with 25 seconds of calibration, the CNN came within 0.03 points of the Transformer.

## Held-out trials from the same person

Each model trained on four trials from one participant and session, then predicted the fifth. Rotating the held-out trial across 20 people and two sessions gave 200 folds. Every fold used the same five targets and 1,060 timestamps. Neural models used seed 17 and the final checkpoint after 15 epochs, matching the original Transformer and Mamba runs. The earlier hybrid combined within-person FIR and Transformer predictions with a gate fitted on the other 19 participants. [Within-person split](reproduction.md#within-subject-neural-comparison) · [Earlier gate training](finger_hybrid.md#how-the-recordings-were-held-out) · [Winning blend and trial scores](within_subject_mixers.md)

| Model | RMSE (%MVC) | MAE (%MVC) | Mean trial–finger R² |
| --- | ---: | ---: | ---: |
| **Transformer + directional ridge** | **6.6184** | **5.020** | **0.500** |
| Directional ridge | 6.8569 | 5.162 | 0.443 |
| Earlier FIR–Transformer hybrid | 7.0848 | 5.408 | 0.465 |
| Transformer | 7.4065 | 5.655 | 0.387 |
| **CNN** | **7.6736** | **5.841** | **0.360** |
| Ridge FIR | 8.1819 | 6.406 | 0.287 |
| CNN–LSTM | 8.4440 | 6.351 | 0.307 |
| FIR | 8.5745 | 6.746 | 0.158 |
| LSTM | 8.7801 | 6.636 | 0.266 |
| Mamba | 9.0993 | 6.815 | 0.225 |
| RNN | 9.4868 | 7.208 | 0.140 |

The CNN lowered RMSE by **0.901 MVC points** versus FIR (paired 95% interval 0.692–1.143) and by **0.508** versus ridge (0.287–0.764). It beat FIR for all 20 participants and ridge for 17. The Transformer beat the CNN for 18 participants, by 0.267 points on average (0.184–0.348). The FIR–Transformer hybrid beat the CNN for all 20, by 0.589 points (0.483–0.703). Intervals resample the 20 participants with their trials and fingers together, using 20,000 draws and seed 17. They describe participant variation conditional on these fits. [New trial–finger scores](../results/within_subject_architectures.csv) · [Paired analysis](../scripts/report_architectures.py)

Replacing the CNN’s second convolution with an LSTM raised mean RMSE by **0.770 points** (0.633–0.923), with higher error for every participant. Among the four new designs, the CNN also had the lowest mean error on each finger. Its thumb, index, middle, ring and little finger scored 6.56, 7.73, 6.86, 6.91 and 10.30% MVC. The little finger was the hardest for every model. [Original neural scores](../results/within_subject_models.csv) · [Hybrid scores](../results/within_subject_hybrid/scores.csv)

![Participant differences in mean RMSE for each new model relative to the FIR–Transformer hybrid, with paired 95% intervals. All four models increased mean error.](../results/within_subject_architectures.png)

## Architecture and training

Both experiments use HySER’s 256-channel preprocessed EMG and offline force targets. Each model takes the same 21 consecutive EMG feature vectors (410 ms). A linear layer maps the 200 PCA components of each vector to 64 channels. The final time step passes through LayerNorm and a linear layer that predicts five signed forces. Each history starts with fresh recurrent state or left padding. [Model implementation](../scripts/sequence_models.py)

| New model | Temporal encoder | Trainable parameters |
| --- | --- | ---: |
| RNN | One forward tanh recurrent layer with 64 hidden units | 21,637 |
| LSTM | One forward LSTM with 64 hidden units | 46,597 |
| CNN | Two residual 1-D convolutions with five taps, GELU, and dilations 1 and 4. Together they cover all 21 blocks. | 54,405 |
| CNN–LSTM | The CNN’s first five-tap residual block followed by the 64-unit LSTM | 67,141 |

The RNN and LSTM compare ordinary and gated recurrence. Adding the same local convolution to the LSTM tests whether short EMG patterns help before recurrence. In the CNN, the second filter combines those local patterns over the full history. Width and training budget are shared across the four designs. Parameter counts differ. The existing Mamba has 78,725 parameters and the Transformer has 81,605. The CNN uses causal dilations and residual connections as in temporal convolutional networks. [Bai et al., 2018](https://arxiv.org/abs/1803.01271)

All four use the existing neural training schedule. AdamW uses a learning rate of 0.001, weight decay of 0.01, gradient norm limit of 1 and batches of up to 128. Each epoch samples every fifth timestamp with a rotating offset. Scaling, PCA and per-finger target statistics are fitted using training data. The four designs and training settings were fixed before scoring. [Training code](../scripts/sequence_models.py) · [Signal and target definitions](reproduction.md#protocol)

## Transfer to new wearers

Participants 01–14 supplied session-one training data. Participants 15–17 selected the checkpoint for each seed by zero-calibration voltage RMSE, then the penalty for a per-finger gain and offset by calibrated voltage RMSE. For participants 18–20, calibration used a prefix of trial 1. Trials 2–5 supplied all test scores. The 12 test trials give 60 trial–finger RMSEs per seed and budget, each over 1,060 timestamps. The table averages seeds 17, 29 and 43 for every neural model. [Split and scoring rules](cross_user_models.md#protocol) · [New scores](../results/cross_user_architectures.csv) · [Existing scores](../results/cross_user_models.csv)

| Model | 0 s | 1 s | 5 s | 10 s | 25 s | 25 s range across seeds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FIR | 18.65 | **12.42** | **11.00** | **10.75** | 10.63 | — |
| Ridge FIR | 13.03 | 12.77 | 12.12 | 11.92 | 11.68 | — |
| Transformer | **12.81** | 12.76 | 12.49 | 11.68 | 10.45 | 9.92–10.75 |
| Mamba | 13.82 | 13.68 | 13.30 | 11.51 | **10.09** | 9.37–10.46 |
| RNN | 13.84 | 13.81 | 13.66 | 12.91 | 11.79 | 11.54–12.12 |
| LSTM | 14.56 | 14.48 | 14.04 | 12.56 | 11.21 | 11.09–11.39 |
| CNN | 14.51 | 14.35 | 13.92 | 12.01 | 10.48 | 9.35–11.14 |
| CNN–LSTM | 14.83 | 14.76 | 14.51 | 13.17 | 11.56 | 10.50–12.10 |

Values are mean RMSE in %MVC. At 25 seconds the CNN was the strongest new model. Its mean was 0.15 points below FIR, 0.03 above the Transformer and 0.39 above Mamba. Participant 19 favored the CNN over Mamba (8.79 versus 9.08). Participants 18 and 20 favored Mamba (12.87 versus 14.00 and 8.32 versus 8.63, respectively). The 9.35 CNN result came from seed 17. Three test wearers supply limited evidence about the ordering in a larger population.

The calibration method also matters. On the same 12 test trials, the repository’s existing 21-block Mamba reached **8.84% MVC** by refitting its output head with 25 seconds of labels. The table above keeps the gain-and-offset calibration common to every architecture. [Mamba head calibration](context_calibration.md#held-out-calibration)

## Published force-decoding results

| Primary study | Task and reported performance | Connection to this experiment |
| --- | --- | --- |
| Jiang et al., IEEE TNSRE (2021) | Within-person HySER Random trials, five signed finger forces. Table VII reports **8.57% MVC RMSE** for FIR. | Direct benchmark. The local reproduction scores 8.5745 on the same leave-one-trial-out protocol. [Table VII](https://doi.org/10.1109/TNSRE.2021.3082551) |
| Fan and Hu, IEEE JBHI (2024) | Eight participants, three extension outputs, including a combined ring–little output. With weights fixed for unseen participants, the CNN scored **10.24% MVC**, CNN–LSTM **10.50%**, and Transformer **11.24%**. Their disentangled autoencoder reached **6.91%** with a linear readout fitted on two trials from each test wearer. | Motivated testing CNN and CNN–LSTM separately. Their participants followed prescribed extension targets. HySER Random includes freely chosen flexion and extension. [Figure 10 and results](https://doi.org/10.1109/JBHI.2024.3383598) |
| Olsson et al., Frontiers in Neuroscience (2021) | Six intramuscular EMG channels in 14 participants. A convolution followed by an LSTM predicting all outputs jointly achieved **0.077** normalized RMSE versus **0.123** for channel-wise linear regression. | Motivated the shared five-output CNN–LSTM. Their normalization uses the maximum test target and their test data come from later cycles of sinusoidal tasks. HySER reports per-finger %MVC. [Architecture, metric and results](https://pmc.ncbi.nlm.nih.gov/articles/PMC8635710/) |

## Reproduce

Run from the repository root with the paper dataset. Both runners use the original experiment’s default seeds. The reported runs used PyTorch 2.8.0 on Apple Metal.

```sh
bash scripts/download_hyser.sh --paper
uv run --python 3.12 scripts/within_subject_models.py --models rnn lstm cnn cnn_lstm \
  --output results/within_subject_architectures.csv
uv run --python 3.12 scripts/compare_models.py --models rnn lstm cnn cnn_lstm \
  --output results/cross_user_architectures.csv
uv run --python 3.12 scripts/report_architectures.py
```

All 1,603 entries in the paper download manifest passed SHA-256 verification. A second run on participant 01, session 1 reproduced all 125 trial–finger rows for the four new models and the original Transformer. A separate cross-user run reproduced all 3,000 seed-17 validation and test rows for those five models, including the selected epochs and calibration penalties.
