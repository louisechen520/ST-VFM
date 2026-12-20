# ST-VFM

Code for **Reprogramming Vision Foundation Models for Spatio-Temporal
Forecasting** by Changlu Chen, Yanbin Liu, Chaoxi Niu, Ling Chen, and Tianqing
Zhu.

ST-VFM forecasts future frames on a geographic grid by reprogramming a
pretrained vision backbone. The short-horizon implementation uses the
previous six observations to predict the next six.

## Model

1. **Pre-VFM reprogramming.** The temporal-aware token adapter converts
   observed grid values and their first-order temporal differences into
   separate DINO-compatible token streams. Temporal differences are computed
   at fixed grid cells.
2. **Vision backbone.** The DINO backbone encodes both streams. The training
   entry point freezes the backbone parameters outside the input adaptation
   and adapter layers.
3. **Post-VFM reprogramming.** Bilateral cross-prompt coordination lets each
   stream query its own tokens together with tokens from the other stream.
   Temporal decoders produce the grid-value forecast and the auxiliary
   temporal-difference prediction.

The `cross_prompt` mode uses two cross-prompt layers by default, with one for
BikeNYC and TaxiNYC. Use `--cross-prompt-depth` to set the layer count.
The `mean` fusion ablation exchanges mean-pooled branch features and retains
both branches and the auxiliary loss.

## Setup

Use Python 3.9 or newer with a PyTorch and torchvision pair that matches your
hardware. Install the Python dependencies in that environment.

```bash
python -m pip install -r requirements.txt
```

Use the DINOv2 ViT-S/14 with registers checkpoint from the
[official DINOv2 repository](https://github.com/facebookresearch/dinov2).
Place it at `checkpoints/dinov2_vits14_reg4_pretrain.pth` or pass its path as
`--checkpoint`.

Place the preprocessed forecasting files under `datasets/` or pass their
location as `--data-dir`. Each `<Dataset>_short.json` uses the original
dataset split format.

- `X_train`, `X_val`, and `X_test` each contain grid windows at index 0 and
  the legacy periodic features at index 1. Grid windows are stored as
  `[samples, 12, height, width]`.
- `timestamps` contains `train`, `val`, and `test` entries. Use each dataset's
  preprocessed timestamps so the calendar embeddings receive the expected
  encoding.
- The spatial and temporal patch sizes are both 2. Both grid axes must be
  even. Train one model per dataset.

The files used for the paper include Crowd, Cellular, TDrive, BikeNYC,
BikeNYC2, TaxiNYC, TaxiNYC2, TrafficZZ, TrafficTJ, and TrafficSH. Dataset files
and model weights are supplied separately.

## Training and evaluation

```bash
bash run.sh
DATASET=TrafficSH bash run.sh
DATASET=TrafficSH bash run.sh --fusion mean
```

The launcher uses the BikeNYC learning rate and auxiliary-loss weight from
the supplied experiment script. Pass dataset-specific settings with
`--lr` and `--weight`. Run `python train_st_vfm.py --help` for options.
Use `--workers 0` to load data in the main process.

The original normalized validation loss selects the checkpoints. Test MAE and RMSE are computed in
the original units over the six forecast steps. The evaluator preserves the
original min/max scaling and clipping protocol, including the global data
bounds computed across the provided splits. Checkpoints and metric logs
are written under `experiments/`, with TensorBoard events under `logs/`.

## Code layout

| File | Role |
| --- | --- |
| `train_st_vfm.py` | Training entry point and experiment configuration |
| `st_vfm.py` | ST-VFM model, cross-prompt coordination, decoders, and losses |
| `dino_backbone.py` | Temporal-aware input adaptation and DINO backbone |
| `data_loader.py` and `masking.py` | Dataset splits, calendar inputs, and forecast masks |
| `trainer.py` | Optimization, validation, and test metrics |

The implementation reuses parts of the original forecasting infrastructure.
Upstream attribution and license headers are retained in the corresponding
source files. See [UniST](https://github.com/tsinghua-fib-lab/UniST) for the
related forecasting infrastructure and
[DINOv2](https://github.com/facebookresearch/dinov2) for the pretrained
backbone.
