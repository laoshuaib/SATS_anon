# Scale-Aware Pretraining of Time Series Foundation Models via Multi-Patch Token Alignment and Hybrid Masking

This repository contains the pretraining and evaluation code for SATS Small and Base.

## ⚙️ Installation

1. Create a virtual environment:
```shell
virtualenv venv
. venv/bin/activate
```
or
```shell
conda create -n SATS python=3.10
conda activate SATS
```
2. Build from source:
```shell
pip install -e '.[notebook]'
```
3. Create a `.env` file:
```shell
touch .env
```

## Pretraining data: LOTSA

SATS is pretrained on the Large-scale Open Time Series Archive (LOTSA v1).
Download the official preprocessed data from
[Salesforce/lotsa_data on Hugging Face](https://huggingface.co/datasets/Salesforce/lotsa_data).
The commands below use the Python API available in the project's Hugging Face dependency:

```shell
python -c 'from huggingface_hub import snapshot_download; snapshot_download(repo_id="Salesforce/lotsa_data", repo_type="dataset", local_dir="/path/to/lotsa_data")'
```

Set the download directory in `.env`. You can copy `.env.example` and replace the
placeholder paths, or add the training path to your existing `.env`:

```shell
echo "LOTSA_V1_PATH=/path/to/lotsa_data" >> .env
```

`LOTSA_V1_PATH` must point to the directory containing the individual processed
datasets, for example:

```text
/path/to/lotsa_data/
  buildings_900k/
    dataset_info.json
    state.json
    data-*.arrow
  ...
```

The loader uses `datasets.load_from_disk` for each dataset folder. Downloading the
preprocessed archive is sufficient; you do not need to rebuild the raw datasets.
The archive is large, so ensure sufficient local storage before downloading it.

The LOTSA builders and pretraining data configurations are synchronized from
[official uni2ts commit cfd46d4510ed8896f263116f32928eede05b0a75](https://github.com/SalesforceAIResearch/uni2ts/tree/cfd46d4510ed8896f263116f32928eede05b0a75).
SATS uses `lotsa_v1_unweighted` by default. The official `lotsa_v1_weighted`
configuration is also provided as an optional alternative; selecting it changes
sampling. For optional raw-source preparation, see
[the LOTSA builder documentation](src/uni2ts/data/builder/lotsa_v1/README.md).

## Pretraining

Run the following commands from the project root in the installed environment:

```shell
./project/SATS/pretrain/SATS_small.sh
./project/SATS/pretrain/SATS_base.sh
```

Both models use multi-patch token alignment and a mixture of continuous and random
reconstruction masks. Their configurations are:

| Setting | Small | Base |
| --- | --- | --- |
| Hidden dimension | 384 | 768 |
| Transformer layers | 6 | 9 |
| Patch sizes | 8, 16, 32, 64, 128 | 8, 16, 32, 64, 128 |
| Maximum packed sequence length | 512 | 512 |
| Global batch size | 256 | 128 |
| Logical epochs | 1,000 | 2,000 |
| Batches per logical epoch | 100 | 100 |
| Learning rate | 1e-3 | 1e-3 |
| Warmup steps | 10,000 | 10,000 |
| Weight decay | 0.1 | 0.1 |
| Mask ratio | 0.15–0.5 | 0.15–0.5 |

Training uses AdamW and a cosine schedule with restarts. The objective combines
negative log likelihood with mean-pooling scale alignment and max-pooling scale
separation: `NLL + 0.1 * (alignment + 0.3 * separation)`. Scales absent from a
packed sequence are excluded from the alignment losses.

The scripts accept Hydra overrides. For example:

```shell
./project/SATS/pretrain/SATS_base.sh \
  run_name=base_run1 \
  trainer.devices=2 \
  trainer.accumulate_grad_batches=2 \
  train_dataloader.batch_size=128
```

`train_dataloader.batch_size` is the global batch size across devices and gradient
accumulation; it must be divisible by their product. Each logical epoch corresponds
to 100 optimizer steps by default. Defaults use BF16 mixed precision; on hardware
without BF16 support, override `trainer.precision=32-true`. Worker count and other
hardware settings can be overridden without editing the scripts. When using
`train_dataloader.num_workers=0`, also set `train_dataloader.prefetch_factor=null`
and `train_dataloader.persistent_workers=false`.

The equivalent direct commands are:

```shell
python -m cli.train run_name=SATS_small model=SATS_small data=lotsa_v1_unweighted \
  train_dataloader.batch_size=256
python -m cli.train run_name=SATS_base model=SATS_base data=lotsa_v1_unweighted \
  train_dataloader.batch_size=128 trainer.max_epochs=2000
```

Logs and checkpoints are written to
`outputs/pretrain/<model>/<data>/<run_name>/`:

- `logs/`: local TensorBoard logs; no online tracking account is required.
- `checkpoints/last.ckpt`: model and optimizer state for resuming training.
- `checkpoints/epoch=*.ckpt`: periodic weights-only checkpoints.
- `HF_checkpoints/last/`: exported `config.json` and `model.safetensors`, saved
  periodically and again at the end of training.

Resume with the same model, data, run name, and training settings:

```shell
./project/SATS/pretrain/SATS_base.sh run_name=base_run1 ckpt_path=last
```

An explicit checkpoint path can also be supplied as `ckpt_path=/path/to/last.ckpt`.
To evaluate your trained Base model, set `pretrained_model_name_or_path` in
`cli/conf/eval/model/SATS_base.yaml` to its `HF_checkpoints/last/` directory.

## 🏃 Evaluation

First, set up the TSLib repository and download the pre-processed datasets following its instructions. Then assign the dataset directory to the `LSF_PATH` environment variable:

```shell
echo "LSF_PATH=PATH_TO_TSLIB_dataset" >> .env
```

The SATS base checkpoint is available at the following anonymous link:

```text
https://osf.io/3ehd9/overview?view_only=303701fc86dd4430bd7b285a25c000d3
```

Download the checkpoint files and place them under the `./SATS` directory. Configure the model path in `cli/conf/eval/model/SATS_base.yaml`:

- By default, `pretrained_model_name_or_path` is set to `./SATS` (relative to the project root). If the model files are placed in the default location, no modification is needed.
- To use a different location, update `pretrained_model_name_or_path` with the corresponding absolute path.

The default YAML configuration looks like:

```
_target_: uni2ts.model.SATS.SATSForecast
module:
  _target_: uni2ts.model.SATS.SATSModule.from_pretrained
  pretrained_model_name_or_path: ./SATS
num_samples: 100
patch_size: ???
context_length: ???
```

Run the evaluation with:

```shell
./project/SATS/eval/lsf_base.sh
```
