# Scale-Aware Pretraining of Time Series Foundation Models via Multi-Patch Token Alignment and Hybrid Masking

This repository contains the code for reproducing the evaluation results of SATS. The pretraining code and key hyperparameters are described in the paper.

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
