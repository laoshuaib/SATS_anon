# LOTSA v1

For SATS pretraining, download the official preprocessed dataset from
[Salesforce/lotsa_data](https://huggingface.co/datasets/Salesforce/lotsa_data).
See the [project README](../../../../../README.md#pretraining-data-lotsa) for download
commands and `LOTSA_V1_PATH` setup. The training loader reads the dataset folders
with `datasets.load_from_disk`; raw-source rebuilding is not needed.

## Upstream source

The LOTSA builders and `cli/conf/pretrain/data/` configurations were synchronized
from [SalesforceAIResearch/uni2ts at `cfd46d4510ed8896f263116f32928eede05b0a75`](https://github.com/SalesforceAIResearch/uni2ts/tree/cfd46d4510ed8896f263116f32928eede05b0a75)
on 2026-10-13. Local changes: validate `LOTSA_V1_PATH` before constructing a builder
and update these setup instructions. SATS transform factories accept an optional
dataset argument so they work with the official builder interface.

## Optional raw-source preparation

Install the extra dependencies with `pip install -e '.[build-lotsa]'`.
Consult the selected builder and the [official repository](https://github.com/SalesforceAIResearch/uni2ts)
for the raw-source layout. To inspect the preparation command:

```shell
python -m uni2ts.data.builder.lotsa_v1 --help
```

For ProEnFo, download the relevant files from the
[ProEnFo repository](https://github.com/Leo-VK/ProEnFo), place them in folders with
their respective dataset names, and set `PROENFO_PATH` in `.env`:

```shell
python -m uni2ts.data.builder.lotsa_v1 proenfo
```

ProEnFo preparation reads pickle files; only process files from a trusted source.
