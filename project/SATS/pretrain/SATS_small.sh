#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
python -m cli.train \
  run_name=SATS_small \
  model=SATS_small \
  data=lotsa_v1_unweighted \
  train_dataloader.batch_size=256 \
  "$@"
