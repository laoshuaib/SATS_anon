echo "ETTh1"
for pl in 96 192 336 720; do
  python -m cli.eval \
    run_name=lsf_eval \
    model=SATS_base \
    model.patch_size=64 \
    model.context_length=5000 \
    data=lsf_test \
    data.dataset_name=ETTh1 \
    data.mode=M \
    data.prediction_length=$pl
done

echo "ETTm1"
for pl in 96 192 336 720; do
  python -m cli.eval \
    run_name=lsf_eval \
    model=SATS_base \
    model.patch_size=128 \
    model.context_length=3000 \
    data=lsf_test \
    data.dataset_name=ETTm1 \
    data.mode=M \
    data.prediction_length=$pl
done