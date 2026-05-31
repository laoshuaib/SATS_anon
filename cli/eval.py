import hydra
from gluonts.time_feature import get_seasonality
from hydra.core.hydra_config import HydraConfig
from hydra.utils import call, instantiate
from omegaconf import DictConfig
from torch.utils.tensorboard import SummaryWriter

from uni2ts.common import hydra_util  # noqa: hydra resolvers
from uni2ts.eval_util.evaluation import evaluate_model


@hydra.main(version_base="1.3", config_path="conf/eval", config_name="default")
def main(cfg: DictConfig):
    test_data, metadata = call(cfg.data)
    model = call(cfg.model, _partial_=True, _convert_="all")(
        prediction_length=metadata.prediction_length,
        target_dim=metadata.target_dim,
        feat_dynamic_real_dim=metadata.feat_dynamic_real_dim,
        past_feat_dynamic_real_dim=metadata.past_feat_dynamic_real_dim,
    )
    metrics = instantiate(cfg.metrics, _convert_="all")

    predictor = model.create_predictor(cfg.batch_size, cfg.device)
    res = evaluate_model(
        predictor,
        test_data=test_data,
        metrics=metrics,
        batch_size=cfg.batch_size,
        axis=None,
        mask_invalid_label=True,
        allow_nan_forecast=False,
        seasonality=get_seasonality(metadata.freq),
    )
    print(res)
    output_dir = HydraConfig.get().runtime.output_dir
    writer = SummaryWriter(log_dir=output_dir)
    for name, metric in res.to_dict("records")[0].items():
        writer.add_scalar(f"{metadata.split}_metrics/{name}", metric)
    writer.close()


if __name__ == "__main__":
    main()
