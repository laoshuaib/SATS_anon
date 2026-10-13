from functools import partial
from pathlib import Path
from typing import Callable, Optional, cast

import hydra
import lightning as L
import torch
from hydra.core.hydra_config import HydraConfig
from hydra.utils import instantiate
from omegaconf import DictConfig
from torch.utils._pytree import tree_map
from torch.utils.data import Dataset, DistributedSampler

from uni2ts.common import hydra_util  # noqa: F401 - register Hydra resolvers
from uni2ts.data.loader import DataLoader

def resolve_ckpt_path(ckpt_path: Optional[str]) -> Optional[str]:
    if ckpt_path == "last":
        return str(
            Path(HydraConfig.get().runtime.output_dir) / "checkpoints" / "last.ckpt"
        )
    return ckpt_path


def configure_cuda_precision(tf32: bool, precision: int | str) -> None:
    precision_name = str(precision)
    if tf32 and precision_name not in {"32", "32-true"}:
        raise ValueError(
            "TF32 can only be enabled with FP32 trainer precision, "
            f"but got precision={precision!r}."
        )

    # Use modern PyTorch API to leverage Tensor Cores on Ampere+ GPUs
    torch.set_float32_matmul_precision("high" if tf32 else "highest")

    if (
        precision_name == "bf16-mixed"
        and torch.cuda.is_available()
        and not torch.cuda.is_bf16_supported()
    ):
        raise RuntimeError("The selected CUDA device does not support BF16.")


class DataModule(L.LightningDataModule):
    def __init__(
        self,
        cfg: DictConfig,
        train_dataset: Dataset,
        val_dataset: Optional[Dataset | list[Dataset]],
    ):
        super().__init__()
        self.cfg: DictConfig = cfg
        self.train_dataset: Dataset = train_dataset
        self.val_dataset: Optional[Dataset | list[Dataset]] = val_dataset

        if val_dataset is not None:
            self.val_dataloader = self._val_dataloader

    # Set by Lightning when trainer.fit() is called
    trainer: Optional[L.Trainer] = None

    @property
    def _trainer(self) -> L.Trainer:
        """Type-narrowed trainer reference."""
        return cast(L.Trainer, self.trainer)

    @staticmethod
    def get_dataloader(
        dataset: Dataset,
        dataloader_func: Callable[..., DataLoader],
        shuffle: bool,
        world_size: int,
        batch_size: int,
        num_batches_per_epoch: Optional[int] = None,
    ) -> DataLoader:
        sampler = (
            DistributedSampler(
                dataset,
                num_replicas=None,
                rank=None,
                shuffle=shuffle,
                seed=0,
                drop_last=False,
            )
            if world_size > 1
            else None
        )
        return dataloader_func(
            dataset=dataset,
            shuffle=shuffle if sampler is None else None,
            sampler=sampler,
            batch_size=batch_size,
            num_batches_per_epoch=num_batches_per_epoch,
        )

    def train_dataloader(self) -> DataLoader:
        return self.get_dataloader(
            self.train_dataset,
            instantiate(self.cfg.train_dataloader, _partial_=True),
            self.cfg.train_dataloader.shuffle,
            self._trainer.world_size,
            self.train_batch_size,
            num_batches_per_epoch=self.train_num_batches_per_epoch,
        )

    def _val_dataloader(self) -> DataLoader | list[DataLoader]:
        return tree_map(
            partial(
                self.get_dataloader,
                dataloader_func=instantiate(self.cfg.val_dataloader, _partial_=True),
                shuffle=self.cfg.val_dataloader.shuffle,
                world_size=self._trainer.world_size,
                batch_size=self.val_batch_size,
                num_batches_per_epoch=None,
            ),
            self.val_dataset,
        )

    @property
    def train_batch_size(self) -> int:
        divisor = self._trainer.world_size * self._trainer.accumulate_grad_batches
        batch_size = self.cfg.train_dataloader.batch_size
        if batch_size < divisor or batch_size % divisor:
            raise ValueError(
                "train_dataloader.batch_size must be divisible by "
                "world_size * accumulate_grad_batches and at least that large"
            )
        return batch_size // divisor

    @property
    def val_batch_size(self) -> int:
        return self.cfg.val_dataloader.batch_size // (
            self._trainer.world_size * self._trainer.accumulate_grad_batches
        )

    @property
    def train_num_batches_per_epoch(self) -> int:
        return (
            self.cfg.train_dataloader.num_batches_per_epoch
            * self._trainer.accumulate_grad_batches
        )


@hydra.main(version_base="1.3", config_path="conf/pretrain", config_name="default")
def main(cfg: DictConfig):
    configure_cuda_precision(bool(cfg.tf32), cfg.trainer.precision)

    L.seed_everything(cfg.seed, workers=True)

    model: L.LightningModule = instantiate(cfg.model, _convert_="all")

    if cfg.compile:
        model.module.compile(mode=cfg.compile)
    trainer: L.Trainer = instantiate(cfg.trainer)
    train_dataset: Dataset = instantiate(cfg.data).load_dataset(
        model.train_transform_map
    )
    val_dataset: Optional[Dataset | list[Dataset]] = (
        tree_map(
            lambda ds: ds.load_dataset(model.val_transform_map),
            instantiate(cfg.val_data, _convert_="all"),
        )
        if cfg.get("val_data") is not None
        else None
    )
    ckpt_path = resolve_ckpt_path(cfg.ckpt_path)

    trainer.fit(
        model,
        datamodule=DataModule(cfg, train_dataset, val_dataset),
        ckpt_path=ckpt_path,
    )


if __name__ == "__main__":
    main()
