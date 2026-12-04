import logging
import time
from statistics import fmean, pstdev
from typing import Optional

import lightning as L
from lightning import Trainer


class TrainingTimeCallback(L.Callback):
    """Log per-epoch and aggregate wall-clock training durations."""

    def __init__(self) -> None:
        self._train_start_time: Optional[float] = None
        self._epoch_start_time: Optional[float] = None
        self._epoch_times: list[float] = []

    def on_train_start(self, trainer: Trainer, pl_module: L.LightningModule) -> None:
        self._train_start_time = time.perf_counter()
        self._epoch_start_time = None
        self._epoch_times = []

    def on_train_epoch_start(self, trainer: Trainer, pl_module: L.LightningModule) -> None:
        self._epoch_start_time = time.perf_counter()

    def on_train_epoch_end(self, trainer: Trainer, pl_module: L.LightningModule) -> None:
        if self._epoch_start_time is None:
            return

        epoch_time = time.perf_counter() - self._epoch_start_time
        self._epoch_start_time = None
        self._epoch_times.append(epoch_time)

        metrics = {
            "train/time_epoch_sec": epoch_time,
            "train/time_epoch_mean_sec": fmean(self._epoch_times),
        }
        self.log_metrics(trainer, metrics)

    def on_train_end(self, trainer: Trainer, pl_module: L.LightningModule) -> None:
        if self._train_start_time is None:
            return

        total_time = time.perf_counter() - self._train_start_time
        metrics = {
            "train/time_total_sec": total_time,
            "train/epochs_completed": len(self._epoch_times),
        }
        if self._epoch_times:
            metrics["train/time_epoch_mean_sec"] = fmean(self._epoch_times)
            metrics["train/time_epoch_std_sec"] = 0.0 if len(self._epoch_times) == 1 else pstdev(self._epoch_times)

        self.log_metrics(trainer, metrics)

        logging.info(
            "Training finished in %.2f seconds over %d epochs.",
            total_time,
            len(self._epoch_times),
        )

        self._train_start_time = None
        self._epoch_start_time = None

    @staticmethod
    def log_metrics(trainer: Trainer, metrics: dict[str, float | int]) -> None:
        if not getattr(trainer, "loggers", None):
            return

        for logger in trainer.loggers:
            logger.log_metrics(metrics, step=trainer.global_step)
            experiment = getattr(logger, "experiment", None)
            summary = getattr(experiment, "summary", None)
            if summary is not None:
                for key, value in metrics.items():
                    summary[key] = value
