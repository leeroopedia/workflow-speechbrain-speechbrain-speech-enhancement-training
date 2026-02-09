"""
Waveform mapping Brain subclass for speech enhancement.

Implements direct time-domain speech enhancement where a neural network
maps noisy waveforms to clean waveforms without spectral decomposition.

This approach operates entirely in the time domain, making it simpler
than spectral methods but potentially requiring more model capacity.

Authors:
    Based on SpeechBrain recipe by Szu-Wei Fu.
"""

import logging
import os
from typing import Any, Dict

import torch
import torchaudio

import speechbrain as sb
from speechbrain.nnet.loss.stoi_loss import stoi_loss
from speechbrain.utils.metric_stats import MetricStats

logger = logging.getLogger(__name__)


def _pesq_eval(pred_wav: torch.Tensor, target_wav: torch.Tensor) -> float:
    """Compute PESQ evaluation metric."""
    from pesq import pesq
    return pesq(fs=16000, ref=target_wav.numpy(), deg=pred_wav.numpy(), mode="wb")


class WaveformMapBrain(sb.Brain):
    """Brain subclass for waveform-domain speech enhancement.

    The model receives noisy waveforms with an added channel dimension,
    directly outputs enhanced waveforms, and the loss is computed in
    the time domain (e.g., SI-SNR or MSE).
    """

    def compute_forward(self, batch, stage) -> torch.Tensor:
        """Map noisy waveforms to enhanced waveforms.

        Args:
            batch: Input batch with noisy_sig field.
            stage: Current SpeechBrain training stage.

        Returns:
            Enhanced waveform tensor [batch, time].
        """
        batch = batch.to(self.device)
        noisy_wavs, lens = batch.noisy_sig

        # Add channel dimension for model input, remove after
        noisy_wavs = torch.unsqueeze(noisy_wavs, -1)
        predict_wavs = self.modules.model(noisy_wavs)[:, :, 0]

        return predict_wavs

    def compute_objectives(self, predict_wavs, batch, stage) -> torch.Tensor:
        """Compute waveform-domain loss and evaluation metrics.

        Args:
            predict_wavs: Enhanced waveform output from model.
            batch: Input batch with clean_sig field.
            stage: Current training stage.

        Returns:
            Loss tensor.
        """
        clean_wavs, lens = batch.clean_sig

        loss = self.hparams.compute_cost(predict_wavs, clean_wavs, lens)
        self.loss_metric.append(
            batch.id, predict_wavs, clean_wavs, lens, reduction="batch"
        )

        if stage != sb.Stage.TRAIN:
            self.stoi_metric.append(
                batch.id, predict_wavs, clean_wavs, lens, reduction="batch"
            )
            self.pesq_metric.append(
                batch.id, predict=predict_wavs, target=clean_wavs, lengths=lens
            )

            if stage == sb.Stage.TEST:
                lens_abs = lens * clean_wavs.shape[1]
                for name, pred_wav, length in zip(batch.id, predict_wavs, lens_abs):
                    enhance_path = os.path.join(
                        self.hparams.enhanced_folder, name + ".wav"
                    )
                    # Normalize output amplitude
                    pred_wav = pred_wav / torch.max(torch.abs(pred_wav)) * 0.99
                    torchaudio.save(
                        enhance_path,
                        torch.unsqueeze(pred_wav[: int(length)].cpu(), 0),
                        16000,
                    )

        return loss

    def on_stage_start(self, stage, epoch=None):
        """Initialize metric trackers at epoch start."""
        self.loss_metric = MetricStats(metric=self.hparams.compute_cost)
        self.stoi_metric = MetricStats(metric=stoi_loss)

        if stage != sb.Stage.TRAIN:
            self.pesq_metric = MetricStats(
                metric=_pesq_eval, n_jobs=1, batch_eval=False
            )

    def on_stage_end(self, stage, stage_loss, epoch=None):
        """Log metrics and checkpoint at epoch end."""
        if stage == sb.Stage.TRAIN:
            self.train_loss = stage_loss
            self.train_stats = {"loss": self.loss_metric.scores}
        else:
            stats = {
                "loss": stage_loss,
                "pesq": self.pesq_metric.summarize("average"),
                "stoi": -self.stoi_metric.summarize("average"),
            }

        if stage == sb.Stage.VALID:
            self.hparams.train_logger.log_stats(
                {"Epoch": epoch},
                train_stats={"loss": self.train_loss},
                valid_stats=stats,
            )
            self.checkpointer.save_and_keep_only(meta=stats, max_keys=["pesq"])

        if stage == sb.Stage.TEST:
            self.hparams.train_logger.log_stats(
                {"Epoch loaded": self.hparams.epoch_counter.current},
                test_stats=stats,
            )
