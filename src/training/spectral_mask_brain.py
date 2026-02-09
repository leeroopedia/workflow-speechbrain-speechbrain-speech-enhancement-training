"""
Spectral mask Brain subclass for speech enhancement.

Implements conventional (non-GAN) speech enhancement using spectral masking:
a neural network predicts a time-frequency mask that is element-wise multiplied
with the noisy spectrogram to produce the enhanced signal.

Supports BLSTM, CNNTransformer, and 2D-FCN model architectures configured
via HyperPyYAML.

Authors:
    Based on SpeechBrain recipe by Szu-Wei Fu.
"""

import logging
import os
from typing import Any, Dict, Tuple

import torch
import torchaudio

import speechbrain as sb
from speechbrain.nnet.loss.stoi_loss import stoi_loss
from speechbrain.processing.features import spectral_magnitude
from speechbrain.utils.metric_stats import MetricStats

logger = logging.getLogger(__name__)


def _pesq_eval(pred_wav: torch.Tensor, target_wav: torch.Tensor) -> float:
    """Compute PESQ evaluation metric."""
    from pesq import pesq
    return pesq(fs=16000, ref=target_wav.numpy(), deg=pred_wav.numpy(), mode="wb")


class SpectralMaskBrain(sb.Brain):
    """Brain subclass for spectral-mask-based speech enhancement.

    The forward pass computes STFT features from the noisy waveform,
    predicts a spectral mask, applies the mask, and resynthesizes
    the enhanced waveform via inverse STFT.

    Loss can be computed in either spectral or waveform domain,
    controlled by the ``waveform_target`` hyperparameter.
    """

    def compute_forward(
        self, batch, stage
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Apply spectral masking to noisy input.

        Args:
            batch: Input batch with noisy_sig field.
            stage: Current SpeechBrain training stage.

        Returns:
            Tuple of (predicted_spectrum, predicted_waveform).
        """
        batch = batch.to(self.device)
        noisy_wavs, lens = batch.noisy_sig
        noisy_feats = self._compute_feats(noisy_wavs)

        # Predict and apply spectral mask
        mask = self.modules.model(noisy_feats)
        mask = torch.squeeze(mask, 2)
        predict_spec = torch.mul(mask, noisy_feats)

        # Resynthesize waveform
        predict_wav = self.hparams.resynth(
            torch.expm1(predict_spec), noisy_wavs
        )

        return predict_spec, predict_wav

    def _compute_feats(self, wavs: torch.Tensor) -> torch.Tensor:
        """Compute log-magnitude spectral features.

        Args:
            wavs: Input waveform tensor [batch, time].

        Returns:
            Log-magnitude spectrogram [batch, time, freq].
        """
        feats = self.hparams.compute_STFT(wavs)
        feats = spectral_magnitude(feats, power=0.5)
        feats = torch.log1p(feats)
        return feats

    def compute_objectives(self, predictions, batch, stage) -> torch.Tensor:
        """Compute enhancement loss and evaluation metrics.

        Args:
            predictions: Tuple of (predict_spec, predict_wav).
            batch: Input batch with clean_sig field.
            stage: Current training stage.

        Returns:
            Loss tensor.
        """
        predict_spec, predict_wav = predictions
        clean_wavs, lens = batch.clean_sig

        if getattr(self.hparams, "waveform_target", False):
            loss = self.hparams.compute_cost(predict_wav, clean_wavs, lens)
            self.loss_metric.append(
                batch.id, predict_wav, clean_wavs, lens, reduction="batch"
            )
        else:
            clean_spec = self._compute_feats(clean_wavs)
            loss = self.hparams.compute_cost(predict_spec, clean_spec, lens)
            self.loss_metric.append(
                batch.id, predict_spec, clean_spec, lens, reduction="batch"
            )

        if stage != sb.Stage.TRAIN:
            self.stoi_metric.append(
                batch.id, predict_wav, clean_wavs, lens, reduction="batch"
            )
            self.pesq_metric.append(
                batch.id, predict=predict_wav, target=clean_wavs, lengths=lens
            )

            if stage == sb.Stage.TEST:
                lens_abs = lens * clean_wavs.shape[1]
                for name, pred_wav, length in zip(batch.id, predict_wav, lens_abs):
                    enhance_path = os.path.join(
                        self.hparams.enhanced_folder, name + ".wav"
                    )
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
