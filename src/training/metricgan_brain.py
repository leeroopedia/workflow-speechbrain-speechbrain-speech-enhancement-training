"""
MetricGAN/MetricGAN+ Brain subclass for speech enhancement.

Implements adversarial training where a discriminator learns to estimate
perceptual quality metrics (PESQ or STOI), and a generator is trained to
maximize those estimated scores. Uses sub-stage management to alternate
between discriminator and generator updates.

Reference: Fu et al., "MetricGAN+: An Improved Version of MetricGAN for
Speech Enhancement" (Interspeech 2021).

Authors:
    Based on SpeechBrain recipe by Szu-Wei Fu, Peter Plantinga.
"""

import logging
import os
import pickle
from enum import Enum, auto
from typing import Any, Dict, List, Optional

import torch
import torchaudio

import speechbrain as sb
from speechbrain.dataio.sampler import ReproducibleWeightedRandomSampler
from speechbrain.nnet.loss.stoi_loss import stoi_loss
from speechbrain.processing.features import spectral_magnitude
from speechbrain.utils.metric_stats import MetricStats

logger = logging.getLogger(__name__)


def pesq_eval(pred_wav: torch.Tensor, target_wav: torch.Tensor) -> float:
    """Compute normalized PESQ score (mapped to 0-1 range).

    Args:
        pred_wav: Predicted waveform tensor.
        target_wav: Target clean waveform tensor.

    Returns:
        Normalized PESQ score in [0, 1].
    """
    from pesq import pesq
    return (pesq(fs=16000, ref=target_wav.numpy(), deg=pred_wav.numpy(), mode="wb") + 0.5) / 5


class SubStage(Enum):
    """Training sub-stages for MetricGAN adversarial training."""
    GENERATOR = auto()
    CURRENT = auto()
    HISTORICAL = auto()


class MetricGanBrain(sb.Brain):
    """Brain subclass implementing MetricGAN+ speech enhancement.

    This class manages the adversarial training loop between a generator
    (speech enhancer) and a discriminator (quality metric estimator).
    Training alternates between three sub-stages per epoch:

    1. CURRENT: Train discriminator on current batch outputs.
    2. HISTORICAL: Train discriminator on buffered historical outputs.
    3. GENERATOR: Train generator to maximize discriminator scores.

    Attributes:
        train_set: Training dataset reference (needed for discriminator training).
        historical_set: Dictionary of historically enhanced wavs and their scores.
        noisy_scores: Cached quality scores for noisy utterances.
        batch_size: Current training batch size.
        sub_stage: Current training sub-stage.
    """

    def load_history(self) -> None:
        """Load historical enhanced samples from disk if available."""
        if os.path.isfile(self.hparams.historical_file):
            with open(self.hparams.historical_file, "rb") as fp:
                self.historical_set = pickle.load(fp)

    def compute_feats(self, wavs: torch.Tensor) -> torch.Tensor:
        """Compute log-magnitude spectral features from waveforms.

        Args:
            wavs: Input waveform tensor [batch, time].

        Returns:
            Log-magnitude spectrogram [batch, time, freq].
        """
        feats = self.hparams.compute_STFT(wavs)
        feats = spectral_magnitude(feats, power=0.5)
        feats = torch.log1p(feats)
        return feats

    def compute_forward(self, batch, stage):
        """Generate enhanced speech from noisy input.

        For HISTORICAL sub-stage, loads previously enhanced audio.
        Otherwise, applies the generator's spectral mask to noisy input.

        Args:
            batch: Input batch with noisy_sig or enh_sig fields.
            stage: Current SpeechBrain training stage.

        Returns:
            Enhanced waveform tensor [batch, time].
        """
        batch = batch.to(self.device)

        if self.sub_stage == SubStage.HISTORICAL:
            predict_wav, lens = batch.enh_sig
        else:
            noisy_wav, lens = batch.noisy_sig
            noisy_spec = self.compute_feats(noisy_wav)

            # Predict spectral mask via signal approximation (SA)
            mask = self.modules.generator(noisy_spec, lengths=lens)
            mask = mask.clamp(min=self.hparams.min_mask).squeeze(2)
            predict_spec = torch.mul(mask, noisy_spec)

            # Resynthesize waveform from enhanced spectrum
            predict_wav = self.hparams.resynth(
                torch.expm1(predict_spec), noisy_wav
            )

        return predict_wav

    def compute_objectives(self, predictions, batch, stage, optim_name=""):
        """Compute loss for the current optimization target.

        Handles different loss computations depending on which component
        is being optimized (generator, discriminator on clean/enhanced/noisy).

        Args:
            predictions: Enhanced waveform from compute_forward.
            batch: Input batch with clean/noisy signals.
            stage: Current training stage.
            optim_name: One of "generator", "D_clean", "D_enh", "D_noisy".

        Returns:
            Loss tensor.
        """
        predict_wav = predictions
        predict_spec = self.compute_feats(predict_wav)

        clean_wav, lens = batch.clean_sig
        clean_spec = self.compute_feats(clean_wav)
        clean_paths = batch.clean_wav

        ids = self._compute_ids(batch.id, optim_name)

        if optim_name == "generator":
            target_score = torch.ones(self.batch_size, 1, device=self.device)
            est_score = self._est_score(predict_spec, clean_spec)
            self.mse_metric.append(
                ids, predict_spec, clean_spec, lens, reduction="batch"
            )
            mse_cost = self.hparams.compute_cost(predict_spec, clean_spec, lens)

        elif optim_name == "D_clean":
            target_score = torch.ones(self.batch_size, 1, device=self.device)
            est_score = self._est_score(clean_spec, clean_spec)

        elif optim_name == "D_enh" and self.sub_stage == SubStage.CURRENT:
            target_score = self._score(ids, predict_wav, clean_wav, lens)
            est_score = self._est_score(predict_spec, clean_spec)
            self._write_wavs(ids, predict_wav, clean_paths, target_score, lens)

        elif optim_name == "D_enh" and self.sub_stage == SubStage.HISTORICAL:
            target_score = batch.score.unsqueeze(1).float()
            est_score = self._est_score(predict_spec, clean_spec)

        elif optim_name == "D_noisy":
            noisy_wav, _ = batch.noisy_sig
            noisy_spec = self.compute_feats(noisy_wav)
            target_score = self._score(ids, noisy_wav, clean_wav, lens)
            est_score = self._est_score(noisy_spec, clean_spec)
            self._save_noisy_scores(ids, target_score)

        if stage == sb.Stage.TRAIN:
            cost = self.hparams.compute_cost(est_score, target_score)
            if optim_name == "generator":
                cost += self.hparams.mse_weight * mse_cost
                self.metrics["G"].append(cost.detach())
            else:
                self.metrics["D"].append(cost.detach())

        if stage != sb.Stage.TRAIN:
            cost = self.hparams.compute_si_snr(predict_wav, clean_wav, lens)
            self.stoi_metric.append(
                batch.id, predict_wav, clean_wav, lens, reduction="batch"
            )
            self.pesq_metric.append(
                batch.id, predict=predict_wav, target=clean_wav, lengths=lens
            )
            # Save enhanced wavs for evaluation
            lens_abs = lens * clean_wav.shape[1]
            for name, pred_wav, length in zip(batch.id, predict_wav, lens_abs):
                enhance_path = os.path.join(
                    self.hparams.enhanced_folder, name + ".wav"
                )
                torchaudio.save(
                    enhance_path,
                    torch.unsqueeze(pred_wav[: int(length)].cpu(), 0),
                    16000,
                )

        return cost

    def _compute_ids(self, batch_id: List[str], optim_name: str) -> List[str]:
        """Append epoch to IDs for discriminator enhanced-speech training."""
        if optim_name == "D_enh":
            return [f"{uid}@{self.epoch}" for uid in batch_id]
        return batch_id

    def _save_noisy_scores(self, batch_id: List[str], scores: torch.Tensor) -> None:
        """Cache quality scores for noisy utterances."""
        for i, score in zip(batch_id, scores):
            self.noisy_scores[i] = score

    def _score(
        self,
        batch_id: List[str],
        deg_wav: torch.Tensor,
        ref_wav: torch.Tensor,
        lens: torch.Tensor,
    ) -> torch.Tensor:
        """Compute actual perceptual metric score (PESQ or STOI).

        Uses cached scores when available to avoid redundant computation.

        Args:
            batch_id: Utterance IDs for the batch.
            deg_wav: Degraded waveform to score.
            ref_wav: Reference clean waveform.
            lens: Relative utterance lengths.

        Returns:
            Score tensor [batch, 1].
        """
        new_ids = [
            i for i, d in enumerate(batch_id)
            if d not in self.historical_set and d not in self.noisy_scores
        ]

        if len(new_ids) > 0:
            if self.hparams.target_metric == "pesq":
                self.target_metric.append(
                    ids=[batch_id[i] for i in new_ids],
                    predict=deg_wav[new_ids].detach(),
                    target=ref_wav[new_ids].detach(),
                    lengths=lens[new_ids],
                )
                score = torch.tensor(
                    [[s] for s in self.target_metric.scores], device=self.device
                )
            elif self.hparams.target_metric == "stoi":
                self.target_metric.append(
                    [batch_id[i] for i in new_ids],
                    deg_wav[new_ids],
                    ref_wav[new_ids],
                    lens[new_ids],
                    reduction="batch",
                )
                score = torch.tensor(
                    [[-s] for s in self.target_metric.scores], device=self.device
                )
            else:
                raise ValueError("target_metric must be 'pesq' or 'stoi'")

            self.target_metric.clear()

        final_score = []
        for i, d in enumerate(batch_id):
            if d in self.historical_set:
                final_score.append([self.historical_set[d]["score"]])
            elif d in self.noisy_scores:
                final_score.append([self.noisy_scores[d]])
            else:
                final_score.append([score[new_ids.index(i)]])

        return torch.tensor(final_score, device=self.device)

    def _est_score(
        self, deg_spec: torch.Tensor, ref_spec: torch.Tensor
    ) -> torch.Tensor:
        """Estimate quality score via the discriminator network.

        Args:
            deg_spec: Spectral features of degraded utterance.
            ref_spec: Spectral features of reference utterance.

        Returns:
            Estimated quality score tensor.
        """
        combined_spec = torch.cat(
            [deg_spec.unsqueeze(1), ref_spec.unsqueeze(1)], 1
        )
        return self.modules.discriminator(combined_spec)

    def _write_wavs(
        self,
        batch_id: List[str],
        wavs: torch.Tensor,
        clean_paths: List[str],
        scores: torch.Tensor,
        lens: torch.Tensor,
    ) -> None:
        """Save enhanced wavs and scores for historical discriminator training.

        Args:
            batch_id: Utterance IDs.
            wavs: Enhanced waveforms.
            clean_paths: Paths to corresponding clean wavs.
            scores: Actual quality scores.
            lens: Relative utterance lengths.
        """
        lens = lens * wavs.shape[1]
        record = {}
        for i, (name, pred_wav, clean_path, length) in enumerate(
            zip(batch_id, wavs, clean_paths, lens)
        ):
            path = os.path.join(self.hparams.MetricGAN_folder, name + ".wav")
            data = torch.unsqueeze(pred_wav[: int(length)].cpu(), 0)
            torchaudio.save(path, data.detach(), self.hparams.Sample_rate)
            record[name] = {
                "enh_wav": path,
                "score": float(scores[i][0]),
                "clean_wav": clean_path,
            }

        self.historical_set.update(record)
        with open(self.hparams.historical_file, "wb") as fp:
            pickle.dump(self.historical_set, fp)

    def fit_batch(self, batch):
        """Compute gradients and update either discriminator or generator.

        The update target depends on the current sub-stage:
        - CURRENT: Update discriminator on clean, enhanced, and noisy.
        - HISTORICAL: Update discriminator on historical enhanced samples.
        - GENERATOR: Update generator to maximize estimated scores.

        Args:
            batch: Input training batch.

        Returns:
            Detached loss value.
        """
        predictions = self.compute_forward(batch, sb.Stage.TRAIN)
        loss_tracker = 0

        if self.sub_stage == SubStage.CURRENT:
            for mode in ["clean", "enh", "noisy"]:
                loss = self.compute_objectives(
                    predictions, batch, sb.Stage.TRAIN, f"D_{mode}"
                )
                self.d_optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    self.modules.parameters(), self.max_grad_norm
                )
                self.d_optimizer.step()
                loss_tracker += loss.detach() / 3

        elif self.sub_stage == SubStage.HISTORICAL:
            loss = self.compute_objectives(
                predictions, batch, sb.Stage.TRAIN, "D_enh"
            )
            self.d_optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                self.modules.parameters(), self.max_grad_norm
            )
            self.d_optimizer.step()
            loss_tracker += loss.detach()

        elif self.sub_stage == SubStage.GENERATOR:
            # Clamp learnable sigmoid to prevent gradient explosion
            for name, param in self.modules.generator.named_parameters():
                if "Learnable_sigmoid" in name:
                    param.data = torch.clamp(param, max=3.5)
                    param.data[param != param] = 3.5  # Replace NaN

            loss = self.compute_objectives(
                predictions, batch, sb.Stage.TRAIN, "generator"
            )
            self.g_optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                self.modules.parameters(), self.max_grad_norm
            )
            self.g_optimizer.step()
            loss_tracker += loss.detach()

        return loss_tracker

    def on_stage_start(self, stage, epoch=None):
        """Initialize metrics and run discriminator pre-training.

        At the start of each generator training epoch, the discriminator
        is first trained for a full pass through current and historical data.
        """
        self.mse_metric = MetricStats(metric=self.hparams.compute_cost)
        self.metrics = {"G": [], "D": []}

        if stage == sb.Stage.TRAIN:
            if self.hparams.target_metric == "pesq":
                self.target_metric = MetricStats(
                    metric=pesq_eval,
                    n_jobs=self.hparams.n_jobs,
                    batch_eval=False,
                )
            elif self.hparams.target_metric == "stoi":
                self.target_metric = MetricStats(metric=stoi_loss)
            else:
                raise ValueError("target_metric must be 'pesq' or 'stoi'")

            if self.sub_stage == SubStage.GENERATOR:
                self.epoch = epoch
                self._train_discriminator()
                self.sub_stage = SubStage.GENERATOR
                logger.info("Generator training by current data...")

        if stage != sb.Stage.TRAIN:
            self.pesq_metric = MetricStats(
                metric=pesq_eval,
                n_jobs=self.hparams.n_jobs,
                batch_eval=False,
            )
            self.stoi_metric = MetricStats(metric=stoi_loss)

    def _train_discriminator(self) -> None:
        """Run three data passes to update the discriminator.

        1. Current data: Update on clean, enhanced, and noisy pairs.
        2. Historical data: Update on previously enhanced samples.
        3. Current data again: Final refinement pass.
        """
        from src.data.dataset import enhanced_pipeline

        logger.info("Discriminator training by current data...")
        self.sub_stage = SubStage.CURRENT
        self.fit(
            range(1),
            self.train_set,
            train_loader_kwargs=self.hparams.dataloader_options,
        )

        if self.historical_set:
            logger.info("Discriminator training by historical data...")
            self.sub_stage = SubStage.HISTORICAL
            self.fit(
                range(1),
                self.historical_set,
                train_loader_kwargs=self.hparams.dataloader_options,
            )

        logger.info("Discriminator training by current data again...")
        self.sub_stage = SubStage.CURRENT
        self.fit(
            range(1),
            self.train_set,
            train_loader_kwargs=self.hparams.dataloader_options,
        )

    def on_stage_end(self, stage, stage_loss, epoch=None):
        """Log metrics and save checkpoints at epoch end."""
        if self.sub_stage != SubStage.GENERATOR:
            return

        if stage == sb.Stage.TRAIN:
            self.train_loss = stage_loss
            g_loss = torch.tensor(self.metrics["G"])
            d_loss = torch.tensor(self.metrics["D"])
            logger.info(f"Avg G loss: {torch.mean(g_loss):.3f}")
            logger.info(f"Avg D loss: {torch.mean(d_loss):.3f}")
        else:
            stats = {
                "SI-SNR": -stage_loss,
                "pesq": 5 * self.pesq_metric.summarize("average") - 0.5,
                "stoi": -self.stoi_metric.summarize("average"),
            }

        if stage == sb.Stage.VALID:
            self.hparams.train_logger.log_stats(
                {"Epoch": epoch},
                train_stats={"loss": self.train_loss},
                valid_stats=stats,
            )
            self.checkpointer.save_and_keep_only(
                meta=stats, max_keys=[self.hparams.target_metric]
            )

        if stage == sb.Stage.TEST:
            self.hparams.train_logger.log_stats(
                {"Epoch loaded": self.hparams.epoch_counter.current},
                test_stats=stats,
            )

    def make_dataloader(self, dataset, stage, ckpt_prefix="dataloader-", **loader_kwargs):
        """Override dataloader creation for custom sampling.

        Uses ReproducibleWeightedRandomSampler to ensure discriminator and
        generator see the same samples within an epoch.
        """
        if stage == sb.Stage.TRAIN:
            from src.data.dataset import enhanced_pipeline

            if self.sub_stage == SubStage.HISTORICAL:
                dataset = sb.dataio.dataset.DynamicItemDataset(
                    data=dataset,
                    dynamic_items=[enhanced_pipeline],
                    output_keys=["id", "enh_sig", "clean_sig", "score", "clean_wav"],
                )
                samples = max(round(len(dataset) * self.hparams.history_portion), 1)
            else:
                samples = self.hparams.number_of_samples

            epoch = self.hparams.epoch_counter.current
            weights = torch.ones(len(dataset))
            replacement = samples > len(dataset)
            sampler = ReproducibleWeightedRandomSampler(
                weights, epoch=epoch, replacement=replacement, num_samples=samples
            )
            loader_kwargs["sampler"] = sampler

            if self.sub_stage == SubStage.GENERATOR:
                self.train_sampler = sampler

        return super().make_dataloader(dataset, stage, ckpt_prefix, **loader_kwargs)

    def on_fit_start(self):
        """Only run on_fit_start for generator training (skip for D)."""
        if self.sub_stage == SubStage.GENERATOR:
            super().on_fit_start()

    def init_optimizers(self):
        """Initialize separate optimizers for generator and discriminator."""
        self.g_optimizer = self.hparams.g_opt_class(
            self.modules.generator.parameters()
        )
        self.d_optimizer = self.hparams.d_opt_class(
            self.modules.discriminator.parameters()
        )
        if self.checkpointer is not None:
            self.checkpointer.add_recoverable("g_opt", self.g_optimizer)
            self.checkpointer.add_recoverable("d_opt", self.d_optimizer)

    def zero_grad(self, set_to_none=False):
        """Zero gradients for both optimizers."""
        self.g_optimizer.zero_grad(set_to_none)
        self.d_optimizer.zero_grad(set_to_none)
