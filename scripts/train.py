#!/usr/bin/env python3
"""
Train a speech enhancement model using SpeechBrain.

Supports three enhancement approaches:
    - MetricGAN+: GAN-based training optimizing perceptual metrics
    - Spectral mask: Predict and apply time-frequency masks
    - Waveform map: Direct time-domain waveform mapping

Usage:
    # MetricGAN+ training
    python scripts/train.py config/metricgan.yaml --data_folder /path/to/voicebank

    # Spectral mask training
    python scripts/train.py config/spectral_mask.yaml --data_folder /path/to/voicebank

    # Waveform mapping training
    python scripts/train.py config/waveform_map.yaml --data_folder /path/to/voicebank

    # With command-line overrides
    python scripts/train.py config/spectral_mask.yaml --data_folder /data --number_of_epochs 100

    # Show help
    python scripts/train.py config/spectral_mask.yaml --help
"""

import logging
import os
import shutil
import sys

# Add project root to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import speechbrain as sb
from hyperpyyaml import load_hyperpyyaml
from speechbrain.utils.distributed import run_on_main

from src.data.dataset import build_datasets
from src.data.voicebank_prepare import prepare_voicebank
from src.training.metricgan_brain import MetricGanBrain, SubStage
from src.training.spectral_mask_brain import SpectralMaskBrain
from src.training.waveform_map_brain import WaveformMapBrain
from src.utils.helpers import create_folder, setup_experiment

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def detect_method(hparams: dict) -> str:
    """Detect which enhancement method is configured.

    Args:
        hparams: Loaded hyperparameters dictionary.

    Returns:
        One of "metricgan", "spectral_mask", or "waveform_map".
    """
    modules = hparams.get("modules", {})
    if "generator" in modules and "discriminator" in modules:
        return "metricgan"
    # Check if STFT/resynth are configured (spectral method)
    if "compute_STFT" in hparams:
        return "spectral_mask"
    return "waveform_map"


def train_metricgan(hparams: dict, run_opts: dict, datasets: dict) -> None:
    """Run MetricGAN+ adversarial training.

    Args:
        hparams: Hyperparameters dictionary.
        run_opts: Runtime options (device, etc.).
        datasets: Dictionary with train/valid/test datasets.
    """
    se_brain = MetricGanBrain(
        modules=hparams["modules"],
        hparams=hparams,
        run_opts=run_opts,
        checkpointer=hparams["checkpointer"],
    )
    se_brain.train_set = datasets["train"]
    se_brain.historical_set = {}
    se_brain.noisy_scores = {}
    se_brain.batch_size = hparams["dataloader_options"]["batch_size"]
    se_brain.sub_stage = SubStage.GENERATOR
    se_brain.max_grad_norm = hparams.get("max_grad_norm", 5.0)

    # Initialize or clear MetricGAN folder
    if not os.path.isfile(hparams["historical_file"]):
        if os.path.isdir(hparams["MetricGAN_folder"]):
            shutil.rmtree(hparams["MetricGAN_folder"])
    run_on_main(create_folder, kwargs={"folder": hparams["MetricGAN_folder"]})

    se_brain.load_history()

    logger.info("Starting MetricGAN+ training...")
    se_brain.fit(
        epoch_counter=se_brain.hparams.epoch_counter,
        train_set=datasets["train"],
        valid_set=datasets["valid"],
        train_loader_kwargs=hparams["dataloader_options"],
        valid_loader_kwargs=hparams.get(
            "valid_dataloader_options", hparams["dataloader_options"]
        ),
    )

    logger.info("Evaluating on test set...")
    se_brain.evaluate(
        test_set=datasets["test"],
        max_key=hparams["target_metric"],
        test_loader_kwargs=hparams["dataloader_options"],
    )


def train_conventional(
    hparams: dict, run_opts: dict, datasets: dict, method: str
) -> None:
    """Run conventional (non-GAN) training for spectral mask or waveform map.

    Args:
        hparams: Hyperparameters dictionary.
        run_opts: Runtime options.
        datasets: Dictionary with train/valid/test datasets.
        method: Either "spectral_mask" or "waveform_map".
    """
    BrainClass = SpectralMaskBrain if method == "spectral_mask" else WaveformMapBrain

    se_brain = BrainClass(
        modules=hparams["modules"],
        opt_class=hparams["opt_class"],
        hparams=hparams,
        run_opts=run_opts,
        checkpointer=hparams["checkpointer"],
    )

    logger.info(f"Starting {method} training...")
    se_brain.fit(
        epoch_counter=se_brain.hparams.epoch_counter,
        train_set=datasets["train"],
        valid_set=datasets["valid"],
        train_loader_kwargs=hparams["dataloader_options"],
        valid_loader_kwargs=hparams["dataloader_options"],
    )

    logger.info("Evaluating on test set...")
    se_brain.evaluate(
        test_set=datasets["test"],
        max_key="pesq",
        test_loader_kwargs=hparams["dataloader_options"],
    )


def main():
    # Parse SpeechBrain-style arguments
    hparams_file, run_opts, overrides = sb.parse_arguments(sys.argv[1:])

    with open(hparams_file, encoding="utf-8") as fin:
        hparams = load_hyperpyyaml(fin, overrides)

    # Initialize distributed training if needed
    sb.utils.distributed.ddp_init_group(run_opts)

    # Detect method from config
    method = detect_method(hparams)
    logger.info(f"Detected enhancement method: {method}")

    # Data preparation
    run_on_main(
        prepare_voicebank,
        kwargs={
            "data_folder": hparams["data_folder"],
            "save_folder": hparams.get("output_folder", hparams["data_folder"]),
            "skip_prep": hparams.get("skip_prep", False),
        },
    )

    # Build datasets
    use_joint = method == "metricgan"
    datasets = build_datasets(hparams, use_joint_pipeline=use_joint)

    # Setup experiment directory and logging
    setup_experiment(hparams, hparams_file, overrides)

    # Train
    if method == "metricgan":
        train_metricgan(hparams, run_opts, datasets)
    else:
        train_conventional(hparams, run_opts, datasets, method)

    logger.info("Training completed successfully!")


if __name__ == "__main__":
    main()
