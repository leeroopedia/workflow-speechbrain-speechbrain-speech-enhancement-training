"""
Utility functions for experiment setup and file management.
"""

import logging
import os
from typing import Optional

import speechbrain as sb

logger = logging.getLogger(__name__)


def create_folder(folder: str) -> None:
    """Create a directory if it does not exist.

    Args:
        folder: Path to the directory to create.
    """
    os.makedirs(folder, exist_ok=True)


def setup_experiment(
    hparams: dict,
    hparams_file: str,
    overrides: Optional[str] = None,
) -> None:
    """Create experiment directory and setup tensorboard logging.

    Args:
        hparams: Loaded hyperparameters dictionary.
        hparams_file: Path to the YAML hyperparameters file.
        overrides: Command-line override string.
    """
    sb.create_experiment_directory(
        experiment_directory=hparams["output_folder"],
        hyperparams_to_save=hparams_file,
        overrides=overrides,
    )

    if hparams.get("use_tensorboard", False):
        from speechbrain.utils.train_logger import TensorboardLogger

        hparams["tensorboard_train_logger"] = TensorboardLogger(
            hparams["tensorboard_logs"]
        )

    # Create folder for enhanced output wavs
    create_folder(hparams["enhanced_folder"])
    logger.info(f"Experiment directory: {hparams['output_folder']}")
