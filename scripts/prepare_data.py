#!/usr/bin/env python3
"""
Prepare the Voicebank-DEMAND dataset for speech enhancement training.

Downloads (if needed) and creates JSON manifest files mapping noisy
utterances to their clean references. Splits data into train,
validation, and test sets based on speaker identity.

Usage:
    python scripts/prepare_data.py \
        --data_folder /path/to/noisy-vctk-16k \
        --save_folder /path/to/output

    # With custom validation speaker count
    python scripts/prepare_data.py \
        --data_folder /path/to/noisy-vctk-16k \
        --save_folder /path/to/output \
        --valid_speakers 3
"""

import argparse
import logging
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.data.voicebank_prepare import prepare_voicebank

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--data_folder",
        type=str,
        required=True,
        help="Path to the Voicebank-DEMAND dataset root directory.",
    )
    parser.add_argument(
        "--save_folder",
        type=str,
        required=True,
        help="Directory where train.json, valid.json, test.json will be saved.",
    )
    parser.add_argument(
        "--valid_speakers",
        type=int,
        default=2,
        help="Number of speakers held out for validation (default: 2).",
    )
    args = parser.parse_args()

    logger.info(f"Preparing Voicebank-DEMAND data from: {args.data_folder}")
    logger.info(f"Output directory: {args.save_folder}")
    logger.info(f"Validation speakers: {args.valid_speakers}")

    prepare_voicebank(
        data_folder=args.data_folder,
        save_folder=args.save_folder,
        valid_speaker_count=args.valid_speakers,
    )

    logger.info("Data preparation completed successfully!")


if __name__ == "__main__":
    main()
