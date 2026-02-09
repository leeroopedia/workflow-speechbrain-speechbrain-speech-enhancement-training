#!/usr/bin/env python3
"""
Evaluate enhanced speech quality using standard metrics.

Computes PESQ, STOI, and composite metrics (CSIG, CBAK, COVL)
for enhanced audio files against clean references.

Usage:
    # Evaluate a directory of enhanced files against clean references
    python scripts/evaluate.py \
        --enhanced_dir results/metricgan/4234/enhanced_wavs \
        --clean_dir /path/to/voicebank/clean_testset_wav_16k \
        --sample_rate 16000

    # Evaluate with composite metrics
    python scripts/evaluate.py \
        --enhanced_dir results/spectral_mask/4234/enhanced_wavs \
        --clean_dir /path/to/voicebank/clean_testset_wav_16k \
        --compute_composite
"""

import argparse
import csv
import logging
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import torchaudio

from src.evaluation.metrics import compute_pesq, compute_stoi, compute_composite

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def evaluate_directory(
    enhanced_dir: str,
    clean_dir: str,
    sample_rate: int = 16000,
    output_csv: str = None,
    do_composite: bool = False,
) -> dict:
    """Evaluate all enhanced files in a directory against clean references.

    Args:
        enhanced_dir: Directory containing enhanced .wav files.
        clean_dir: Directory containing clean reference .wav files.
        sample_rate: Audio sample rate in Hz.
        output_csv: Optional path to write per-utterance results.
        do_composite: If True, also compute composite metrics.

    Returns:
        Dictionary of average metric scores.
    """
    enhanced_files = sorted(
        f for f in os.listdir(enhanced_dir) if f.endswith(".wav")
    )

    if not enhanced_files:
        logger.error(f"No .wav files found in {enhanced_dir}")
        return {}

    results = []
    pesq_scores = []
    stoi_scores = []
    csig_scores = []
    cbak_scores = []
    covl_scores = []

    for filename in enhanced_files:
        enhanced_path = os.path.join(enhanced_dir, filename)
        clean_path = os.path.join(clean_dir, filename)

        if not os.path.exists(clean_path):
            logger.warning(f"Clean reference not found for {filename}, skipping.")
            continue

        enh_wav, sr = torchaudio.load(enhanced_path)
        clean_wav, sr_clean = torchaudio.load(clean_path)

        enh_np = enh_wav.squeeze().numpy()
        clean_np = clean_wav.squeeze().numpy()

        # Ensure equal length
        min_len = min(len(enh_np), len(clean_np))
        enh_np = enh_np[:min_len]
        clean_np = clean_np[:min_len]

        try:
            pesq_val = compute_pesq(clean_np, enh_np, sample_rate)
            pesq_scores.append(pesq_val)
        except Exception as e:
            logger.warning(f"PESQ failed for {filename}: {e}")
            pesq_val = None

        try:
            stoi_val = compute_stoi(clean_np, enh_np, sample_rate)
            stoi_scores.append(stoi_val)
        except Exception as e:
            logger.warning(f"STOI failed for {filename}: {e}")
            stoi_val = None

        entry = {"filename": filename, "pesq": pesq_val, "stoi": stoi_val}

        if do_composite:
            try:
                comp = compute_composite(clean_np, enh_np, sample_rate)
                entry.update(comp)
                csig_scores.append(comp["csig"])
                cbak_scores.append(comp["cbak"])
                covl_scores.append(comp["covl"])
            except Exception as e:
                logger.warning(f"Composite metrics failed for {filename}: {e}")

        results.append(entry)

    # Compute averages
    avg = {}
    if pesq_scores:
        avg["pesq"] = np.mean(pesq_scores)
    if stoi_scores:
        avg["stoi"] = np.mean(stoi_scores)
    if csig_scores:
        avg["csig"] = np.mean(csig_scores)
    if cbak_scores:
        avg["cbak"] = np.mean(cbak_scores)
    if covl_scores:
        avg["covl"] = np.mean(covl_scores)

    logger.info("=" * 50)
    logger.info("Evaluation Results (averages):")
    for metric, value in avg.items():
        logger.info(f"  {metric.upper():>6s}: {value:.4f}")
    logger.info(f"  Files evaluated: {len(results)}")
    logger.info("=" * 50)

    # Write per-utterance CSV
    if output_csv and results:
        fieldnames = list(results[0].keys())
        with open(output_csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(results)
        logger.info(f"Per-utterance results written to {output_csv}")

    return avg


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--enhanced_dir",
        type=str,
        required=True,
        help="Directory containing enhanced .wav files.",
    )
    parser.add_argument(
        "--clean_dir",
        type=str,
        required=True,
        help="Directory containing clean reference .wav files.",
    )
    parser.add_argument(
        "--sample_rate",
        type=int,
        default=16000,
        help="Audio sample rate in Hz (default: 16000).",
    )
    parser.add_argument(
        "--output_csv",
        type=str,
        default=None,
        help="Path to write per-utterance results CSV.",
    )
    parser.add_argument(
        "--compute_composite",
        action="store_true",
        help="Also compute CSIG, CBAK, COVL composite metrics.",
    )
    args = parser.parse_args()

    evaluate_directory(
        enhanced_dir=args.enhanced_dir,
        clean_dir=args.clean_dir,
        sample_rate=args.sample_rate,
        output_csv=args.output_csv,
        do_composite=args.compute_composite,
    )


if __name__ == "__main__":
    main()
