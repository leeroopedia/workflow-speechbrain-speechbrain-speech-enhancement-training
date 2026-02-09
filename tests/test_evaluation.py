"""Tests for evaluation metrics."""

import numpy as np
import pytest


def test_pesq_score_range():
    """PESQ score should be in valid range for identical signals."""
    from src.evaluation.metrics import compute_pesq

    # Create a simple test signal
    np.random.seed(42)
    duration_s = 1.0
    sample_rate = 16000
    t = np.linspace(0, duration_s, int(sample_rate * duration_s), endpoint=False)
    ref = (0.5 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)

    # Identical signals should have high PESQ
    score = compute_pesq(ref, ref, sample_rate)
    assert score >= 4.0, f"PESQ for identical signals should be >= 4.0, got {score}"


def test_stoi_identical_signals():
    """STOI of identical signals should be close to 1.0."""
    from src.evaluation.metrics import compute_stoi

    np.random.seed(42)
    sample_rate = 16000
    ref = np.random.randn(sample_rate).astype(np.float32) * 0.1

    score = compute_stoi(ref, ref, sample_rate)
    assert score > 0.99, f"STOI for identical signals should be > 0.99, got {score}"


def test_composite_metrics_range():
    """Composite metrics should be in [1, 5] MOS range."""
    from src.evaluation.metrics import compute_composite

    np.random.seed(42)
    sample_rate = 16000
    t = np.linspace(0, 1.0, sample_rate, endpoint=False)
    ref = (0.5 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)

    result = compute_composite(ref, ref, sample_rate)

    assert "pesq" in result
    assert "csig" in result
    assert "cbak" in result
    assert "covl" in result
    assert 1.0 <= result["csig"] <= 5.0
    assert 1.0 <= result["cbak"] <= 5.0
    assert 1.0 <= result["covl"] <= 5.0
