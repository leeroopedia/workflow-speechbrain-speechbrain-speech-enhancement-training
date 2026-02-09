"""
Speech quality evaluation metrics for speech enhancement.

Provides wrappers for standard speech enhancement metrics including
PESQ (Perceptual Evaluation of Speech Quality), STOI (Short-Time
Objective Intelligibility), and composite measures (CSIG, CBAK, COVL).

References:
    - ITU-T P.862: PESQ standard
    - Taal et al., "An Algorithm for Intelligibility Prediction of
      Time-Frequency Weighted Noisy Speech" (2011) for STOI
    - Hu & Loizou, "Evaluation of Objective Quality Measures for
      Speech Enhancement" (2008) for composite metrics
"""

import logging
from typing import Dict, Optional

import numpy as np

logger = logging.getLogger(__name__)


def compute_pesq(
    ref_wav: np.ndarray,
    deg_wav: np.ndarray,
    sample_rate: int = 16000,
    mode: str = "wb",
) -> float:
    """Compute PESQ (Perceptual Evaluation of Speech Quality).

    Args:
        ref_wav: Reference (clean) waveform as numpy array.
        deg_wav: Degraded (enhanced/noisy) waveform as numpy array.
        sample_rate: Audio sample rate in Hz.
        mode: PESQ mode, "wb" for wideband (16kHz) or "nb" for narrowband (8kHz).

    Returns:
        PESQ score in range [-0.5, 4.5] (wideband) or [0.5, 4.5] (narrowband).
    """
    from pesq import pesq
    return pesq(fs=sample_rate, ref=ref_wav, deg=deg_wav, mode=mode)


def compute_stoi(
    ref_wav: np.ndarray,
    deg_wav: np.ndarray,
    sample_rate: int = 16000,
    extended: bool = False,
) -> float:
    """Compute STOI (Short-Time Objective Intelligibility).

    Args:
        ref_wav: Reference (clean) waveform as numpy array.
        deg_wav: Degraded waveform as numpy array.
        sample_rate: Audio sample rate in Hz.
        extended: If True, use extended STOI (ESTOI).

    Returns:
        STOI score in range [0, 1].
    """
    from pystoi import stoi
    return stoi(ref_wav, deg_wav, sample_rate, extended=extended)


def compute_composite(
    ref_wav: np.ndarray,
    deg_wav: np.ndarray,
    sample_rate: int = 16000,
) -> Dict[str, float]:
    """Compute composite evaluation metrics (CSIG, CBAK, COVL).

    These are linear combinations of individual metrics that correlate
    well with subjective quality ratings on a 1-5 MOS scale.

    - CSIG: Signal distortion (higher is better)
    - CBAK: Background noise intrusiveness (higher is better)
    - COVL: Overall quality (higher is better)

    Args:
        ref_wav: Reference (clean) waveform as numpy array.
        deg_wav: Degraded waveform as numpy array.
        sample_rate: Audio sample rate in Hz.

    Returns:
        Dictionary with keys "pesq", "csig", "cbak", "covl".
    """
    pesq_score = compute_pesq(ref_wav, deg_wav, sample_rate)

    # Composite metric formulas from Hu & Loizou (2008)
    # These require the WSS (Weighted Spectral Slope) and LLR
    # (Log Likelihood Ratio) in addition to PESQ.
    # Simplified version using PESQ as primary input:
    wss = _compute_wss(ref_wav, deg_wav, sample_rate)
    llr = _compute_llr(ref_wav, deg_wav, sample_rate)

    csig = 3.093 - 1.029 * llr + 0.603 * pesq_score - 0.009 * wss
    cbak = 1.634 + 0.478 * pesq_score - 0.007 * wss + 0.063 * llr
    covl = 1.594 + 0.805 * pesq_score - 0.512 * llr - 0.007 * wss

    # Clamp to valid MOS range [1, 5]
    csig = max(1.0, min(5.0, csig))
    cbak = max(1.0, min(5.0, cbak))
    covl = max(1.0, min(5.0, covl))

    return {
        "pesq": pesq_score,
        "csig": csig,
        "cbak": cbak,
        "covl": covl,
    }


def _compute_wss(
    ref_wav: np.ndarray,
    deg_wav: np.ndarray,
    sample_rate: int,
    frame_len: float = 0.025,
    frame_shift: float = 0.010,
) -> float:
    """Compute Weighted Spectral Slope (WSS) distance.

    Args:
        ref_wav: Reference waveform.
        deg_wav: Degraded waveform.
        sample_rate: Sample rate in Hz.
        frame_len: Frame length in seconds.
        frame_shift: Frame shift in seconds.

    Returns:
        Average WSS distance.
    """
    from scipy.signal import get_window
    from scipy.fft import fft

    frame_samples = int(frame_len * sample_rate)
    shift_samples = int(frame_shift * sample_rate)

    # Ensure equal length
    min_len = min(len(ref_wav), len(deg_wav))
    ref_wav = ref_wav[:min_len]
    deg_wav = deg_wav[:min_len]

    n_frames = (min_len - frame_samples) // shift_samples + 1
    if n_frames < 1:
        return 0.0

    window = get_window("hamming", frame_samples)
    n_fft = 2 ** int(np.ceil(np.log2(frame_samples)))
    n_bands = 25  # Number of critical bands

    wss_total = 0.0
    for i in range(n_frames):
        start = i * shift_samples
        ref_frame = ref_wav[start : start + frame_samples] * window
        deg_frame = deg_wav[start : start + frame_samples] * window

        ref_spec = np.abs(fft(ref_frame, n_fft)[: n_fft // 2 + 1]) ** 2
        deg_spec = np.abs(fft(deg_frame, n_fft)[: n_fft // 2 + 1]) ** 2

        # Avoid log(0)
        ref_spec = np.maximum(ref_spec, 1e-10)
        deg_spec = np.maximum(deg_spec, 1e-10)

        # Compute spectral slope difference (simplified)
        ref_slope = np.diff(10 * np.log10(ref_spec))
        deg_slope = np.diff(10 * np.log10(deg_spec))

        wss_total += np.mean((ref_slope - deg_slope) ** 2)

    return wss_total / n_frames


def _compute_llr(
    ref_wav: np.ndarray,
    deg_wav: np.ndarray,
    sample_rate: int,
    frame_len: float = 0.025,
    frame_shift: float = 0.010,
    lpc_order: int = 12,
) -> float:
    """Compute Log Likelihood Ratio (LLR) from LP coefficients.

    Args:
        ref_wav: Reference waveform.
        deg_wav: Degraded waveform.
        sample_rate: Sample rate in Hz.
        frame_len: Frame length in seconds.
        frame_shift: Frame shift in seconds.
        lpc_order: Order of linear prediction analysis.

    Returns:
        Average LLR distance.
    """
    from scipy.signal import lfilter, get_window

    frame_samples = int(frame_len * sample_rate)
    shift_samples = int(frame_shift * sample_rate)

    min_len = min(len(ref_wav), len(deg_wav))
    ref_wav = ref_wav[:min_len]
    deg_wav = deg_wav[:min_len]

    n_frames = (min_len - frame_samples) // shift_samples + 1
    if n_frames < 1:
        return 0.0

    window = get_window("hamming", frame_samples)
    llr_total = 0.0

    for i in range(n_frames):
        start = i * shift_samples
        ref_frame = ref_wav[start : start + frame_samples] * window
        deg_frame = deg_wav[start : start + frame_samples] * window

        # Compute LP coefficients via autocorrelation method
        ref_lpc = _levinson_durbin(ref_frame, lpc_order)
        deg_lpc = _levinson_durbin(deg_frame, lpc_order)

        if ref_lpc is None or deg_lpc is None:
            continue

        # Compute autocorrelation matrix of reference
        ref_acf = np.correlate(ref_frame, ref_frame, mode="full")
        mid = len(ref_acf) // 2
        r = ref_acf[mid : mid + lpc_order + 1]

        # LLR = log(a_d' R a_d / a_r' R a_r)
        num = np.dot(deg_lpc, np.convolve(r[:lpc_order + 1], deg_lpc[::-1], mode="same")[:lpc_order + 1])
        den = np.dot(ref_lpc, np.convolve(r[:lpc_order + 1], ref_lpc[::-1], mode="same")[:lpc_order + 1])

        if den > 0 and num > 0:
            llr = np.log(num / den)
            llr = min(llr, 2.0)  # Clamp extreme values
            llr_total += max(llr, 0.0)

    return llr_total / max(n_frames, 1)


def _levinson_durbin(signal: np.ndarray, order: int) -> Optional[np.ndarray]:
    """Compute LP coefficients using Levinson-Durbin recursion.

    Args:
        signal: Input signal frame.
        order: LP analysis order.

    Returns:
        LP coefficient vector of length order+1, or None if unstable.
    """
    acf = np.correlate(signal, signal, mode="full")
    mid = len(acf) // 2
    r = acf[mid : mid + order + 1]

    if r[0] <= 0:
        return None

    a = np.zeros(order + 1)
    a[0] = 1.0
    e = r[0]

    for i in range(1, order + 1):
        lambda_val = -np.sum(a[:i] * r[i:0:-1]) / e
        a[1 : i + 1] = a[1 : i + 1] + lambda_val * a[i - 1 :: -1][:i]
        a[i] = lambda_val  # This line is not needed due to above but kept for clarity
        e *= 1 - lambda_val ** 2
        if e <= 0:
            return None

    return a
