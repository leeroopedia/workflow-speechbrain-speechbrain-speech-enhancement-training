# SpeechBrain Speech Enhancement Training

> Train neural speech enhancement models to remove noise from degraded speech recordings using MetricGAN+, spectral masking, or waveform mapping approaches.

## Overview

### What is this?

This workflow trains deep learning models that take noisy speech audio as input and produce clean, enhanced audio as output. It provides three distinct approaches to speech enhancement, all built on the [SpeechBrain](https://speechbrain.github.io/) toolkit, letting you choose the method that best fits your quality targets and computational budget.

### Why use this?

Real-world speech recordings are often degraded by background noise, reverberation, or other acoustic interference. This makes them difficult for humans to understand and degrades the performance of downstream systems like automatic speech recognition (ASR) and speaker verification. Training a speech enhancement model lets you automatically clean up noisy audio at scale, improving both perceptual quality and system performance.

### When to use this?

Use this workflow when you need to:

- Preprocess noisy audio before feeding it to an ASR pipeline
- Improve audio quality for communication systems or conferencing
- Build speech enhancement components for hearing aids or assistive devices
- Benchmark different enhancement architectures on the Voicebank-DEMAND dataset

**Example use cases:**

- Training a MetricGAN+ model to maximize PESQ scores on noisy VoIP recordings
- Building a lightweight spectral mask model for real-time denoising on edge devices
- Comparing waveform-domain vs. spectral-domain enhancement for a specific noise profile

---

## Quick Start

### Prerequisites

- Python 3.10+
- PyTorch 1.13+ with CUDA support (GPU recommended for training)
- ~2 GB disk space for the Voicebank-DEMAND dataset

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-speechbrain-speechbrain-speech-enhancement-training.git
cd workflow-speechbrain-speechbrain-speech-enhancement-training
pip install -r requirements.txt
```

### Basic Usage

```bash
# 1. Prepare data (requires Voicebank-DEMAND dataset)
python scripts/prepare_data.py \
    --data_folder /path/to/noisy-vctk-16k \
    --save_folder ./data

# 2. Train with spectral masking (simplest approach)
python scripts/train.py config/spectral_mask.yaml \
    --data_folder /path/to/noisy-vctk-16k

# 3. Evaluate enhanced outputs
python scripts/evaluate.py \
    --enhanced_dir results/spectral_mask/4234/enhanced_wavs \
    --clean_dir /path/to/noisy-vctk-16k/clean_testset_wav_16k
```

---

## Project Structure

```
workflow-speechbrain-speechbrain-speech-enhancement-training/
├── README.md
├── requirements.txt
├── .gitignore
├── config/                          # HyperPyYAML configuration files
│   ├── metricgan.yaml               #   MetricGAN+ hyperparameters
│   ├── spectral_mask.yaml           #   Spectral mask hyperparameters
│   └── waveform_map.yaml            #   Waveform mapping hyperparameters
├── src/                             # Core source code
│   ├── data/                        #   Data preparation and loading
│   │   ├── voicebank_prepare.py     #     Voicebank-DEMAND dataset prep
│   │   └── dataset.py               #     DynamicItemDataset construction
│   ├── models/                      #   Model architecture definitions
│   ├── training/                    #   Brain subclasses for each method
│   │   ├── metricgan_brain.py       #     MetricGAN+ adversarial training
│   │   ├── spectral_mask_brain.py   #     Spectral mask training
│   │   └── waveform_map_brain.py    #     Waveform mapping training
│   ├── evaluation/                  #   Quality metric computation
│   │   └── metrics.py               #     PESQ, STOI, composite metrics
│   └── utils/                       #   Shared utilities
│       └── helpers.py               #     Experiment setup helpers
├── scripts/                         # Entry point scripts
│   ├── train.py                     #   Main training script
│   ├── evaluate.py                  #   Standalone evaluation script
│   └── prepare_data.py              #   Data preparation script
└── tests/                           # Unit tests
    └── test_evaluation.py           #   Metric computation tests
```

**Why this structure?** Speech enhancement training involves distinct concerns: data preparation (paired noisy/clean audio), model training (with method-specific logic), and quality evaluation (standardized metrics). The structure separates these cleanly while keeping configuration external in YAML files, following SpeechBrain conventions.

---

## Configuration

All training is configured via HyperPyYAML files in the `config/` directory. SpeechBrain's HyperPyYAML system allows object instantiation directly in YAML using `!new:` and `!name:` tags.

### Key Parameters

| Parameter | Description | MetricGAN | Spectral Mask | Waveform Map |
|-----------|-------------|-----------|---------------|--------------|
| `data_folder` | Path to Voicebank-DEMAND dataset | Required | Required | Required |
| `number_of_epochs` | Training epochs | 750 | 50 | 50 |
| `N_batch` / `train_N_batch` | Training batch size | 1 | 8 | 8 |
| `lr` / `G_lr` / `D_lr` | Learning rate(s) | 0.0005 | 0.0001 | 0.0001 |
| `target_metric` | Metric to optimize (MetricGAN only) | pesq | N/A | N/A |
| `waveform_target` | Compute loss in time domain | N/A | False | N/A |
| `sorting` | Dataset sorting strategy | N/A | ascending | ascending |
| `Sample_rate` | Audio sample rate | 16000 | 16000 | 16000 |
| `N_fft` | FFT size | 512 | 512 | N/A |

Override any parameter from the command line:

```bash
python scripts/train.py config/spectral_mask.yaml \
    --data_folder /data --number_of_epochs 100 --lr 0.001
```

---

## Detailed Usage

### Enhancement Methods

#### MetricGAN+ (GAN-based)

Trains a generator-discriminator pair where the discriminator learns to estimate perceptual quality metrics (PESQ or STOI). The generator is then optimized to maximize the discriminator's quality estimates.

```bash
python scripts/train.py config/metricgan.yaml --data_folder /path/to/voicebank
```

- Produces the highest PESQ scores but requires longer training (750 epochs)
- Uses adversarial sub-stage management with historical sample buffering
- Batch size of 1 (processes one utterance at a time)

#### Spectral Masking (Conventional)

A neural network predicts a time-frequency mask applied element-wise to the noisy spectrogram. The enhanced signal is resynthesized via inverse STFT.

```bash
python scripts/train.py config/spectral_mask.yaml --data_folder /path/to/voicebank
```

- Good balance of quality and training speed (50 epochs)
- Supports BLSTM, CNNTransformer, and 2D-FCN architectures
- Loss can be spectral (default) or waveform-domain

#### Waveform Mapping (Time-domain)

A fully convolutional network directly maps noisy waveforms to clean waveforms without spectral decomposition.

```bash
python scripts/train.py config/waveform_map.yaml --data_folder /path/to/voicebank
```

- Simplest approach, operates entirely in time domain
- No STFT/ISTFT overhead
- Good for end-to-end integration

### Evaluation

The standalone evaluation script computes metrics on enhanced audio:

```bash
# Basic evaluation (PESQ + STOI)
python scripts/evaluate.py \
    --enhanced_dir results/metricgan/4234/enhanced_wavs \
    --clean_dir /path/to/voicebank/clean_testset_wav_16k

# With composite metrics and CSV output
python scripts/evaluate.py \
    --enhanced_dir results/metricgan/4234/enhanced_wavs \
    --clean_dir /path/to/voicebank/clean_testset_wav_16k \
    --compute_composite \
    --output_csv results/eval_results.csv
```

### Multi-GPU Training

SpeechBrain supports distributed training via PyTorch DDP:

```bash
python -m torch.distributed.launch --nproc_per_node=4 \
    scripts/train.py config/spectral_mask.yaml --data_folder /data
```

---

## Development

### Running Tests

```bash
pip install pytest
pytest tests/
```

### Code Style

This project follows standard Python conventions with type hints and docstrings.

```bash
pip install flake8
flake8 src/ scripts/
```

---

## References

- [SpeechBrain](https://github.com/speechbrain/speechbrain) - The underlying speech processing toolkit
- [SpeechBrain Documentation](https://speechbrain.readthedocs.io/) - Full API reference
- Fu et al., "MetricGAN+: An Improved Version of MetricGAN for Speech Enhancement" (Interspeech 2021)
- Valentini-Botinhao et al., "Investigating RNN-based speech enhancement methods for noise-robust Text-to-Speech" (SSW 2016)
- [Voicebank-DEMAND Dataset](https://datashare.is.ed.ac.uk/handle/10283/2791)

---

## License

This workflow follows the license terms of [SpeechBrain](https://github.com/speechbrain/speechbrain/blob/develop/LICENSE) (Apache 2.0).
