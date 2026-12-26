# Modulator

A 2D Wavelet-Wavefield Language Model Architecture.

[![License: MITNC-1.1](https://img.shields.io/badge/License-MITNC--1.1-yellow.svg)](LICENSE)

> **Architecture Paper:** Read the full mathematical specification and first-principles derivation in **[docs/PAPER.md](docs/PAPER.md)**.

## Architecture Overview

Modulator models language directly in a continuous multi-resolution wavefield rather than as unstructured discrete vectors:

1. **Token as a Continuous Wavefunction**: Each token is represented as a continuous semantic wavefunction $f_w(\xi) \in L^2$, expanded in an ordered multi-resolution **Haar wavelet basis** from coarse low-frequency semantic backbone to fine high-frequency detail.
2. **Elastic Spectral Truncation**: Because channels are ordered coarse-to-fine in the Haar wavelet domain, slicing off high-frequency tails (`keep_ratio` $\in (0, 1]$) acts as low-pass downsampling—allowing a single set of weights to run at arbitrary reduced widths without retraining.
3. **Sentence as a 2D Wave Surface**: A sequence of tokens forms a 2D wave surface $\Psi(t, \xi)$. Next-token prediction is formulated as causal wavefront extrapolation along the time axis $t$, driven by four core components in each `ModulatorBlock`:
   - **`CausalWavefrontConv2d`**: Doubly causal $3 \times 3$ 2D convolution over $(t, k)$ that couples historical and lower-frequency diagonal ripples while preserving bit-exact prefix truncation.
   - **`DispersiveBandAttention`**: Multi-band RoPE attention with learnable per-band physical dispersion slopes $\gamma_h$, allowing low-frequency bands to propagate over long contexts while high-frequency bands focus locally.
   - **`WaveletOperatorFFN`**: Neural operator SwiGLU (`IDWT → SiLU(g) ⊙ u → DWT`) operating in the spatial wave domain with exact multi-resolution prefix alignment.
   - **`GatedBandRMSNorm`**: Per-band isolated RMSNorm with learnable band energy gains, eliminating low-frequency distribution drift when high-frequency bands are truncated.

## Custom CUDA Kernels (Optional)

`modulator/ops.py` automatically falls back to bit-exact pure PyTorch implementations on any CPU or GPU without compilation.

To enable the fused CUDA C++ kernels (`modulator/kernels/modulator_kernels.cu`) on NVIDIA GPUs:

```bash
cd modulator/kernels
python setup.py build_ext --inplace
```

## Quickstart

```bash
pip install -r requirements.txt

python scripts/inference.py \
    --ckpt path/to/modulator_125m.pt \
    --tokenizer path/to/tokenizer_v2.json \
    --prompt "In physics, a wave is a disturbance that transfers energy" \
    --ratios 1.0 0.75 0.50 0.25
```

## Repository Layout

```text
Modulator/
├── modulator/
│   ├── __init__.py
│   ├── model.py                  # ModulatorLM & ModulatorBlock
│   ├── ops.py                    # Auto-dispatching CUDA C++ / pure-PyTorch ops
│   └── kernels/
│       ├── modulator_kernels.cu  # Fused CUDA C++ kernels (Haar GLU, BandRMSNorm, Causal 2D Conv)
│       └── setup.py              # PyTorch CUDA extension build script
├── scripts/
│   ├── inference.py              # Elastic truncation CLI inference
│   ├── train_125m.py             # Two-stage KL self-distillation training script
│   └── export_wavefield.py       # Export learned token wavefunctions & 3D wave surfaces
├── docs/
│   └── PAPER.md                  # Pure-architecture technical paper (math & design)
├── LICENSE                       # MIT + No Capture License (MITNC-1.1)
└── README.md
```

## License

This project is licensed under the **[MIT + No Capture License (MITNC-1.1)](LICENSE)** (`LicenseRef-MITNC-1.1`). See [LICENSE](LICENSE) for full terms.
