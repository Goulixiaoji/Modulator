"""
Modulator (调制器) — 2D Wavelet-Wavefield Language Model Architecture.

First-principles view:
  - Each Token is a continuous semantic wavefunction f_w(xi) in L^2 expanded in an ordered
    multi-resolution Haar wavelet basis.
  - A sequence of tokens forms a 2D Wave Surface Psi(t, xi).
  - Next-token prediction is causal wavefront extrapolation via four physical operators:
      1. CausalWavefrontConv2d     : 3x3 causal 2D convolution coupling (t, xi) ripples
      2. DispersiveBandAttention   : Per-band learnable dispersion slopes (zero-degradation 2x extrap)
      3. WaveletOperatorFFN        : IDWT -> SiLU(g) * u -> DWT neural operator
      4. GatedBandRMSNorm          : Per-band isolated RMSNorm (zero low-freq drift under truncation)

Note: State-dict keys are 100% compatible with the released 125M checkpoint (`wavefield_125m_latest.pt`).
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from .ops import causal_wavefront_conv2d, gated_band_rmsnorm, haar_wavelet_glu


def inv_softplus(y: float) -> float:
    return math.log(math.expm1(max(y, 1e-6)))


def build_rope_cache(seq_len: int, head_dim: int, device: torch.device, dtype: torch.dtype, base: float = 10000.0):
    half = head_dim // 2
    inv_freq = 1.0 / (base ** (torch.arange(0, half, device=device, dtype=torch.float32) / half))
    t = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)
    cos = torch.cos(freqs).to(dtype).unsqueeze(0).unsqueeze(0)
    sin = torch.sin(freqs).to(dtype).unsqueeze(0).unsqueeze(0)
    return cos, sin


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    x1 = x[..., ::2]
    x2 = x[..., 1::2]
    out1 = x1 * cos - x2 * sin
    out2 = x1 * sin + x2 * cos
    return torch.stack((out1, out2), dim=-1).flatten(-2)


class GatedBandRMSNorm(nn.Module):
    """Per-band isolated RMSNorm with learnable band energy gain (zero drift under elastic truncation)."""

    def __init__(self, n_bands: int, band_dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.n_bands = n_bands
        self.band_dim = band_dim
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(n_bands, band_dim))
        self.band_gain = nn.Parameter(torch.ones(n_bands))

    def forward(self, z: torch.Tensor, d_cut: int) -> torch.Tensor:
        H_cut = d_cut // self.band_dim
        return gated_band_rmsnorm(z, self.weight[:H_cut], self.band_gain[:H_cut], self.eps)

    def active_params(self, d_cut: int) -> int:
        H_cut = d_cut // self.band_dim
        return d_cut + H_cut


class CausalWavefrontConv2d(nn.Module):
    """Causal 3x3 2D Wavefront Convolution over Psi(t, xi) capturing diagonal (t, xi) ripple coupling."""

    def __init__(self, hidden_channels: int = 16) -> None:
        super().__init__()
        self.w1 = nn.Parameter(torch.empty(hidden_channels, 3, 3))
        self.b1 = nn.Parameter(torch.zeros(hidden_channels))
        self.w2 = nn.Parameter(torch.zeros(hidden_channels))
        self.b2 = nn.Parameter(torch.zeros(1))
        nn.init.normal_(self.w1, std=0.02)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return causal_wavefront_conv2d(z, self.w1, self.b1, self.w2, self.b2)

    def active_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


class DispersiveBandAttention(nn.Module):
    """Multi-band attention with learnable physical dispersion slopes across frequency bands."""

    def __init__(self, n_bands: int = 12, band_dim: int = 64, n_layers: int = 13) -> None:
        super().__init__()
        self.n_bands = n_bands
        self.band_dim = band_dim
        d_full = n_bands * band_dim

        self.q_proj = nn.Linear(d_full, d_full, bias=False)
        self.k_proj = nn.Linear(d_full, d_full, bias=False)
        self.v_proj = nn.Linear(d_full, d_full, bias=False)
        self.out_proj = nn.Linear(d_full, d_full, bias=False)

        nn.init.normal_(self.out_proj.weight, std=0.02 / math.sqrt(2.0 * n_layers))

        init_vals = torch.logspace(math.log10(0.0005), math.log10(0.08), n_bands).tolist()
        self.raw_slopes = nn.Parameter(torch.tensor([inv_softplus(v) for v in init_vals], dtype=torch.float32))

    def forward(
        self,
        z: torch.Tensor,
        d_cut: int,
        cos: torch.Tensor,
        sin: torch.Tensor,
        delta: torch.Tensor,
        causal_mask: torch.Tensor,
    ) -> torch.Tensor:
        B, N, _ = z.shape
        H_cut = d_cut // self.band_dim
        b = self.band_dim

        q = F.linear(z, self.q_proj.weight[:d_cut, :d_cut]).view(B, N, H_cut, b).transpose(1, 2)
        k = F.linear(z, self.k_proj.weight[:d_cut, :d_cut]).view(B, N, H_cut, b).transpose(1, 2)
        v = F.linear(z, self.v_proj.weight[:d_cut, :d_cut]).view(B, N, H_cut, b).transpose(1, 2)

        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        slopes = F.softplus(self.raw_slopes[:H_cut].float()).view(1, H_cut, 1, 1)
        attn_bias = (-slopes * delta).masked_fill(causal_mask, float("-inf")).to(q.dtype)

        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias)
        out = out.transpose(1, 2).contiguous().view(B, N, d_cut)
        return F.linear(out, self.out_proj.weight[:d_cut, :d_cut])

    def active_params(self, d_cut: int) -> int:
        H_cut = d_cut // self.band_dim
        return 4 * d_cut * d_cut + H_cut


class WaveletOperatorFFN(nn.Module):
    """Exact Multi-Resolution Haar Wavelet Neural Operator SwiGLU (IDWT -> SiLU*Up -> DWT)."""

    def __init__(self, d_full: int = 768, n_waves: int = 3, n_layers: int = 13) -> None:
        super().__init__()
        self.d_full = d_full
        self.n_waves = n_waves

        self.w_in = nn.Parameter(torch.empty(2 * n_waves, d_full, d_full))
        self.b_in = nn.Parameter(torch.zeros(2 * n_waves, d_full))
        self.w_out = nn.Parameter(torch.empty(d_full, n_waves, d_full))
        self.b_out = nn.Parameter(torch.zeros(d_full))

        nn.init.kaiming_uniform_(self.w_in.view(2 * n_waves * d_full, d_full), a=math.sqrt(5))
        nn.init.normal_(self.w_out, std=0.02 / math.sqrt(2.0 * n_layers))

    def forward(self, z: torch.Tensor, d_cut: int) -> torch.Tensor:
        B, N, _ = z.shape
        w_i = self.w_in[:, :d_cut, :d_cut].reshape(2 * self.n_waves * d_cut, d_cut)
        b_i = self.b_in[:, :d_cut].reshape(2 * self.n_waves * d_cut)
        gu = F.linear(z, w_i, b_i).view(B, N, 2 * self.n_waves, d_cut)

        g_hat = gu[:, :, : self.n_waves, :]
        u_hat = gu[:, :, self.n_waves :, :]

        m_hat = haar_wavelet_glu(g_hat, u_hat, self.d_full).reshape(B, N, self.n_waves * d_cut)

        w_o = self.w_out[:d_cut, :, :d_cut].reshape(d_cut, self.n_waves * d_cut)
        return F.linear(m_hat, w_o, self.b_out[:d_cut])

    def active_params(self, d_cut: int) -> int:
        return 3 * self.n_waves * d_cut * d_cut + (2 * self.n_waves + 1) * d_cut


class ModulatorBlock(nn.Module):
    def __init__(self, n_bands: int = 12, band_dim: int = 64, n_waves: int = 3, n_layers: int = 13) -> None:
        super().__init__()
        d_full = n_bands * band_dim
        self.wave_conv2d = CausalWavefrontConv2d(hidden_channels=16)
        self.norm1 = GatedBandRMSNorm(n_bands, band_dim)
        self.attn = DispersiveBandAttention(n_bands, band_dim, n_layers=n_layers)
        self.norm2 = GatedBandRMSNorm(n_bands, band_dim)
        self.ffn = WaveletOperatorFFN(d_full=d_full, n_waves=n_waves, n_layers=n_layers)

    def forward(self, z, d_cut, cos, sin, delta, causal_mask):
        z = self.wave_conv2d(z)
        z = z + self.attn(self.norm1(z, d_cut), d_cut, cos, sin, delta, causal_mask)
        z = z + self.ffn(self.norm2(z, d_cut), d_cut)
        return z

    def active_params(self, d_cut: int) -> int:
        return (
            self.wave_conv2d.active_params()
            + self.norm1.active_params(d_cut)
            + self.attn.active_params(d_cut)
            + self.norm2.active_params(d_cut)
            + self.ffn.active_params(d_cut)
        )


class ModulatorLM(nn.Module):
    """
    Modulator (调制器) Language Model.
    Default configuration: 125M parameters (13 layers, 12 bands x 64 dim = 768, 3 waves).
    Supports zero-retraining elastic spectral truncation via `keep_ratio` in (0, 1].
    """

    def __init__(
        self,
        vocab_size: int = 32832,
        n_layers: int = 13,
        n_bands: int = 12,
        band_dim: int = 64,
        n_waves: int = 3,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.n_layers = n_layers
        self.n_bands = n_bands
        self.band_dim = band_dim
        self.d_full = n_bands * band_dim

        self.embed = nn.Embedding(vocab_size, self.d_full)
        nn.init.normal_(self.embed.weight, mean=0.0, std=0.02)

        self.blocks = nn.ModuleList(
            [ModulatorBlock(n_bands, band_dim, n_waves=n_waves, n_layers=n_layers) for _ in range(n_layers)]
        )
        self.final_norm = GatedBandRMSNorm(n_bands, band_dim)

        k = torch.linspace(0.0, 1.0, self.d_full, dtype=torch.float32)
        self.register_buffer("sobolev_w", k.pow(2), persistent=False)

    def resolve_d_cut(self, keep_ratio: float) -> int:
        h_cut = max(1, int(round(self.n_bands * keep_ratio)))
        return h_cut * self.band_dim

    def active_params(self, keep_ratio: float = 1.0) -> int:
        d_cut = self.resolve_d_cut(keep_ratio)
        return (
            self.vocab_size * d_cut
            + sum(blk.active_params(d_cut) for blk in self.blocks)
            + self.final_norm.active_params(d_cut)
        )

    def forward(self, x: torch.Tensor, keep_ratio: float = 1.0, return_sobolev: bool = False):
        B, N = x.shape
        d_cut = self.resolve_d_cut(keep_ratio)
        e_sub = self.embed.weight[:, :d_cut]
        z = F.embedding(x, e_sub)

        cos, sin = build_rope_cache(N, self.band_dim, z.device, z.dtype)
        idx = torch.arange(N, device=z.device, dtype=torch.float32)
        raw_delta = idx.unsqueeze(1) - idx.unsqueeze(0)
        delta = raw_delta.clamp(min=0.0).view(1, 1, N, N)
        causal_mask = (raw_delta < 0).view(1, 1, N, N)

        for blk in self.blocks:
            z = blk(z, d_cut, cos, sin, delta, causal_mask)

        z = self.final_norm(z, d_cut)
        logits = F.linear(z, e_sub)
        if return_sobolev:
            sob = (z.float().pow(2) * self.sobolev_w[:d_cut].view(1, 1, d_cut)).mean()
            return logits, sob
        return logits
