# Modulator: Autoregressive Language Modeling via 2D Multi-Resolution Wavelet Wavefield Evolution

**Author:** Goulixiaoji  
**License:** MIT + No Capture License (MITNC-1.1)

---

## Abstract

Conventional autoregressive language models represent tokens as unstructured discrete vectors in Euclidean space, implicitly assuming that all hidden coordinates are permutation-invariant and lack an intrinsic ordering by semantic scale. We present **Modulator**, an autoregressive sequence architecture formulated from a continuous-function and wave-mechanics perspective. In this formulation, each token is viewed as a continuous one-dimensional wavefunction $f_w(\xi) \in L^2([0, 1])$ over a semantic coordinate $\xi$, of which a discrete embedding vector is merely a finite sampling; a token sequence forms a two-dimensional wave surface $\Psi(t, \xi)$ evolving over time $t$ and semantic coordinate $\xi$; and next-token prediction is recast as **causal wavefront extrapolation** along $t$.

To support localized semantic representation alongside zero-retraining elastic width truncation at inference time, Modulator operates directly in an ordered multi-resolution **Haar wavelet spectral domain** and couples four co-designed architectural primitives inside each `ModulatorBlock`: (1) **Doubly Causal 2D Wavefront Convolution** (`CausalWavefrontConv2d`), modeling diagonal cross-time and cross-frequency ripple interactions over $(t, k)$ while guaranteeing bit-exact invariance under high-frequency prefix truncation; (2) **Dispersive Multi-Band Attention** (`DispersiveBandAttention`), equipping each frequency band with a learnable physical distance-decay slope $\gamma_h$ to naturally separate long-range low-frequency context from localized high-frequency detail; (3) **Multi-Resolution Wavelet Neural Operator FFN** (`WaveletOperatorFFN`), performing gated nonlinear modulation in the spatial wave domain via $\mathrm{IDWT} \to \mathrm{SiLU}(g)\odot u \to \mathrm{DWT}$ with exact multi-resolution prefix alignment; and (4) **Per-Band Gated RMSNorm** (`GatedBandRMSNorm`), isolating normalization statistics within each frequency band to eliminate low-frequency distribution drift when high-frequency tails are truncated. Paired with a weight-shared **two-stage spectral self-distillation** training paradigm, a single Modulator checkpoint executes elastically across arbitrary prefix spectral widths with quadratic reduction in core linear compute and active parameters.

---

## 1. Introduction and First-Principles Motivation

### 1.1 From Discrete Sampling Vectors to Continuous Token Wavefunctions

In standard autoregressive sequence models, each discrete token $w$ from vocabulary $\mathcal{V}$ is mapped via an embedding lookup table to a $D$-dimensional real vector:

$$e_w = (v_1, v_2, \dots, v_D)^\top \in \mathbb{R}^D$$

Algebraically, such representations are **permutation-invariant across hidden dimensions**: permuting the hidden indices while correspondingly permuting linear weight matrices yields an identical function. Because every coordinate carries equal structural status without a coarse-to-fine hierarchy, naively slicing off trailing hidden channels at inference time disrupts representations arbitrarily rather than degrading them smoothly.

Viewed from functional analysis, however, the semantic attributes of a token need not be restricted to a finite unordered list of coordinates. Instead, a token may be modeled as a square-integrable continuous wavefunction over a semantic domain $\xi \in [0, 1]$:

$$f_w \in L^2([0, 1]), \qquad f_w : \xi \mapsto f_w(\xi)$$

Under this interpretation, a finite embedding vector $e_w \in \mathbb{R}^D$ is simply a discrete sampling of $f_w(\xi)$ on a finite grid $\{\xi_1, \dots, \xi_D\}$. Whereas conventional architectures perform all mixing directly in the sampling domain, treating a token as a wavefunction naturally motivates moving into an **ordered orthogonal spectral basis**, organizing semantic energy monotonically from coarse low-frequency backbone to fine high-frequency detail:

$$f_w(\xi) = \sum_{k=1}^{\infty} c_k(w)\,\phi_k(\xi) \approx \sum_{k=1}^{D} c_k(w)\,\phi_k(\xi)$$

where $\{\phi_k(\xi)\}$ denotes an orthogonal basis ordered from coarse to fine scale, and $c_k(w)$ is the $k$-th spectral coefficient of token $w$. When core semantics reside in low-order coefficients, truncating the high-order tail to $\sum_{k=1}^{D_{\text{cut}}} c_k(w)\,\phi_k(\xi)$ acts as principled low-pass approximation rather than unstructured corruption.

### 1.2 From Token Sequences to 2D Wavefront Extrapolation

Extending this representation across discrete sequence positions $t \in \{1, 2, \dots, N\}$, a sentence $(w_1, w_2, \dots, w_N)$ weaves a two-dimensional wave surface over time and semantic space:

$$\Psi(t, \xi) = f_{w_t}(\xi), \qquad t \in \{1, \dots, N\},\ \xi \in [0, 1]$$

In spectral coordinates, the hidden state tensor at layer $\ell$, $Z^{(\ell)} \in \mathbb{R}^{N \times D}$, represents the discretized spatio-spectral wavefield $\hat{\Psi}^{(\ell)}(t, k)$. Autoregressive generation thus acquires a direct geometric interpretation: **given the causal historical wave surface $\{\Psi(s, \xi)\}_{s \le t}$, successive neural wave operators propagate interference and dispersion across the surface, aggregating context onto the leading edge at time $t$ to extrapolate the next wavefront $\Psi(t + 1, \xi)$.**

---

## 2. Orthogonal Basis Choice: From Global Sinusoids to Multi-Resolution Haar Wavelets

The geometric properties of the orthogonal basis $\{\phi_k\}$ critically determine both representational sharpness and truncation behavior:

1. **Global Fourier Basis (FFT)**: Sinusoidal bases $\phi_k(\xi) \in \{\cos(2\pi k\xi), \sin(2\pi k\xi)\}$ assume global periodicity and smoothness across $[0, 1]$. Yet semantic features are typically localized and piecewise-structured—active on specific semantic intervals and near-zero elsewhere, with sharp boundaries. Approximating localized step profiles with global periodic waves introduces boundary wrap-around discontinuities and persistent **Gibbs ringing**, leaking oscillatory overshoot into unrelated zero regions.
2. **Discrete Cosine Basis (DCT-II)**: Even-symmetric boundary extension removes periodic endpoint jumps, reducing boundary ringing, yet every basis function still retains global support across the entire $[0, 1]$ domain.
3. **Multi-Resolution Haar Wavelets**: Constructed from compactly supported dyadic step functions $\psi_{j,k}(\xi)$ active only on localized intervals $[k2^{-j}, (k+1)2^{-j}]$, the Haar basis matches sharp localized semantic blocks cleanly without global ringing leakage.

### 2.1 Grouped Multi-Resolution Prefix Layout

Modulator imposes two aligned structural decompositions on hidden width $D$:

- **Frequency-Band Partition (Attention & Normalization)**: $D = H \cdot b$, partitioning the spectral vector from low to high frequency into $H$ contiguous bands of width $b$.
- **Parallel Haar Tree Partition (Wavelet Operator FFN)**: With decomposition depth $L = 4$ (tree width $2^L = 16$), $D$ is organized into $G = D / 16$ parallel 16-point 4-level orthogonal Haar trees. Coefficients are concatenated strictly coarse-to-fine:

$$z = \big[\underbrace{a^{(0)}}_{G},\ \underbrace{d^{(1)}}_{G},\ \underbrace{d^{(2)}}_{2G},\ \underbrace{d^{(3)}}_{4G},\ \underbrace{d^{(4)}}_{8G}\big] \in \mathbb{R}^{16G}$$

where $a^{(0)}$ denotes the coarsest scaling (DC) coefficients and $d^{(1)}, \dots, d^{(4)}$ denote detail coefficients from coarse to fine dyadic scales. Each inverse (IDWT) and forward (DWT) orthogonal butterfly step is given by:

$$\begin{aligned}
\text{IDWT Butterfly:}&\quad x_{2i} = \frac{a_i + d_i}{\sqrt{2}}, \qquad x_{2i+1} = \frac{a_i - d_i}{\sqrt{2}} \\
\text{DWT Butterfly:}&\quad a_i = \frac{x_{2i} + x_{2i+1}}{\sqrt{2}}, \qquad d_i = \frac{x_{2i} - x_{2i+1}}{\sqrt{2}}
\end{aligned}$$

This prefix ordering satisfies an exact multi-resolution nesting property: **truncating the finest half of the spectrum ($d^{(4)}$) at $50\%$ width leaves the leading $8G$ coefficients forming an exact 3-level Haar tree with zero index permutation.**

---

## 3. Modulator Architecture and Core Physical Mechanisms

```mermaid
flowchart TD
    X["Input Token Sequence x (B, N)"] --> EMB["Prefix-Sliceable Spectral Embedding E[:, :D_cut]"]
    EMB --> L0["Initial 2D Spatio-Spectral Wavefield Z^(0) (B, N, D_cut)"]

    subgraph BLK["ModulatorBlock × N_layers"]
        direction TB
        C2D["1. Doubly Causal 3x3 Wavefront Conv<br/>CausalWavefrontConv2d(t, k)"]
        N1["4. Per-Band Gated RMSNorm<br/>GatedBandRMSNorm"]
        ATTN["2. Dispersive Multi-Band Attention<br/>DispersiveBandAttention (RoPE + γ_h)"]
        ADD1(("+ Residual"))
        N2["4. Per-Band Gated RMSNorm<br/>GatedBandRMSNorm"]
        FFN["3. Wavelet Neural Operator FFN<br/>IDWT → SiLU(g) ⊙ u → DWT"]
        ADD2(("+ Residual"))

        C2D --> N1 --> ATTN --> ADD1
        C2D --> ADD1
        ADD1 --> N2 --> FFN --> ADD2
        ADD1 --> ADD2
    end

    L0 --> C2D
    ADD2 --> FN["Final Per-Band Gated RMSNorm"]
    FN --> HEAD["Tied Spectral Output Head Linear(·, E[:, :D_cut])"]
    HEAD --> LOGITS["Next-Token Logits (B, N, |V|)"]
```

For any spectral retention ratio $r \in (0, 1]$, the active band count and active hidden width are resolved as:

$$H_{\text{cut}} = \max\!\big(1,\ \mathrm{round}(H \cdot r)\big), \qquad D_{\text{cut}} = H_{\text{cut}} \cdot b$$

Given an input wavefield $Z \in \mathbb{R}^{N \times D_{\text{cut}}}$ entering a `ModulatorBlock`, one layer executes three sequential stages:

$$\begin{aligned}
Z_1 &= \mathrm{CausalWavefrontConv2d}(Z) \\
Z_2 &= Z_1 + \mathrm{DispersiveBandAttention}\!\big(\mathrm{GatedBandRMSNorm}_1(Z_1)\big) \\
Z_{\text{out}} &= Z_2 + \mathrm{WaveletOperatorFFN}\!\big(\mathrm{GatedBandRMSNorm}_2(Z_2)\big)
\end{aligned}$$

---

### 3.1 Doubly Causal 2D Wavefront Convolution (`CausalWavefrontConv2d`)

**Motivation.** In standard sequence blocks, attention interacts horizontally along time $t$, while feedforward layers mix vertically across channels at a single instant $t$; diagonal local ripple coupling across both adjacent timestamps and adjacent spectral indices $(t, k)$ is not directly modeled. However, an unconstrained symmetric $3 \times 3$ convolution over $(t, k)$ violates two invariants simultaneously: cells at $t' > t$ leak future tokens, and cells at $k' > k$ make low-frequency channels depend on higher-frequency channels, breaking invariance under tail truncation.

**Formulation.** Treating $Z \in \mathbb{R}^{N \times D_{\text{cut}}}$ as a single-channel 2D field, we apply asymmetric left-and-bottom zero padding `(pad_left=2, pad_right=0, pad_top=2, pad_bottom=0)` along $(k, t)$, strictly restricting the $3 \times 3$ receptive field at every coordinate $(t, k)$ to the **lower-left doubly causal quadrant**:

$$\mathcal{R}(t, k) = \big\{(t + \Delta t,\ k + \Delta k) \;\big|\; \Delta t \in \{-2, -1, 0\},\ \Delta k \in \{-2, -1, 0\}\big\}$$

A lightweight $C_c$-channel hidden expansion with `SiLU` activation is projected back into a residual update via a $1 \times 1$ fusion kernel:

$$H_c(t, k) = \mathrm{SiLU}\!\left(b^{(1)}_c + \sum_{\Delta t = -2}^{0}\sum_{\Delta k = -2}^{0} W^{(1)}_{c, \Delta t, \Delta k}\, Z(t+\Delta t,\ k+\Delta k)\right)$$

$$Z_1(t, k) = Z(t, k) + b^{(2)} + \sum_{c=1}^{C_c} W^{(2)}_c\, H_c(t, k)$$

**Proposition 1 (Bit-Exact Truncation Equivariance).** Let $\Pi_{D_{\text{cut}}}$ denote prefix slicing to the leading $D_{\text{cut}}$ spectral dimensions. For any wavefield $Z \in \mathbb{R}^{N \times D}$ and any $1 \le D_{\text{cut}} \le D$:

$$\mathrm{CausalWavefrontConv2d}\!\big(\Pi_{D_{\text{cut}}}(Z)\big) \equiv \Pi_{D_{\text{cut}}}\!\big(\mathrm{CausalWavefrontConv2d}(Z)\big)$$

*Proof sketch.* Every term contributing to index $(t, k)$ satisfies $k + \Delta k \le k \le D_{\text{cut}}$ and is strictly independent of all spectral indices $k' > D_{\text{cut}}$. Thus prefix truncation commutes exactly with the convolution operator.

---

### 3.2 Dispersive Multi-Band Attention (`DispersiveBandAttention`)

**Motivation.** In physical dispersive media, propagation range depends strongly on frequency: low-frequency long waves propagate over long distances with minimal attenuation, whereas high-frequency short waves decay rapidly and govern local fine-scale interactions. Standard multi-head attention assigns uniform distance geometry to every head, leaving high-frequency local heads exposed to distant interference during sequence length extrapolation.

**Formulation.** For active width $D_{\text{cut}} = H_{\text{cut}} b$, prefix-sliced linear projections produce per-band queries, keys, and values $Q_h, K_h, V_h \in \mathbb{R}^{N \times b}$ for $h = 1, \dots, H_{\text{cut}}$. Rotary Position Embeddings (RoPE) are applied within each band, and each frequency band is equipped with an independent learnable non-negative dispersion slope $\gamma_h$:

$$\gamma_h = \mathrm{softplus}(\rho_h) = \ln\!\big(1 + e^{\rho_h}\big) > 0$$

$$\mathrm{Score}_h(t, s) = \begin{cases}
\dfrac{\mathrm{RoPE}(q_{t,h})^\top \mathrm{RoPE}(k_{s,h})}{\sqrt{b}} - \gamma_h \cdot (t - s), & s \le t \\[8pt]
-\infty, & s > t
\end{cases}$$

Band outputs are concatenated and projected back through the prefix-sliced output matrix $W_O[:D_{\text{cut}}, :D_{\text{cut}}]$. The slope parameters $\rho_h$ are initialized via $\mathrm{softplus}^{-1}$ along a mild geometric log-space prior from low-frequency $\gamma_{\min}$ to high-frequency $\gamma_{\max}$, and are trained completely unconstrained thereafter so the network can freely adapt per-band receptive fields to language statistics.

---

### 3.3 Multi-Resolution Wavelet Neural Operator FFN (`WaveletOperatorFFN`)

**Motivation.** Applying pointwise nonlinear activations directly to spectral coefficients mixes frequencies non-locally in spatial coordinates and fails to cleanly sculpt localized peaks and valleys of a word's spatial wavefunction $f_w(\xi)$. Inspired by neural operators that alternate between spectral and spatial domains, Modulator performs gated nonlinear interaction in the **reconstructed spatial wave domain**.

**Formulation.** Each layer maintains $M$ parallel modulation waves. Prefix-sliced input projections $W_{\text{in}}[:, :D_{\text{cut}}, :D_{\text{cut}}]$ map $Z \in \mathbb{R}^{N \times D_{\text{cut}}}$ into $M$ pairs of gate and value spectra $(\hat{G}_m, \hat{U}_m)$ ($m = 1, \dots, M$). Let $\mathcal{Z}_D$ denote zero-padding from $D_{\text{cut}}$ to $D$ (corresponding to exact lower-level Haar prefix evaluation). Each wave undergoes a 4-level inverse Haar transform $\mathcal{W}^{-1}$, spatial pointwise SwiGLU modulation, and a 4-level forward Haar transform $\mathcal{W}$, followed by prefix slicing back to $D_{\text{cut}}$:

$$\hat{M}_m = \Pi_{D_{\text{cut}}}\!\Big(\mathcal{W}\!\Big(\mathrm{SiLU}\!\big(\mathcal{W}^{-1}(\mathcal{Z}_D(\hat{G}_m))\big) \odot \mathcal{W}^{-1}(\mathcal{Z}_D(\hat{U}_m))\Big)\Big)$$

The $M$ modulated spectral waves are concatenated and projected back to $\mathbb{R}^{N \times D_{\text{cut}}}$ via the prefix-sliced matrix $W_{\text{out}}[:D_{\text{cut}}, :, :D_{\text{cut}}]$. Because the 4-level Haar transform executes only 4 local butterfly stages without trigonometric or complex arithmetic, its transform cost is strictly linear $O(D)$ and naturally fuses into register-level GPU kernels.

---

### 3.4 Per-Band Gated RMSNorm (`GatedBandRMSNorm`)

**Motivation.** Global RMSNorm computes a single root-mean-square denominator across all $D$ channels:

$$\mathrm{RMS}_{\text{global}}(x) = \sqrt{\frac{1}{D}\sum_{i=1}^{D} x_i^2 + \epsilon}$$

When trailing high-frequency channels are truncated at inference time, the global denominator shifts instantaneously ($\mathrm{RMS}_{1:D_{\text{cut}}} \neq \mathrm{RMS}_{1:D}$), rescaling and systematically drifting the surviving low-frequency backbone across every layer.

**Formulation.** Modulator isolates RMSNorm strictly inside each frequency band $h \in \{1, \dots, H_{\text{cut}}\}$. Letting $x^{(h)} \in \mathbb{R}^b$ denote the $h$-th band slice:

$$\mathrm{RMS}_h(x^{(h)}) = \sqrt{\frac{1}{b}\sum_{j=1}^{b} \big(x^{(h)}_j\big)^2 + \epsilon}, \qquad y^{(h)} = \alpha_h \cdot w^{(h)} \odot \frac{x^{(h)}}{\mathrm{RMS}_h(x^{(h)})}$$

where $w^{(h)} \in \mathbb{R}^b$ are per-channel weights and $\alpha_h \in \mathbb{R}$ is a learnable scalar band-energy gain (initialized to $1$).

**Proposition 2 (Zero Distribution Drift under Spectral Truncation).** For any vector $x \in \mathbb{R}^D$ and any band-aligned prefix cutoff $D_{\text{cut}} = H_{\text{cut}} b$ ($1 \le H_{\text{cut}} \le H$):

$$\mathrm{GatedBandRMSNorm}\!\big(\Pi_{D_{\text{cut}}}(x)\big) \equiv \Pi_{D_{\text{cut}}}\!\big(\mathrm{GatedBandRMSNorm}(x)\big)$$

Thus truncating trailing frequency bands induces strictly zero normalization drift in all retained low-frequency bands.

---

### 3.5 Tied Prefix Embeddings and Output Projection

The token spectral table $E \in \mathbb{R}^{|\mathcal{V}| \times D}$ is tied between input embedding and language modeling head. At retention ratio $r$ (width $D_{\text{cut}}$), both input lookup and output projection operate solely on the leading slice $E_{\text{sub}} = E[:, :D_{\text{cut}}]$:

$$Z^{(0)} = \mathrm{Lookup}(x,\ E_{\text{sub}}), \qquad \mathrm{Logits} = \mathrm{GatedBandRMSNorm}_{\text{final}}\!\big(Z^{(N_{\text{layers}})}\big)\, E_{\text{sub}}^\top$$

Together with Propositions 1–2 and prefix-sliced linear projections, the entire architecture forms a family of **nested prefix subnetworks** sharing a single parameter tensor.

---

## 4. Training Paradigm: Two-Stage Spectral Self-Distillation

While the architectural modules guarantee structural validity and zero normalization drift under prefix slicing, unconstrained full-width training alone does not prevent linear projections from placing critical features in high-frequency bands. Modulator therefore pairs its architecture with a two-stage spectral training scheme:

1. **Optional Sobolev Spectral Regularization**: A monotonic quadratic frequency penalty $\mathcal{L}_{\text{Sob}} = \mathbb{E}[(k / D)^2 z_k^2]$ gently discourages unnecessary high-frequency energy, biasing core semantics toward coarse low-frequency bands.
2. **Stage 1 (Full-Spectrum Teacher Pretraining)**: Train at full spectral width $r = 1.0$ under standard autoregressive cross-entropy until the full-capacity teacher distribution $P_{\text{full}}(\cdot \mid x_{<t})$ converges.
3. **Stage 2 (Weight-Shared Spectral Self-Distillation)**: At each optimization step, evaluate both the full-spectrum teacher pass and a randomly sampled prefix subnetwork $r \in \mathcal{R}_{\text{sub}} \subset (0, 1)$ on the exact same weights, minimizing:

$$\mathcal{L}_{\text{Stage2}} = \mathcal{L}_{\text{CE}}\!\big(P_{\text{full}},\ y\big) + \lambda_{\text{CE}}\,\mathcal{L}_{\text{CE}}\!\big(P_r,\ y\big) + \lambda_{\text{KL}}\,D_{\text{KL}}\!\big(\mathrm{sg}(P_{\text{full}}) \;\|\; P_r\big)$$

where $\mathrm{sg}(\cdot)$ denotes stop-gradient. Stage 2 concentrates primary predictive semantics into the low-frequency backbone while reserving high-frequency bands for residual refinement, enabling **zero-retraining elastic deployment** across multiple compute budgets.

---

## 5. Asymptotic Complexity and Elastic Parameter Scaling

Let $D = H b$ denote full hidden width, $N_L$ layer count, $M$ parallel operator waves, $N$ sequence length, and $|\mathcal{V}|$ vocabulary size. For an inference retention ratio $r = H_{\text{cut}} / H \in (0, 1]$ ($D_{\text{cut}} = r D$), active parameter counts scale quadratically in all core projections:

| Component | Active Parameters at Ratio $r$ | Scaling Order | Notes |
| :--- | :---: | :---: | :--- |
| Tied Spectral Embedding / Head | $|\mathcal{V}| \cdot r D$ | $O(r)$ | Accesses only leading $r D$ columns |
| `CausalWavefrontConv2d` | $10 C_c + 1$ | $O(1)$ | Constant tiny footprint; $O(r N D)$ FLOPs |
| `GatedBandRMSNorm` | $r D + r H$ | $O(r)$ | Isolated per band; $O(r N D)$ FLOPs |
| `DispersiveBandAttention` | $4 r^2 D^2 + r H$ | **$O(r^2)$** | Projections and attention scores scale with $r$ |
| `WaveletOperatorFFN` | $3 M r^2 D^2 + (2M + 1) r D$ | **$O(r^2)$** | Haar IDWT/DWT adds only $O(D)$ linear overhead |

Consequently, core matrix projections in attention and FFN shrink quadratically as $r^2$ (e.g., to $56.25\%$, $25\%$, and $6.25\%$ of full projection parameters at $r = 0.75, 0.50, 0.25$), providing substantial parameter and compute reduction from a single trained model.

---

## 6. Discussion and Open Architectural Directions

From a purely architectural perspective, Modulator opens several clear directions for further theoretical investigation:

1. **Wavelet Smoothness vs. Compact Support**: Haar wavelets achieve minimal support width (length 2) and the simplest $O(D)$ butterfly structure, at the cost of piecewise-constant approximation artifacts on smooth high-frequency variations. Exploring higher-order orthogonal or biorthogonal wavelets (such as Daubechies-4, Symlets, or learnable lifting schemes) while preserving prefix-tree nesting is a natural extension.
2. **Spectral Causality vs. Cross-Band Expressivity**: `CausalWavefrontConv2d` enforces strict spectral causality so low frequencies never read high frequencies, whereas full-width linear projections in attention and FFN allow cross-band mixing during full-width passes and rely on Stage-2 self-distillation for prefix fidelity. Characterizing the exact trade-off between strictly lower-triangular spectral projections and unconstrained distilled sub-blocks remains an open question.
3. **Joint Continuous Time-Semantic Wavefields**: Modulator introduces a continuous multi-resolution basis along the semantic axis $\xi$ while keeping sequence positions $t$ discrete. Extending multi-resolution wavelet or differential wave operators jointly over both $t$ and $\xi$ may yield richer inductive biases for hierarchical long-context modeling.
