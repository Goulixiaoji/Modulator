"""
Train ~125M 2D Wavelet-Wavefield LM v3 on RTX 4090D 24GB with:
  - 1 TB/s Fused CUDA C++ Multi-Resolution Haar Wavelet-SwiGLU & GatedBandRMSNorm
  - Real pre-tokenized educational mix (50% FineWeb-Edu + 35% Cosmopedia-v2 + 15% FineMath-4plus)
  - Two-Stage Training (262.1M tokens, 4000 steps @ 65,536 tok/step, seq_len=512):
      * Stage 1 (steps 1..2600, 65%): 100% Full-Spectrum + gentle Sobolev smoothness prior
      * Stage 2 (steps 2601..4000, 35%): Joint Full-Spectrum + Chunked KL Self-Distillation (75%/50%/25%)
  - Real-time JSON telemetry (`live_status.json` + `history.jsonl`) every 10 steps for live Web Dashboard!
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import time
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent.parent)); from modulator import ModulatorLM as WaveletWavefield125MLM

DATA_DIR = "/root/autodl-tmp/basalon_v2_chunk/data/bin"
TOK_PATH = "/root/autodl-tmp/basalon_v2_chunk/tokenizer_v2.json"
RUN_DIR = "/root/autodl-tmp/wavefield_cuda/run_125m"

RATIOS = (1.0, 0.75, 0.50, 0.25)
SUB_RATIOS = (0.75, 0.50, 0.25)
SUB_PROBS = (0.35, 0.40, 0.25)


def set_seed(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def query_gpu_stats() -> Dict[str, float]:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw",
             "--format=csv,noheader,nounits"],
            text=True, timeout=2.0,
        ).strip()
        parts = [float(x.strip()) for x in out.split(",")]
        return {"gpu_util": parts[0], "vram_used_mb": parts[1], "vram_total_mb": parts[2], "temp_c": parts[3], "power_w": parts[4]}
    except Exception:
        return {"gpu_util": 0.0, "vram_used_mb": 0.0, "vram_total_mb": 24564.0, "temp_c": 0.0, "power_w": 0.0}


class MultiDomainStream:
    """Zero-copy memmap multi-domain token sampler (50% FineWeb-Edu, 35% Cosmopedia, 15% FineMath)."""

    def __init__(self, specs: List[Tuple[str, float]]):
        self.arrays = [np.memmap(p, dtype=np.uint16, mode="r") for p, _ in specs]
        w = np.array([prob for _, prob in specs], dtype=np.float64)
        self.probs = w / w.sum()

    def sample_batch(self, batch_size: int, seq_len: int, rng: np.random.Generator, device: torch.device):
        dom_idx = rng.choice(len(self.arrays), size=batch_size, p=self.probs)
        x_np = np.empty((batch_size, seq_len), dtype=np.int64)
        y_np = np.empty((batch_size, seq_len), dtype=np.int64)
        for i, d in enumerate(dom_idx):
            arr = self.arrays[d]
            pos = int(rng.integers(0, len(arr) - seq_len - 2))
            chunk = arr[pos : pos + seq_len + 1].astype(np.int64)
            x_np[i] = chunk[:-1]
            y_np[i] = chunk[1:]
        return (
            torch.from_numpy(x_np).to(device, non_blocking=True),
            torch.from_numpy(y_np).to(device, non_blocking=True),
        )


def fixed_val_batches(bin_path: str, num_batches: int, batch_size: int, seq_len: int, seed: int):
    arr = np.memmap(bin_path, dtype=np.uint16, mode="r")
    rng = np.random.default_rng(seed)
    batches = []
    max_pos = len(arr) - seq_len - 2
    for _ in range(num_batches):
        starts = rng.integers(0, max_pos, size=batch_size)
        x_np = np.stack([arr[s : s + seq_len].astype(np.int64) for s in starts])
        y_np = np.stack([arr[s + 1 : s + 1 + seq_len].astype(np.int64) for s in starts])
        batches.append((torch.from_numpy(x_np), torch.from_numpy(y_np)))
    return batches


@torch.no_grad()
def eval_batches(model: WaveletWavefield125MLM, batches, keep_ratio: float, device: torch.device):
    model.eval()
    total_loss, total_tok = 0.0, 0
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for xb, yb in batches:
        xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = model(xb, keep_ratio=keep_ratio)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), yb.reshape(-1), reduction="sum")
        total_loss += loss.item()
        total_tok += yb.numel()
    torch.cuda.synchronize()
    dt_ms = (time.perf_counter() - t0) * 1000.0 / len(batches)
    avg_loss = total_loss / max(total_tok, 1)
    return {"loss": round(avg_loss, 4), "ppl": round(math.exp(min(avg_loss, 20.0)), 2), "ms_per_batch": round(dt_ms, 2)}


@torch.no_grad()
def generate_live_samples(model: WaveletWavefield125MLM, tok: Tokenizer, device: torch.device) -> Dict[str, str]:
    prompt = "In physics, wave interference occurs when "
    out = {}
    model.eval()
    for r in (1.0, 0.75, 0.50):
        set_seed(777)
        ids = tok.encode(prompt, add_special_tokens=False).ids
        x = torch.tensor([ids], dtype=torch.long, device=device)
        for _ in range(44):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                lg = model(x, keep_ratio=r)[:, -1, :32769].float() / 0.75
            v, _ = torch.topk(lg, 40)
            lg[lg < v[:, [-1]]] = float("-inf")
            nxt = torch.multinomial(F.softmax(lg, dim=-1), 1)
            x = torch.cat([x, nxt], dim=1)
        out[f"{int(r*100)}%"] = tok.decode(x[0].tolist())
    return out


def atomic_write_json(path: str, obj: dict) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
    os.replace(tmp, path)


def main():
    os.makedirs(RUN_DIR, exist_ok=True)
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda")
    set_seed(42)

    tok = Tokenizer.from_file(TOK_PATH)
    train_stream = MultiDomainStream([
        (os.path.join(DATA_DIR, "train_fineweb_edu.bin"), 0.50),
        (os.path.join(DATA_DIR, "train_cosmo.bin"), 0.35),
        (os.path.join(DATA_DIR, "train_finemath.bin"), 0.15),
    ])

    val_cosmo_512 = fixed_val_batches(os.path.join(DATA_DIR, "val_cosmo.bin"), 24, 16, 512, seed=101)
    val_fineweb_512 = fixed_val_batches(os.path.join(DATA_DIR, "val_fineweb_edu.bin"), 24, 16, 512, seed=102)
    val_finemath_512 = fixed_val_batches(os.path.join(DATA_DIR, "val_finemath.bin"), 24, 16, 512, seed=103)
    val_cosmo_1024 = fixed_val_batches(os.path.join(DATA_DIR, "val_cosmo.bin"), 24, 8, 1024, seed=104)

    model = WaveletWavefield125MLM(vocab_size=32832, n_layers=13, n_bands=12, band_dim=64, n_waves=3).to(device)
    full_p = model.active_params(1.0)
    param_table = {f"{int(r*100)}%": model.active_params(r) for r in RATIOS}
    print(f"\n========== 125M 2D Wavelet-Wavefield v3 (CUDA C++ 1 TB/s) | params={full_p:,} ==========", flush=True)
    print(f"Active Params by Cutoff: {param_table}", flush=True)

    decay_p, no_decay_p = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim < 2 or "norm" in n or "bias" in n or "conv" in n or "slopes" in n or "gain" in n:
            no_decay_p.append(p)
        else:
            decay_p.append(p)

    total_steps = 4000
    stage2_start = 2601
    warmup = 150
    base_lr = 4e-4
    micro_bs = 32
    grad_accum = 4
    seq_len = 512
    tokens_per_step = micro_bs * grad_accum * seq_len  # 65,536 tokens/step -> 262.1M tokens!
    T_kd = 2.0

    optimizer = torch.optim.AdamW(
        [{"params": decay_p, "weight_decay": 0.1}, {"params": no_decay_p, "weight_decay": 0.0}],
        lr=base_lr, betas=(0.9, 0.95), fused=True,
    )

    def lr_lambda(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        progress = float(step - warmup) / float(max(1, total_steps - warmup))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    rng = np.random.default_rng(2026)
    cut_rng = np.random.default_rng(9999)

    hist_path = os.path.join(RUN_DIR, "history.jsonl")
    eval_path = os.path.join(RUN_DIR, "eval_history.jsonl")
    status_path = os.path.join(RUN_DIR, "live_status.json")
    for p in (hist_path, eval_path):
        if os.path.exists(p):
            os.remove(p)

    t0 = time.perf_counter()
    last_eval: dict = {}
    last_samples: dict = {}
    ema_loss = None
    model.train()

    for step in range(1, total_steps + 1):
        t_step = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        stage_name = "Stage 1: 100% Full-Spectrum + Sobolev" if step < stage2_start else "Stage 2: Joint Full + KL Elastic Distillation"

        for _ in range(grad_accum):
            xb, yb = train_stream.sample_batch(micro_bs, seq_len, rng, device)
            if step < stage2_start:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    logits, sob = model(xb, keep_ratio=1.0, return_sobolev=True)
                    ce = F.cross_entropy(logits.reshape(-1, logits.size(-1)), yb.reshape(-1))
                    loss = (ce + 1e-4 * sob) / grad_accum
                loss.backward()
                step_loss += ce.item() / grad_accum
                del logits, sob, ce, loss
            else:
                # 1) Teacher forward + immediate backward (frees graph before student!)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    logits_full = model(xb, keep_ratio=1.0)
                    loss_full = F.cross_entropy(logits_full.reshape(-1, logits_full.size(-1)), yb.reshape(-1))
                with torch.no_grad():
                    t_bf16 = (logits_full.detach().reshape(-1, logits_full.size(-1)) / T_kd).to(torch.bfloat16)
                step_loss += loss_full.item() / grad_accum
                (0.65 * loss_full / grad_accum).backward()
                del logits_full, loss_full

                # 2) Truncated Student + chunked KL distillation (tiny peak VRAM!)
                r_sub = float(cut_rng.choice(SUB_RATIOS, p=SUB_PROBS))
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    logits_sub = model(xb, keep_ratio=r_sub)
                    flat_s = logits_sub.reshape(-1, logits_sub.size(-1))
                    loss_sub_ce = F.cross_entropy(flat_s, yb.reshape(-1))
                    n_tok = flat_s.shape[0]
                    chunk = 1024
                    kd_sum = 0.0
                    for s0 in range(0, n_tok, chunk):
                        s1 = min(s0 + chunk, n_tok)
                        pt = F.softmax(t_bf16[s0:s1].float(), dim=-1)
                        lps = F.log_softmax(flat_s[s0:s1].float() / T_kd, dim=-1)
                        kd_sum = kd_sum + F.kl_div(lps, pt, reduction="sum")
                    loss_kd = (kd_sum / n_tok) * (T_kd * T_kd)
                    loss_stu = (0.35 * (0.5 * loss_sub_ce + 0.5 * loss_kd)) / grad_accum
                loss_stu.backward()
                del logits_sub, flat_s, t_bf16, loss_sub_ce, loss_kd, loss_stu

        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item()
        optimizer.step()
        scheduler.step()

        ema_loss = step_loss if ema_loss is None else 0.9 * ema_loss + 0.1 * step_loss
        dt_step = time.perf_counter() - t_step
        inst_tok_s = tokens_per_step / max(dt_step, 1e-6)
        elapsed = time.perf_counter() - t0
        avg_tok_s = (step * tokens_per_step) / max(elapsed, 1e-6)
        eta_sec = (total_steps - step) * (elapsed / step)
        cur_lr = scheduler.get_last_lr()[0]

        # Fast telemetry every 10 steps (+ step 1)
        if step == 1 or step % 10 == 0 or step == total_steps:
            rec = {
                "step": step,
                "tokens_m": round(step * tokens_per_step / 1e6, 2),
                "loss": round(step_loss, 4),
                "ema_loss": round(ema_loss, 4),
                "lr": round(cur_lr, 7),
                "grad_norm": round(gn, 3),
                "tok_s": round(inst_tok_s, 1),
                "elapsed_s": round(elapsed, 1),
                "stage": 1 if step < stage2_start else 2,
            }
            with open(hist_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")

            if step % 50 == 0 or step == 1:
                print(
                    f"[125M-v3] step {step:4d}/{total_steps} ({rec['tokens_m']:5.1f}M tok) | "
                    f"loss={step_loss:.4f} (ema={ema_loss:.4f}) | gn={gn:.2f} | "
                    f"{inst_tok_s:,.0f} tok/s | ETA {eta_sec/60:.1f}m",
                    flush=True,
                )

            # Periodic multi-domain + multi-scale evaluation every 250 steps (+ step 100 & final)
            if step in (100, total_steps) or step % 250 == 0:
                sweep = {}
                for r in RATIOS:
                    mc = eval_batches(model, val_cosmo_512, r, device)
                    me = eval_batches(model, val_cosmo_1024, r, device) if r in (1.0, 0.5) else None
                    sweep[f"{int(r*100)}%"] = {
                        "active_params": param_table[f"{int(r*100)}%"],
                        "param_pct": round(param_table[f"{int(r*100)}%"] / full_p * 100.0, 1),
                        "cosmo_ppl_512": mc["ppl"],
                        "cosmo_ppl_1024": me["ppl"] if me else None,
                        "extrap_delta_pct": round((me["ppl"] - mc["ppl"]) / mc["ppl"] * 100.0, 2) if me else None,
                        "ms_per_batch": mc["ms_per_batch"],
                    }
                m_fw = eval_batches(model, val_fineweb_512, 1.0, device)
                m_fm = eval_batches(model, val_finemath_512, 1.0, device)
                last_eval = {
                    "step": step,
                    "tokens_m": rec["tokens_m"],
                    "fineweb_100_ppl": m_fw["ppl"],
                    "finemath_100_ppl": m_fm["ppl"],
                    "sweep": sweep,
                }
                with open(eval_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(last_eval) + "\n")
                last_samples = generate_live_samples(model, tok, device)
                torch.save(model.state_dict(), os.path.join(RUN_DIR, "wavefield_125m_latest.pt"))
                print(
                    f"  >>> [EVAL@{step}] Cosmo100={sweep['100%']['cosmo_ppl_512']:.2f} "
                    f"(Extrap1024={sweep['100%']['cosmo_ppl_1024']:.2f}, {sweep['100%']['extrap_delta_pct']:+.1f}%) | "
                    f"FineWeb100={m_fw['ppl']:.2f} | FineMath100={m_fm['ppl']:.2f} | "
                    f"Cosmo75={sweep['75%']['cosmo_ppl_512']:.2f} | Cosmo50={sweep['50%']['cosmo_ppl_512']:.2f} | "
                    f"Cosmo25={sweep['25%']['cosmo_ppl_512']:.2f}",
                    flush=True,
                )
                model.train()

            # Learned dispersion slopes (mean across 13 layers for each of 12 bands)
            slopes_per_band = torch.stack(
                [F.softplus(blk.attn.raw_slopes.detach().cpu()) for blk in model.blocks], dim=0
            ).mean(dim=0).tolist()
            status = {
                "model_name": "2D Wavelet-Wavefield LM v3 (125M, Fused CUDA C++ 1 TB/s)",
                "state": "completed" if step == total_steps else "running",
                "stage_name": stage_name,
                "step": step,
                "total_steps": total_steps,
                "stage2_start": stage2_start,
                "progress_pct": round(step / total_steps * 100.0, 2),
                "tokens_m": rec["tokens_m"],
                "total_tokens_m": round(total_steps * tokens_per_step / 1e6, 1),
                "full_params": full_p,
                "param_table": param_table,
                "loss": rec["loss"],
                "ema_loss": rec["ema_loss"],
                "lr": rec["lr"],
                "grad_norm": rec["grad_norm"],
                "inst_tok_s": rec["tok_s"],
                "avg_tok_s": round(avg_tok_s, 1),
                "elapsed_s": rec["elapsed_s"],
                "eta_s": round(eta_sec, 1),
                "gpu": query_gpu_stats(),
                "dispersion_slopes_mean": [round(x, 5) for x in slopes_per_band],
                "last_eval": last_eval,
                "samples": last_samples,
                "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            }
            atomic_write_json(status_path, status)

    print("\n125M 2D Wavelet-Wavefield v3 training complete!", flush=True)


if __name__ == "__main__":
    main()

