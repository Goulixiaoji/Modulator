"""
Quickstart CLI inference & zero-retrain elastic truncation demo for Modulator-125M.

Example:
    python scripts/inference.py \
        --ckpt path/to/wavefield_125m_latest.pt \
        --tokenizer path/to/tokenizer_v2.json \
        --prompt "In physics, a wave is a disturbance that transfers energy" \
        --ratios 1.0 0.75 0.50 0.25
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from modulator import ModulatorLM
from modulator.ops import has_cuda_kernels


@torch.no_grad()
def generate(
    model: ModulatorLM,
    tok: Tokenizer,
    prompt: str,
    keep_ratio: float = 1.0,
    max_new_tokens: int = 64,
    temperature: float = 0.0,
    top_k: int = 40,
    rep_penalty: float = 1.10,
    device: torch.device = torch.device("cpu"),
) -> str:
    # Handle BOS cleanly without accidentally appending trailing EOS!
    enc_sp = tok.encode(prompt, add_special_tokens=True).ids
    enc_raw = tok.encode(prompt, add_special_tokens=False).ids
    bos_id = enc_sp[0] if len(enc_sp) > len(enc_raw) else None
    eos_id = enc_sp[-1] if len(enc_sp) >= len(enc_raw) + 2 else None

    ids = ([bos_id] + enc_raw) if bos_id is not None else list(enc_raw)
    x = torch.tensor([ids], dtype=torch.long, device=device)

    for _ in range(max_new_tokens):
        logits = model(x, keep_ratio=keep_ratio)
        next_logits = logits[:, -1, :].float()
        if rep_penalty > 1.0:
            for tid in set(x[0, -32:].tolist()):
                if next_logits[0, tid] > 0:
                    next_logits[0, tid] /= rep_penalty
                else:
                    next_logits[0, tid] *= rep_penalty
        if temperature <= 0.0:
            nxt = next_logits.argmax(dim=-1, keepdim=True)
        else:
            next_logits = next_logits / temperature
            if top_k > 0:
                v, _ = torch.topk(next_logits, top_k)
                next_logits[next_logits < v[:, [-1]]] = float("-inf")
            nxt = torch.multinomial(F.softmax(next_logits, dim=-1), num_samples=1)
        if eos_id is not None and int(nxt.item()) == eos_id:
            break
        x = torch.cat([x, nxt], dim=1)

    out_ids = x[0].tolist()
    if bos_id is not None and len(out_ids) > 0 and out_ids[0] == bos_id:
        out_ids = out_ids[1:]
    return tok.decode(out_ids, skip_special_tokens=True)


def main():
    ap = argparse.ArgumentParser(description="Modulator-125M Elastic Truncation Inference")
    ap.add_argument("--ckpt", type=str, required=True, help="Path to Modulator-125M .pt checkpoint")
    ap.add_argument("--tokenizer", type=str, required=True, help="Path to tokenizer_v2.json")
    ap.add_argument("--prompt", type=str, default="In physics, a wave is a disturbance that transfers energy")
    ap.add_argument("--ratios", type=float, nargs="+", default=[1.0, 0.75, 0.50, 0.25])
    ap.add_argument("--max_new_tokens", type=int, default=64)
    ap.add_argument("--temperature", type=float, default=0.0)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
    print(f"Device: {device} | dtype: {dtype} | Fused CUDA Kernels: {has_cuda_kernels()}")

    tok = Tokenizer.from_file(args.tokenizer)
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    sd = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
    sd = {k.replace("_orig_mod.", ""): v for k, v in sd.items()}

    vocab_size, d_full = sd["embed.weight"].shape
    n_layers = max(int(k.split(".")[1]) for k in sd if k.startswith("blocks.")) + 1
    model = ModulatorLM(vocab_size=vocab_size, n_layers=n_layers, n_bands=12, band_dim=d_full // 12, n_waves=3)
    model.load_state_dict(sd, strict=True)
    model = model.to(device=device, dtype=dtype).eval()

    print(f"\nPrompt: {args.prompt!r}\n" + "=" * 72)
    for r in args.ratios:
        act_m = model.active_params(r) / 1e6
        text = generate(model, tok, args.prompt, keep_ratio=r, max_new_tokens=args.max_new_tokens, temperature=args.temperature, device=device)
        print(f"\n[{int(r * 100):3d}% spectrum | {act_m:5.1f}M active params]\n{text}")


if __name__ == "__main__":
    main()
