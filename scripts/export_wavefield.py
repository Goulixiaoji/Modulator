import json
import math
import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent.parent)); from modulator.model import ModulatorLM as WaveletWavefield125MLM, build_rope_cache

CKPT_PATH = "run_125m/wavefield_125m_latest.pt"
TOK_PATH = "/root/autodl-tmp/basalon_v2_chunk/tokenizer_v2.json"
OUT_JSON = "run_125m/demo_results_125m.json"
OUT_NPZ  = "run_125m/real_wavefield_125m.npz"

device = torch.device("cuda")
dtype = torch.bfloat16

tok = Tokenizer.from_file(TOK_PATH)
# Inspect special tokens to handle BOS cleanly without trailing EOS!
enc_test = tok.encode("I ate a red", add_special_tokens=True)
enc_raw  = tok.encode("I ate a red", add_special_tokens=False)
bos_id = enc_test.ids[0] if (len(enc_test.ids) > len(enc_raw.ids)) else None
print(f"Tokenizer test | with_special={enc_test.ids} ({enc_test.tokens}) | raw={enc_raw.ids} ({enc_raw.tokens}) | bos_id={bos_id}")

def encode_prompt(text: str) -> list[int]:
    ids = tok.encode(text, add_special_tokens=False).ids
    return ([bos_id] + ids) if bos_id is not None else ids

ck = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)
sd = ck["model"] if "model" in ck else (ck["model_state_dict"] if "model_state_dict" in ck else ck)
sd = {k.replace("_orig_mod.", ""): v for k, v in sd.items()}

vocab_size = sd["embed.weight"].shape[0]
d_full = sd["embed.weight"].shape[1]
n_layers = max(int(k.split(".")[1]) for k in sd if k.startswith("blocks.")) + 1

model = WaveletWavefield125MLM(vocab_size=vocab_size, n_layers=n_layers, n_bands=12, band_dim=64, n_waves=3)
model.load_state_dict(sd, strict=True)
model = model.to(device=device, dtype=dtype).eval()

def exact_haar_idwt_16(z_spec: torch.Tensor) -> torch.Tensor:
    orig_shape = z_spec.shape
    d = orig_shape[-1]
    G = d // 16
    x = z_spec.float().view(*orig_shape[:-1], 16, G).transpose(-1, -2).clone()
    inv_s2 = 1.0 / math.sqrt(2.0)
    a, b = x[..., 0].clone(), x[..., 1].clone()
    x[..., 0] = (a + b) * inv_s2; x[..., 1] = (a - b) * inv_s2
    a, b = x[..., 0:2].clone(), x[..., 2:4].clone()
    x[..., 0:4:2] = (a + b) * inv_s2; x[..., 1:4:2] = (a - b) * inv_s2
    a, b = x[..., 0:4].clone(), x[..., 4:8].clone()
    x[..., 0:8:2] = (a + b) * inv_s2; x[..., 1:8:2] = (a - b) * inv_s2
    a, b = x[..., 0:8].clone(), x[..., 8:16].clone()
    x[..., 0:16:2] = (a + b) * inv_s2; x[..., 1:16:2] = (a - b) * inv_s2
    return x.reshape(*orig_shape)

@torch.no_grad()
def generate_text(prompt: str, keep_ratio: float, max_new_tokens: int = 44, temperature: float = 0.0, top_k: int = 40, rep_penalty: float = 1.12):
    ids = encode_prompt(prompt)
    x = torch.tensor([ids], dtype=torch.long, device=device)
    gen = torch.Generator(device=device).manual_seed(42)
    eos_id = enc_test.ids[-1] if (len(enc_test.ids) >= len(enc_raw.ids) + 2) else None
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
            probs = F.softmax(next_logits, dim=-1)
            nxt = torch.multinomial(probs, num_samples=1, generator=gen)
        if eos_id is not None and int(nxt.item()) == eos_id:
            break
        x = torch.cat([x, nxt], dim=1)
    out_ids = x[0].tolist()
    if bos_id is not None and len(out_ids) > 0 and out_ids[0] == bos_id:
        out_ids = out_ids[1:]
    return tok.decode(out_ids, skip_special_tokens=True)

prompts = [
    "In physics, a wave is a disturbance that transfers energy",
    "To calculate the area of a circle, we use the formula",
    "Once upon a time, a curious little girl found a red",
]
ratios = [1.0, 0.75, 0.50, 0.25]
gen_results = {}

print("\n================ 1. LIVE GENERATION COMPARISON (NO EOS BUG!) ================")
for p in prompts:
    gen_results[p] = {}
    print(f"\n[Prompt]: {p!r}")
    for r in ratios:
        out_g = generate_text(p, keep_ratio=r, max_new_tokens=48, temperature=0.0, rep_penalty=1.10)
        out_s = generate_text(p, keep_ratio=r, max_new_tokens=48, temperature=0.65, top_k=40, rep_penalty=1.10)
        gen_results[p][f"{int(r*100)}%"] = {"greedy": out_g, "sampled": out_s}
        print(f"  [{int(r*100):3d}%]: {out_g}")

print("\n================ 2. RTX 4090D LATENCY & THROUGHPUT BENCHMARK ================")
bench = {}
for label, (B, N) in [("batch_B16_N512", (16, 512)), ("batch_B8_N512", (8, 512)), ("long_B4_N1024", (4, 1024))]:
    x_dummy = torch.randint(0, 32000, (B, N), device=device)
    bench[label] = {}
    base_ms = None
    for r in ratios:
        d_cut = model.resolve_d_cut(r)
        active_p = vocab_size * d_cut + sum(b.active_params(d_cut) for b in model.blocks) + model.final_norm.active_params(d_cut)
        for _ in range(10):
            with torch.no_grad():
                _ = model(x_dummy, keep_ratio=r)
        torch.cuda.synchronize()
        start_ev = torch.cuda.Event(enable_timing=True)
        end_ev = torch.cuda.Event(enable_timing=True)
        iters = 30
        start_ev.record()
        for _ in range(iters):
            with torch.no_grad():
                _ = model(x_dummy, keep_ratio=r)
        end_ev.record()
        torch.cuda.synchronize()
        ms = start_ev.elapsed_time(end_ev) / iters
        if base_ms is None:
            base_ms = ms
        speedup = base_ms / ms
        tok_s = (B * N) / (ms / 1000.0)
        bench[label][f"{int(r*100)}%"] = {
            "d_cut": d_cut,
            "active_params_M": round(active_p / 1e6, 2),
            "latency_ms": round(ms, 3),
            "speedup": round(speedup, 2),
            "throughput_tok_s": round(tok_s, 1),
        }
        print(f"  [{label}] {int(r*100):3d}% (d={d_cut:3d}, {active_p/1e6:5.1f}M) | {ms:6.2f} ms | {speedup:4.2f}x | {tok_s:,.0f} tok/s")

print("\n================ 3. REAL 125M WAVEFIELD TENSORS & NEXT-TOKEN TOP-5 ================")
words = ["apple", "orange", "banana", "computer", "wave", "water", "king", "queen", "red", "blue"]
word_spec, word_spatial, word_ids = {}, {}, {}
for w in words:
    ids_w = tok.encode(" " + w, add_special_tokens=False).ids
    tid = ids_w[-1] if len(ids_w) > 0 else tok.encode(w, add_special_tokens=False).ids[0]
    word_ids[w] = int(tid)
    emb = model.embed.weight[tid].detach().float().cpu()
    word_spec[w] = emb.numpy()
    word_spatial[w] = exact_haar_idwt_16(emb).numpy()

all_emb = model.embed.weight[:32769].detach().float()
band_energy = all_emb.view(32769, 12, 64).pow(2).mean(dim=(0, 2)).cpu().numpy()
band_energy_pct = (band_energy / band_energy.sum() * 100.0).tolist()
slopes = torch.stack([F.softplus(blk.attn.raw_slopes.detach().float()) for blk in model.blocks]).cpu().numpy()

def extract_sentence_wavefield(text: str):
    ids = encode_prompt(text)
    tok_strs = [tok.decode([i]) for i in ids]
    x = torch.tensor([ids], dtype=torch.long, device=device)
    B, N = x.shape
    d_cut = model.d_full
    with torch.no_grad():
        z = F.embedding(x, model.embed.weight[:, :d_cut])
        cos, sin = build_rope_cache(N, model.band_dim, z.device, z.dtype)
        idx = torch.arange(N, device=z.device, dtype=torch.float32)
        raw_delta = idx.unsqueeze(1) - idx.unsqueeze(0)
        delta = raw_delta.clamp(min=0.0).view(1, 1, N, N)
        causal_mask = (raw_delta < 0).view(1, 1, N, N)

        layers_spec = [z[0].float().cpu().numpy()]
        layers_spatial = [exact_haar_idwt_16(z[0].float()).cpu().numpy()]
        for blk in model.blocks:
            z = blk(z, d_cut, cos, sin, delta, causal_mask)
            layers_spec.append(z[0].float().cpu().numpy())
            layers_spatial.append(exact_haar_idwt_16(z[0].float()).cpu().numpy())
        z_final = model.final_norm(z, d_cut)
        logits = F.linear(z_final, model.embed.weight[:, :d_cut])
        probs = F.softmax(logits[0, -1].float(), dim=-1)
        top5_p, top5_i = torch.topk(probs, 5)
        top5 = [(tok.decode([int(i)]), round(float(p), 4)) for i, p in zip(top5_i, top5_p)]
    return tok_strs, np.stack(layers_spec, axis=0), np.stack(layers_spatial, axis=0), top5

sent1_toks, sent1_spec, sent1_spat, sent1_top5 = extract_sentence_wavefield("I ate a red")
sent2_toks, sent2_spec, sent2_spat, sent2_top5 = extract_sentence_wavefield("In physics, a wave is a disturbance that transfers")
print(f"  Prompt 'I ate a red' -> tokens={sent1_toks} | Top-5 next: {sent1_top5}")
print(f"  Prompt 'In physics, a wave is a disturbance that transfers' -> Top-5 next: {sent2_top5}")

npz_dict = {
    "band_energy": band_energy.astype(np.float32),
    "slopes": slopes.astype(np.float32),
    "sent1_spec": sent1_spec.astype(np.float16),
    "sent1_spatial": sent1_spat.astype(np.float16),
    "sent2_spec": sent2_spec.astype(np.float16),
    "sent2_spatial": sent2_spat.astype(np.float16),
}
for w in words:
    npz_dict[f"word_spec_{w}"] = word_spec[w].astype(np.float32)
    npz_dict[f"word_spatial_{w}"] = word_spatial[w].astype(np.float32)
np.savez_compressed(OUT_NPZ, **npz_dict)

summary_out = {
    "vocab_size": vocab_size,
    "d_full": d_full,
    "n_layers": n_layers,
    "band_energy_pct": [round(x, 3) for x in band_energy_pct],
    "generation": gen_results,
    "benchmark_4090d": bench,
    "sent1_tokens": sent1_toks,
    "sent1_top5_next": sent1_top5,
    "sent2_tokens": sent2_toks,
    "sent2_top5_next": sent2_top5,
    "word_ids": word_ids,
}
with open(OUT_JSON, "w", encoding="utf-8") as f:
    json.dump(summary_out, f, indent=2, ensure_ascii=False)
print("ALL EXPORTED CLEANLY!")

