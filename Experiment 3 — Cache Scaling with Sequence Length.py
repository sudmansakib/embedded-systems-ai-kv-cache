# =========================
# Experiment 3 — Cache Scaling with Sequence Length
# =========================
# Varies prompt length (32, 128, 256) with batch=1, measures latency/token and memory,
# computes theoretical KV size, and plots results.

import os
os.environ["PYTORCH_ENABLE_SDPA"] = "0"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import time, csv
import statistics as stats
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
import matplotlib.pyplot as plt

# ----- Config -----
MODEL_NAME = "distilgpt2"       # L=6, n_embd=768, n_head=12
RUN_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.float16 if RUN_DEVICE == "cuda" else torch.float32
USE_CACHE = True
TEMP = 0.8
TOP_P = 0.9

PROMPT_LENGTHS = [32, 128, 256]
MAX_NEW_TOKENS = 200  # keep same across runs to isolate prompt-length effect
TOKEN_TEXT = " the"   # token repeated to build prompts (safe for GPT2 tokenizer)

# ----- Model specs (for KV theory) -----
L = 6
n_embd = 768
s_bytes = 2 if DTYPE in (torch.float16, torch.bfloat16) else 4

# ----- Helpers -----
def build_position_ids(attn_mask: torch.Tensor) -> torch.Tensor:
    pos = attn_mask.long().cumsum(dim=1) - 1
    pos = pos.masked_fill(attn_mask == 0, 0)
    return pos

@torch.no_grad()
def top_p_sample_from_logits(logits, temperature=1.0, top_p=0.9):
    if temperature != 1.0:
        logits = logits / temperature
    sorted_logits, sorted_idx = torch.sort(logits, dim=-1, descending=True)
    sorted_probs = torch.softmax(sorted_logits, dim=-1)
    cumprobs = torch.cumsum(sorted_probs, dim=-1)
    mask = cumprobs <= top_p
    mask[..., 0] = True
    filtered_sorted_probs = torch.where(mask, sorted_probs, torch.zeros_like(sorted_probs))
    denom = filtered_sorted_probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    filtered_sorted_probs = filtered_sorted_probs / denom
    filtered_probs = torch.zeros_like(filtered_sorted_probs).scatter(
        dim=-1, index=sorted_idx, src=filtered_sorted_probs
    )
    next_ids = torch.multinomial(filtered_probs, num_samples=1)
    return next_ids

def cuda_mem_mb():
    if RUN_DEVICE != "cuda": return 0.0
    torch.cuda.synchronize()
    return torch.cuda.memory_allocated() / (1024**2)

# ----- Load model/tokenizer -----
print(f"Device: {RUN_DEVICE}")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
tokenizer.padding_side = "left"
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, torch_dtype=DTYPE).to(RUN_DEVICE)
model.config.pad_token_id = tokenizer.pad_token_id
model.config.use_cache = True
try:
    model.set_default_attn_implementation("eager")
except Exception:
    try:
        model.config.attn_implementation = "eager"
    except Exception:
        pass
model.eval()

# Warmup (tiny) to spin up kernels
with torch.inference_mode():
    warm = tokenizer(["Hello"], return_tensors="pt").to(RUN_DEVICE)
    _ = model.generate(**warm, max_new_tokens=4, use_cache=True, do_sample=True)

rows = []

for P in PROMPT_LENGTHS:
    # Build a single prompt of exactly P tokens (approx; tokenizer may differ by 1–2)
    prompt = ("In embedded system for AI class," + TOKEN_TEXT * P).strip()
    toks = tokenizer([prompt], return_tensors="pt", padding=True, truncation=True).to(RUN_DEVICE)

    input_ids = toks["input_ids"]
    attn_mask = toks["attention_mask"]
    position_ids = build_position_ids(attn_mask)

    step_ms = []
    total_tokens = 0
    past_key_values = None

    # Track CUDA mem delta across this run
    mem_before = cuda_mem_mb()
    t0 = time.perf_counter()

    with torch.inference_mode():
        # First forward over full prompt
        s0 = time.perf_counter()
        out = model(
            input_ids=input_ids,
            attention_mask=attn_mask,
            position_ids=position_ids,
            use_cache=USE_CACHE,
            past_key_values=None
        )
        logits = out.logits[:, -1, :]
        next_ids = top_p_sample_from_logits(logits, temperature=TEMP, top_p=TOP_P)
        input_ids = torch.cat([input_ids, next_ids], dim=1)
        attn_mask = torch.cat(
            [attn_mask, torch.ones((1, 1), dtype=attn_mask.dtype, device=RUN_DEVICE)], dim=1
        )
        past_key_values = out.past_key_values if USE_CACHE else None
        step_ms.append((time.perf_counter() - s0) * 1000.0)
        total_tokens += 1

        # Subsequent decoding (one-token input with cache)
        for _ in range(MAX_NEW_TOKENS - 1):
            s0 = time.perf_counter()
            last_token = input_ids[:, -1:]
            pos_next = (attn_mask.sum(dim=1, keepdim=True) - 1).long()
            out = model(
                input_ids=last_token,
                attention_mask=torch.ones_like(last_token, dtype=attn_mask.dtype),
                position_ids=pos_next,
                use_cache=USE_CACHE,
                past_key_values=past_key_values
            )
            logits = out.logits[:, -1, :]
            next_ids = top_p_sample_from_logits(logits, temperature=TEMP, top_p=TOP_P)

            input_ids = torch.cat([input_ids, next_ids], dim=1)
            attn_mask = torch.cat(
                [attn_mask, torch.ones((1, 1), dtype=attn_mask.dtype, device=RUN_DEVICE)], dim=1
            )
            past_key_values = out.past_key_values if USE_CACHE else None

            step_ms.append((time.perf_counter() - s0) * 1000.0)
            total_tokens += 1

    total_time = time.perf_counter() - t0
    mem_after = cuda_mem_mb()
    delta_mb = float(mem_after - mem_before)

    # Empirical per-token latency
    p50 = stats.median(step_ms)
    p95 = stats.quantiles(step_ms, n=20)[-1] if len(step_ms) >= 20 else max(step_ms)
    throughput = total_tokens / total_time

    # Theoretical KV size at END of run (final sequence length S = P + MAX_NEW_TOKENS)
    S_final = int(attn_mask.sum().item())  # current length
    kv_bytes_theory = 2 * L * n_embd * s_bytes * S_final  # 2 for K+V

    row = {
        "device": RUN_DEVICE,
        "prompt_tokens": P,
        "final_seq_len": S_final,
        "p50_ms": p50,
        "p95_ms": p95,
        "throughput_tok_s": throughput,
        "total_time_s": total_time,
        "delta_cuda_mem_MB": delta_mb if RUN_DEVICE == "cuda" else None,
        "kv_bytes_theory": kv_bytes_theory
    }
    rows.append(row)
    print(row)

# ----- Save CSV -----
csv_path = "cache_scaling_seq.csv"
with open(csv_path, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    for r in rows:
        writer.writerow(r)
print(f"\nSaved results to {csv_path}")

# ----- Plots -----
seq_lens = [r["final_seq_len"] for r in rows]
lat_p50 = [r["p50_ms"] for r in rows]
kv_mb   = [r["kv_bytes_theory"] / (1024**2) for r in rows]

# Latency/token vs sequence length
plt.figure()
plt.plot(seq_lens, lat_p50, marker="o")
plt.xlabel("Final sequence length (tokens)")
plt.ylabel("Latency per token (ms) [p50]")
plt.title("Latency per token vs Sequence Length (B=1, use_cache=True)")
plt.grid(True)
plt.tight_layout()
plt.savefig("latency_vs_seq.png")
print("Saved latency plot to latency_vs_seq.png")

# KV bytes vs sequence length (theory)
plt.figure()
plt.plot(seq_lens, kv_mb, marker="o")
plt.xlabel("Final sequence length (tokens)")
plt.ylabel("Theoretical KV size (MiB)")
plt.title("KV Cache Size vs Sequence Length (Theory)")
plt.grid(True)
plt.tight_layout()
plt.savefig("kv_mem_vs_seq.png")
print("Saved KV size plot to kv_mem_vs_seq.png")
