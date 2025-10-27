import time, os, csv, threading, subprocess, statistics as stats
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

# =========================
# CONFIG
# =========================
MODEL_NAME = "distilgpt2"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MAX_NEW_TOKENS = 200
BATCH_SIZES = [1, 2, 4]
DTYPE = torch.float16 if DEVICE == "cuda" else torch.float32
USE_CACHE = True
TEMP = 0.8
TOP_P = 0.9

if DEVICE == "cuda":
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

# =========================
# GPU UTILIZATION SAMPLER
# =========================
class GpuSampler:
    def __init__(self, interval=0.05):
        self.interval = interval
        self.util, self.mem = [], []
        self._stop = threading.Event()
        self._thread, self.backend = None, None
        try:
            import pynvml
            pynvml.nvmlInit()
            self.pynvml = pynvml
            self.handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            self.backend = "pynvml"
        except Exception:
            self.backend = "nvidia-smi"

    def _sample_pynvml(self):
        while not self._stop.is_set():
            u = int(self.pynvml.nvmlDeviceGetUtilizationRates(self.handle).gpu)
            m = int(self.pynvml.nvmlDeviceGetMemoryInfo(self.handle).used // (1024*1024))
            self.util.append(u); self.mem.append(m)
            self._stop.wait(self.interval)

    def _sample_nvidia_smi(self):
        while not self._stop.is_set():
            try:
                out = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used",
                     "--format=csv,noheader,nounits"],
                    stderr=subprocess.DEVNULL, text=True)
                u_str, m_str = out.strip().split(",")
                self.util.append(int(u_str.strip())); self.mem.append(int(m_str.strip()))
            except Exception:
                pass
            self._stop.wait(self.interval)

    def start(self):
        if DEVICE != "cuda": return
        target = self._sample_pynvml if self.backend == "pynvml" else self._sample_nvidia_smi
        self._thread = threading.Thread(target=target, daemon=True)
        self._thread.start()

    def stop(self):
        if DEVICE != "cuda": return
        self._stop.set()
        if self._thread: self._thread.join(timeout=1)

    def summary(self):
        if not self.util:
            return {"gpu_util_avg": None, "gpu_util_p95": None, "gpu_mem_peak": None}
        util_p95 = stats.quantiles(self.util, n=20)[-1] if len(self.util) >= 20 else max(self.util)
        return {
            "gpu_util_avg": sum(self.util)/len(self.util),
            "gpu_util_p95": util_p95,
            "gpu_mem_peak": max(self.mem) if self.mem else None
        }

# =========================
# HELPERS
# =========================
def now_ms(): return time.perf_counter() * 1000.0

def delta_gpu_mem_mb():
    if DEVICE != "cuda": return 0.0
    torch.cuda.synchronize()
    return torch.cuda.memory_allocated() / (1024**2)

@torch.no_grad()
def top_p_sample_from_logits(logits, temperature=1.0, top_p=0.9):
    """Stable nucleus sampling per row."""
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
        dim=-1, index=sorted_idx, src=filtered_sorted_probs)
    next_ids = torch.multinomial(filtered_probs, num_samples=1)
    return next_ids

def build_position_ids(attn_mask: torch.Tensor) -> torch.Tensor:
    """
    Left-padded attention mask -> positions are cumcount of ones minus 1,
    pads (zeros) mapped to 0 so they don't affect attention.
    """
    pos = attn_mask.long().cumsum(dim=1) - 1
    pos = pos.masked_fill(attn_mask == 0, 0)
    return pos

# =========================
# CORE BATCH RUN
# =========================
def run_batch(model, tokenizer, batch_size):
    base = "In embedded system for AI class,"
    prompts = [base if i == 0 else base + f" topic {i}," for i in range(batch_size)]

    # Left padding is important for causal models with padding + cache
    toks = tokenizer(
        prompts, return_tensors="pt", padding=True, truncation=True
    ).to(DEVICE)
    input_ids = toks["input_ids"]
    attn_mask = toks["attention_mask"]

    # FIRST CALL: full prompt (no past), explicit position_ids
    position_ids = build_position_ids(attn_mask)

    # Warmup small generate to compile kernels
    with torch.inference_mode():
        _ = model.generate(**toks, max_new_tokens=4, use_cache=True, do_sample=True)

    mem_before = delta_gpu_mem_mb()
    sampler = GpuSampler(interval=0.05)
    sampler.start()
    t0 = time.perf_counter()

    step_durations = []
    total_tokens_generated = 0
    past_key_values = None

    with torch.inference_mode():
        # First forward on full prompt
        s0 = now_ms()
        out = model(
            input_ids=input_ids,
            attention_mask=attn_mask,
            position_ids=position_ids,
            use_cache=USE_CACHE,
            past_key_values=None
        )
        logits = out.logits[:, -1, :]
        next_ids = top_p_sample_from_logits(logits, temperature=TEMP, top_p=TOP_P)

        # Append first generated token to sequence state
        input_ids = torch.cat([input_ids, next_ids], dim=1)
        attn_mask = torch.cat(
            [attn_mask, torch.ones((batch_size, 1), dtype=attn_mask.dtype, device=DEVICE)], dim=1
        )
        # Next positions start at current prompt lengths
        pos_next = (position_ids.gather(1, (attn_mask.sum(dim=1, keepdim=True)-1).long())
                    if position_ids.numel() > 0 else attn_mask.sum(dim=1, keepdim=True)-1)
        past_key_values = out.past_key_values if USE_CACHE else None
        step_durations.append(now_ms() - s0)
        total_tokens_generated += batch_size

        # Subsequent steps: feed only the last token with position_ids incremented
        for _ in range(MAX_NEW_TOKENS - 1):
            s0 = now_ms()
            # For cached path, feed just the last token
            last_token = input_ids[:, -1:]
            # position id for this last token = current effective length - 1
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
                [attn_mask, torch.ones((batch_size, 1), dtype=attn_mask.dtype, device=DEVICE)], dim=1
            )
            past_key_values = out.past_key_values if USE_CACHE else None

            step_durations.append(now_ms() - s0)
            total_tokens_generated += batch_size

    total_time = time.perf_counter() - t0
    sampler.stop()
    mem_after = delta_gpu_mem_mb()
    util = sampler.summary()

    p50 = stats.median(step_durations)
    p95 = stats.quantiles(step_durations, n=20)[-1] if len(step_durations) >= 20 else max(step_durations)
    throughput = total_tokens_generated / total_time

    return {
        "batch_size": batch_size,
        "p50_ms": p50,
        "p95_ms": p95,
        "throughput_tok_s": throughput,
        "total_time_s": total_time,
        "tokens_generated": total_tokens_generated,
        "gpu_util_avg": util["gpu_util_avg"],
        "gpu_util_p95": util["gpu_util_p95"],
        "gpu_mem_peak_MB": util["gpu_mem_peak"],
        "delta_cuda_mem_MB": float(mem_after - mem_before) if DEVICE == "cuda" else None
    }

# =========================
# LOAD MODEL
# =========================
print(f"Device: {DEVICE}")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
tokenizer.padding_side = "left"                  # <-- crucial with padding for causal models
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME, torch_dtype=DTYPE
).to(DEVICE)
model.config.pad_token_id = tokenizer.pad_token_id
model.config.use_cache = True

# Force eager attention to avoid SDPA/vmap causal-mask asserts
try:
    model.set_default_attn_implementation("eager")
except Exception:
    try:
        model.config.attn_implementation = "eager"
    except Exception:
        os.environ["PYTORCH_ENABLE_SDPA"] = "0"

model.eval()

# =========================
# RUN EXPERIMENTS
# =========================
results = []
for b in BATCH_SIZES:
    print(f"\n=== Running batch_size={b} ===")
    r = run_batch(model, tokenizer, b)
    results.append(r)
    print({k: (round(v,3) if isinstance(v, float) else v) for k,v in r.items()})

# =========================
# SAVE RESULTS
# =========================
csv_path = "batching_results.csv"
with open(csv_path, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
    writer.writeheader()
    for row in results:
        writer.writerow(row)
print(f"\nSaved results to {csv_path}")
