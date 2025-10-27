import torch, time, psutil, os
from transformers import AutoTokenizer, AutoModelForCausalLM

device = "cuda" if torch.cuda.is_available() else "cpu"
model_name = "distilgpt2"

# Load model and tokenizer
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name).to(device)
model.eval()

# Prepare prompt
prompt = "In embedded system for AI class,"
inputs = tokenizer(prompt, return_tensors="pt").to(device)
max_new_tokens = 500

def run_generation(use_cache: bool):
    torch.cuda.empty_cache() if torch.cuda.is_available() else None
    process = psutil.Process(os.getpid())

    start_mem = process.memory_info().rss / (1024**2)  # MB
    start_time = time.time()

    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=0.8,
            top_p=0.9,
            use_cache=use_cache,
            do_sample=True
        )

    elapsed = time.time() - start_time
    end_mem = process.memory_info().rss / (1024**2)  # MB

    tokens_generated = outputs.shape[-1] - inputs["input_ids"].shape[-1]
    tokens_per_sec = tokens_generated / elapsed

    return elapsed, tokens_generated, tokens_per_sec, end_mem - start_mem

# --- Run both conditions ---
print("\n--- Running with use_cache=True ---")
t1, n1, r1, m1 = run_generation(True)
print(f"Time: {t1:.3f}s | Tokens: {n1} | Rate: {r1:.2f} tok/s | ΔMem: {m1:.2f} MB")

print("\n--- Running with use_cache=False ---")
t2, n2, r2, m2 = run_generation(False)
print(f"Time: {t2:.3f}s | Tokens: {n2} | Rate: {r2:.2f} tok/s | ΔMem: {m2:.2f} MB")

# --- Summary ---
print("\n=== Summary ===")
print(f"Speedup with cache: {r1/r2:.2f}× faster")
print(f"Latency improvement: {(t2 - t1):.3f}s")
print(f"Extra memory (cache): {m1:.2f} MB vs {m2:.2f} MB")
