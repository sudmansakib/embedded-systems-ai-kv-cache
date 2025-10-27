# Memory Systems and KV Cache Exploration  
**Course:** Embedded Systems for AI  
**Author:** <Your Name>  
**Semester:** Fall 2025  

---

## 📘 Overview
This repository contains experiments and analysis on how **memory systems and cache architectures** affect Transformer performance, focusing on **Key–Value (KV) caching** during autoregressive inference.

The experiments were conducted using PyTorch and Hugging Face Transformers with both CPU and GPU backends.

---

## ⚗️ Experiments

### **Experiment 1 — With and Without KV-Cache**
Measured generation speed, latency, and GPU memory usage with `use_cache=True` vs `use_cache=False`.  
- Demonstrated 1.8× speedup at the cost of ~600 MB additional memory.

### **Experiment 2 — Batching Effect**
Tested batch sizes {1, 2, 4} for DistilGPT2.  
- Throughput scaled nearly linearly (119 → 245 → 495 tok/s).  
- Latency per token remained flat (~7–8 ms).  
- Memory and utilization grew moderately.

### **Experiment 3 — Cache Scaling with Sequence Length**
Varied prompt length {32, 128, 256}.  
- Observed linear growth in both per-token latency and KV memory footprint.  
- Verified against theoretical scaling:  
  \[
  KV(S) = 2L n_{embd} s S
  \]

---

## 🧠 Key Takeaways
- KV-cache trades memory for speed (O(S) instead of O(S²)).
- Batching improves throughput without large latency penalties.
- Longer sequences linearly increase cache footprint and decoding time.
- GPUs with larger memory benefit more from caching and batching.

---

## 📊 Files and Results
| File | Description |
|------|--------------|
| `Experiment 1 — KV Cache.py` | Cache on/off timing experiment |
| `Experiment 2 — Batching Effect.py` | Batch scaling benchmark |
| `Experiment 3 — Cache Scaling.py` | Sequence length scaling |
| `kv_cache_study.tex` | LaTeX write-up for report |
| `latency_vs_seq.png`, `kv_mem_vs_seq.png` | Plots for Experiment 3 |
| `batching_results.csv`, `cache_scaling_seq.csv` | Logged metrics |

---

## 🧩 Environment
- **Python:** 3.10+
- **PyTorch:** ≥2.0
- **Transformers:** ≥4.35
- **GPU:** NVIDIA RTX 3050 (CUDA 13.0)
- **OS:** Windows 11 + Visual Studio

---

## 🚀 Run Instructions
```bash
pip install torch torchvision torchaudio transformers matplotlib
python "Experiment 3 — Cache Scaling.py"
