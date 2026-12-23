# nanami-runtime

Minimal, self-contained `llama.cpp` compatibility patch and GGUF exporter for **[`shima-ai/Nanami-3B-v0.1.0-prealpha`](https://huggingface.co/shima-ai/Nanami-3B-v0.1.0-prealpha)** (22-layer O(1) KV cache + single-graph zero-router dynamic `K=1` early exit).

> For training scripts, ablations, and Restoring-Spring Basin Distillation research, see [`shima-ai-labs/nanbeige-deq`](https://github.com/shima-ai-labs/nanbeige-deq). For PyTorch / `transformers` (`trust_remote_code=True`) inference, load the model repo directly.

## What This Patch Adds to `llama.cpp`

Pinned to `ggml-org/llama.cpp@de66854b32405bd7a174e32a4b7f6782cc960ed9`:
- **22-layer O(1) KV cache** (`44 KiB/tok` F16 KV — 2× smaller than stock 44-KV Nanbeige4.3).
- **Single-graph dynamic `K=1` early exit:** Pass 0 and Pass 1 share one reusable 1-loop CUDA Graph (`z = z_0 + mix * (z_in - z_0)`) with a 4-byte GPU `max(softmax(logits_1))` confidence readout (**99.6–99.7% graph reuse**, 0 changed-size reallocs).
- **F32 preservation** for DEQ adapter tensors (`deq_u_proj`, `deq_init_proj`, `deq_beta`) during `llama-quantize`.
- **Runtime exit threshold override** via `LLAMA_DEQ_EXIT_CONF` (`0.95` default, `0.85` fastest, `0.98` peak accuracy, `0.0` fixed `K=2`).

## Build

```bash
git clone https://github.com/ggml-org/llama.cpp
cd llama.cpp
git checkout de66854b32405bd7a174e32a4b7f6782cc960ed9
git apply /path/to/nanami-runtime/patches/llama_cpp_nanami_deq.patch

cmake -B build -DGGML_CUDA=ON
cmake --build build --target llama-cli llama-completion llama-server llama-quantize -j
```

## Run (Pre-Quantized GGUF)

```bash
# OpenAI-compatible server (supports tool calling via --jinja)
LLAMA_DEQ_EXIT_CONF=0.95 ./build/bin/llama-server \
  -m Nanami-3B-v0.1.0-prealpha-Q4_K_M.gguf \
  -ngl 99 -fa on -c 32768 --jinja \
  --host 127.0.0.1 --port 8080

# CLI completion
LLAMA_DEQ_EXIT_CONF=0.95 ./build/bin/llama-completion \
  -m Nanami-3B-v0.1.0-prealpha-Q4_K_M.gguf \
  -ngl 99 -fa on -c 32768 \
  --temp 0.6 --top-p 0.95 --repeat-penalty 1.0 \
  -p "Explain Deep Equilibrium Models in 3 bullets."
```

> **Sampling tip:** Always keep `--repeat-penalty 1.0` (default `1.1` degrades code/XML syntax on Q4_K_M).

## Convert & Quantize from HF Safetensors

```bash
python scripts/export_gguf.py \
  --model-dir /path/to/Nanami-3B-v0.1.0-prealpha \
  --llama-cpp-dir /path/to/llama.cpp \
  --out-f16 Nanami-3B-v0.1.0-prealpha-F16.gguf \
  --quant Q4_K_M
```
