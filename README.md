# Standalone Gemma 3

A from-scratch, dependency-light PyTorch implementation of Google's **Gemma 3** architecture — no 🤗 Transformers required for inference. Everything needed to load the official pretrained weights and generate text lives in two self-contained Jupyter notebooks.

## Contents

| Notebook | Description |
|---|---|
| [`standalone-gemma3.ipynb`](./Gemma/standalone-gemma3.ipynb) | Baseline implementation: architecture, weight loading, tokenizer, and naive (recompute-every-step) text generation. |
| [`standalone-gemma3-plus-kvcache.ipynb`](./Gemma/standalone-gemma3-plus-kvcache.ipynb) | Same architecture with a key/value cache added to `GroupedQueryAttention` and `Gemma3Model`, so generation only runs the newest token through the network each step instead of the whole sequence. |

## Features

- **Full architecture, implemented from first principles**: grouped-query attention (GQA), Gemma-style RMSNorm (zero-centered weights, `(1 + w)` scaling, float32 norm math), dual RoPE bases (separate `theta` for local vs. global attention layers), alternating sliding-window / full-attention transformer blocks, QK-norm, and embedding weight tying.
- **Loads official pretrained weights** directly from the Hugging Face Hub (`google/gemma-3-*`) and maps them onto the custom module, no `transformers` model classes involved.
- **Minimal custom tokenizer wrapper** around 🤗 `tokenizers`, including the Gemma chat template (`<start_of_turn>` / `<end_of_turn>`).
- **Streaming, greedy text generation**, with optional KV caching for faster autoregressive decoding.
- **Tiny dependency footprint**: `torch`, `tokenizers`, `huggingface_hub`, and `safetensors` — that's it.

## Model configuration

Both notebooks are wired up for **Gemma 3 270M** (base or instruction-tuned):

| Param | Value |
|---|---|
| Vocab size | 262,144 |
| Context length | 32,768 |
| Embedding dim | 640 |
| Layers | 18 |
| Attention heads | 4 |
| KV groups | 1 |
| Head dim | 256 |
| Hidden (MLP) dim | 2,048 |
| Sliding window | 512 |
| RoPE base (local / global) | 10,000 / 1,000,000 |
| dtype | `bfloat16` |

Layers alternate 5 sliding-window blocks to 1 full-attention block (`full_attention` at layers 6, 12, and 18), matching Gemma 3's published architecture. Total parameters: **435.9M** (**268.1M** unique, after accounting for tied input/output embeddings).

The weight-loading code also handles sharded checkpoints (`model.safetensors.index.json`) for larger Gemma 3 sizes, but only the 270M hyperparameter dict is currently defined — add a config block for other sizes to use them.

## Requirements

- Python 3.10+
- `torch`
- `tokenizers`
- `huggingface_hub`
- `safetensors`

```bash
pip install torch tokenizers huggingface_hub safetensors
```

A CUDA or MPS device is picked up automatically if available; otherwise the model runs on CPU.

## Usage

1. **Accept the license** for the Gemma 3 model you want on its [Hugging Face model page](https://huggingface.co/google/gemma-3-270m) (gated repo).
2. **Authenticate** with the Hub — the notebooks call `huggingface_hub.login()` interactively, or you can set the `HF_TOKEN` environment variable ahead of time.
3. **Run the notebook top to bottom.** Each one will:
   - build the model from the config dict,
   - download and load the pretrained weights (and tokenizer) from the Hub,
   - encode a prompt with the chat template,
   - stream generated tokens to stdout.
4. Toggle `USE_INSTRUCT_MODEL` at the top of the notebook to switch between the base and instruction-tuned checkpoint.

```python
# excerpt — generation loop (KV-cache notebook)
for token in generate_text_basic_stream(
    model=model,
    token_ids=input_token_ids_tensor,
    max_new_tokens=500,
    eos_token_id=tokenizer.encode('<end_of_turn>')[-1],
):
    print(tokenizer.decode(token.squeeze(0).tolist()), end='', flush=True)
```

## Notes & limitations

- Generation is **greedy** (`argmax`) only — no sampling, temperature, or top-k/top-p decoding.
- Batch size 1 is the tested path; larger batches aren't exercised in either notebook.
- The KV cache is unbounded for full-attention layers and capped at `sliding_window` tokens for sliding-attention layers, matching Gemma 3's actual attention pattern — long generations will still grow the full-attention cache over time.
- This is an educational/reference implementation meant to make the architecture legible, not a production inference engine.

## Acknowledgements

Architecture and weights follow [Google's Gemma 3](https://huggingface.co/collections/google/gemma-3-release) release. This repo reimplements the model independently in plain PyTorch for learning and experimentation purposes.
