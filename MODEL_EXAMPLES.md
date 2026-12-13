# Local AI Models on Example Hardware — 2026-12-13

Every context below is the largest that keeps the whole model on the GPU, calculated from published data:

- **Weights:** exact GGUF file sizes on Hugging Face. Untied input embeddings stay in system RAM, as llama.cpp does.
- **KV cache:** each model's published `config.json`, counting full-attention layers × KV heads × head size × 2 bytes per token (f16).
- **Fixed costs:**
  - Sliding-window cache: `window × 4 slots + 512` cells, per llama.cpp `llama-kv-cache-iswa.cpp`.
  - Linear-attention / Mamba state: × 4 slots.
  - Vision projector, when the repo ships one. The app loads it with the model.
  - 512 × vocabulary × 4 bytes logits buffer.
- **Headroom:** about 1 GiB assumed in use by Windows and apps, plus the 1 GiB llama serve keeps free.

On NVIDIA, chat and `genie` coding agents both get this full context: llama serve fits the model's own context to free GPU memory, and the app adds no limit of its own. `genie` warns below 32K and refuses below 16K. A context set in Models > Profile overrides the fit. The Models tab rates each quant the same way. Snapdragon X+ (GenieX) chats start at 8K.

## Conversation / Search / Research / Thinking

| Hardware           | #1                          | #2                          | #3                          |
|--------------------|-----------------------------|-----------------------------|-----------------------------|
| 4GB (GTX 1650 SUPER) | LFM3-1.7B Q4_K_M (50K)    | MiniCPM5-2B Q4_K_M (9K)     | LFM2.5-2.6B Q4_K_M (7K)     |
| 6GB (RTX 2060)     | Qwen3.5-2B Q8_0 (69K)       | Nemotron 3 Nano 4B Q4_K_M (56K) | LFM3-1.7B Q8_0 (153K)   |
| 8GB (RTX 4060)     | Qwen3.5-4B Q5_K_M (52K)     | Nemotron 3 Nano 4B Q8_0 (110K) | Granite 4.2 3B Q6_K (39K) |
| 12GB (RTX 3060)    | Qwen3.5-9B Q5_K_M (92K)     | Gemma 4 12B QAT Q4_0 (82K)  | Ministral 3 8B Q4_K_M (32K) |
| 16GB (RTX 4060 Ti 16GB) | Gemma 4 12B Q6_K (165K) | Qwen3.5-9B Q8_0 (140K)     | Ministral 3 8B Q6_K (50K)   |
| 24GB (RTX 3090/4090) | Gemma 4 12B Q8_0 (256K)   | Qwen3.5-9B Q8_0 (256K)      | Ministral 3 8B Q8_0 (97K)   |
| Snapdragon X+      | Qwen3.5-4B Q4_0             | LFM3-1.7B Q4_0              | Ministral 3 3B Q4_0         |

## Coding / Instruction Following / Agent Execution (`genie`)

| Hardware           | #1                          | #2                          | #3                          |
|--------------------|-----------------------------|-----------------------------|-----------------------------|
| 4GB (GTX 1650 SUPER) | LFM3-1.7B Q4_K_M (50K)    | —                           | —                           |
| 6GB (RTX 2060)     | Qwen3.5-2B Q8_0 (69K)       | MiniCPM5-2B Q4_K_M (56K)    | LFM3-1.7B Q8_0 (153K)       |
| 8GB (RTX 4060)     | Qwen3.5-4B Q4_K_M (64K)     | Nemotron 3 Nano 4B Q8_0 (110K) | MiniCPM5-2B Q8_0 (82K)   |
| 12GB (RTX 3060)    | Qwen3.5-9B Q6_K (69K)       | Nemotron 3 Nano 4B Q8_0 (350K) | MiniCPM5-15B-A2.5B Q4_K_M (47K) |
| 16GB (RTX 4060 Ti 16GB) | Qwen3.5-9B Q8_0 (140K) | MiniCPM5-15B-A2.5B Q4_K_M (188K) | Granite 4.2 8B Q4_K_M (57K) |
| 24GB (RTX 3090/4090) | Qwen3.5-9B Q8_0 (256K)    | MiniCPM5-15B-A2.5B Q8_0 (249K) | Granite 4.2 8B Q8_0 (85K) |
| Snapdragon X+      | Qwen3.5-4B Q4_0             | LFM3-1.7B Q4_0              | LFM2.5-2.6B QAD Q4_0        |

## Vision / OCR / Documents / GUI (projector included)

| Hardware           | #1                          | #2                          | #3                          |
|--------------------|-----------------------------|-----------------------------|-----------------------------|
| 4GB (GTX 1650 SUPER) | LFM3-VL-2B Q4_K_M (35K)   | —                           | —                           |
| 6GB (RTX 2060)     | LFM3-VL-2B Q8_0 (125K)      | Qwen3.5-2B Q8_0 (69K)       | Ministral 3 3B Q4_K_M (8K)  |
| 8GB (RTX 4060)     | Qwen3.5-4B Q5_K_M (52K)     | LFM3-VL-2B Q8_0 (125K)      | Ministral 3 3B Q4_K_M (28K) |
| 12GB (RTX 3060)    | Qwen3.5-9B Q5_K_M (92K)     | Gemma 4 12B QAT Q4_0 (82K)  | Ministral 3 8B Q4_K_M (32K) |
| 16GB (RTX 4060 Ti 16GB) | Gemma 4 12B Q6_K (165K) | Qwen3.5-9B Q8_0 (140K)     | Ministral 3 8B Q6_K (50K)   |
| 24GB (RTX 3090/4090) | Gemma 4 12B Q8_0 (256K)   | Qwen3.5-9B Q8_0 (256K)      | Ministral 3 8B Q8_0 (97K)   |
| Snapdragon X+      | LFM3-VL-2B Q4_0             | Qwen3.5-4B Q4_0             | Qwen3.5-2B Q4_0             |

Snapdragon X+ rows are carried over; they have not been re-measured.

## Fit reference (full context on the GPU)

Size is the GGUF plus the vision projector, in GiB. KV is the cache added per token of context. "spills" means part of the model moves to system RAM even at 4K context (much slower).

| Model / quant | Size GiB | KV KiB/token | 4GB | 6GB | 8GB | 12GB | 16GB | 24GB |
|---|---|---|---|---|---|---|---|---|
| LFM3-1.7B Q4_K_M | 1.0 | 12 | 50K | 208K | 256K | 256K | 256K | 256K |
| LFM3-1.7B Q8_0 | 1.7 | 12 | spills | 153K | 256K | 256K | 256K | 256K |
| LFM3-VL-2B Q4_K_M | 1.0 + 0.2 | 12 | 35K | 125K | 125K | 125K | 125K | 125K |
| LFM3-VL-2B Q8_0 | 1.7 + 0.2 | 12 | spills | 125K | 125K | 125K | 125K | 125K |
| LFM2.5-2.6B Q4_K_M | 1.6 | 16 | 7K | 127K | 128K | 128K | 128K | 128K |
| LFM2.5-2.6B Q8_0 | 2.7 | 16 | spills | 60K | 128K | 128K | 128K | 128K |
| Qwen3.5-2B Q4_K_M | 1.2 + 0.6 | 12 | spills | 123K | 256K | 256K | 256K | 256K |
| Qwen3.5-2B Q6_K | 1.5 + 0.6 | 12 | spills | 101K | 256K | 256K | 256K | 256K |
| Qwen3.5-2B Q8_0 | 1.9 + 0.6 | 12 | spills | 69K | 227K | 256K | 256K | 256K |
| Qwen3.5-4B Q4_K_M | 2.6 + 0.6 | 32 | spills | spills | 64K | 188K | 256K | 256K |
| Qwen3.5-4B Q5_K_M | 2.9 + 0.6 | 32 | spills | spills | 52K | 177K | 256K | 256K |
| Qwen3.5-4B Q6_K | 3.3 + 0.6 | 32 | spills | spills | 41K | 165K | 256K | 256K |
| Qwen3.5-4B Q8_0 | 4.2 + 0.6 | 32 | spills | spills | 14K | 138K | 256K | 256K |
| Qwen3.5-9B Q4_K_M | 5.3 + 0.9 | 32 | spills | spills | spills | 115K | 239K | 256K |
| Qwen3.5-9B Q5_K_M | 6.1 + 0.9 | 32 | spills | spills | spills | 92K | 216K | 256K |
| Qwen3.5-9B Q6_K | 6.9 + 0.9 | 32 | spills | spills | spills | 69K | 193K | 256K |
| Qwen3.5-9B Q8_0 | 8.9 + 0.9 | 32 | spills | spills | spills | 16K | 140K | 256K |
| Ministral 3 3B Q4_K_M | 2.0 + 0.8 | 104 | spills | 8K | 28K | 67K | 106K | 184K |
| Ministral 3 3B Q5_K_M | 2.3 + 0.8 | 104 | spills | 5K | 25K | 64K | 103K | 181K |
| Ministral 3 3B Q6_K | 2.6 + 0.8 | 104 | spills | spills | 22K | 61K | 100K | 178K |
| Ministral 3 3B Q8_0 | 3.4 + 0.8 | 104 | spills | spills | 14K | 53K | 92K | 170K |
| Ministral 3 8B Q4_K_M | 4.8 + 0.8 | 136 | spills | spills | spills | 32K | 62K | 122K |
| Ministral 3 8B Q5_K_M | 5.6 + 0.8 | 136 | spills | spills | spills | 26K | 56K | 116K |
| Ministral 3 8B Q6_K | 6.5 + 0.8 | 136 | spills | spills | spills | 20K | 50K | 110K |
| Ministral 3 8B Q8_0 | 8.4 + 0.8 | 136 | spills | spills | spills | 7K | 37K | 97K |
| MiniCPM5-2B Q4_K_M | 1.5 | 42 | 9K | 56K | 104K | 128K | 128K | 128K |
| MiniCPM5-2B Q8_0 | 2.5 | 42 | spills | 34K | 82K | 128K | 128K | 128K |
| MiniCPM5-15B-A2.5B Q4_K_M | 8.5 | 28 | spills | spills | spills | 47K | 188K | 471K |
| MiniCPM5-15B-A2.5B Q8_0 | 14.9 | 28 | spills | spills | spills | spills | spills | 249K |
| Granite 4.2 3B Q4_K_M | 2.1 | 80 | spills | 22K | 47K | 98K | 128K | 128K |
| Granite 4.2 3B Q5_K_M | 2.4 | 80 | spills | 18K | 43K | 94K | 128K | 128K |
| Granite 4.2 3B Q6_K | 2.8 | 80 | spills | 14K | 39K | 90K | 128K | 128K |
| Granite 4.2 3B Q8_0 | 3.6 | 80 | spills | 4K | 29K | 80K | 128K | 128K |
| Granite 4.2 8B Q4_K_M | 5.0 | 160 | spills | spills | 6K | 31K | 57K | 108K |
| Granite 4.2 8B Q5_K_M | 5.8 | 160 | spills | spills | spills | 26K | 52K | 102K |
| Granite 4.2 8B Q6_K | 6.7 | 160 | spills | spills | spills | 21K | 46K | 97K |
| Granite 4.2 8B Q8_0 | 8.7 | 160 | spills | spills | spills | 9K | 34K | 85K |
| Gemma 4 12B QAT Q4_0 | 6.5 + 0.2 | 16 | spills | spills | spills | 82K | 256K | 256K |
| Gemma 4 12B Q4_K_M | 6.6 + 0.2 | 16 | spills | spills | spills | 73K | 256K | 256K |
| Gemma 4 12B Q5_K_M | 7.8 + 0.2 | 16 | spills | spills | spills | spills | 242K | 256K |
| Gemma 4 12B Q6_K | 9.1 + 0.2 | 16 | spills | spills | spills | spills | 165K | 256K |
| Gemma 4 12B Q8_0 | 11.8 + 0.2 | 16 | spills | spills | spills | spills | spills | 256K |
| Nemotron 3 Nano 4B Q4_K_M | 2.7 | 16 | spills | 56K | 177K | 418K | 658K | 1024K |
| Nemotron 3 Nano 4B Q6_K | 3.8 | 16 | spills | spills | 118K | 359K | 600K | 1024K |
| Nemotron 3 Nano 4B Q8_0 | 3.9 | 16 | spills | spills | 110K | 350K | 591K | 1024K |

Reading the table:

- Each extra 1 GiB used by other apps costs 1,048,576 ÷ (KV KiB/token) tokens: 32K for Qwen3.5-4B (32 KiB), 6.5K for Granite 4.2 8B (160 KiB).
- KV cache type `q8_0` (Models > Profile) roughly halves KV KiB/token, so close to twice the context fits.
- Gemma 4's sliding-window cache is a fixed ~1.5 GiB, so it either fits with a lot of context or spills.

## Preferred Hugging Face Repositories

- LiquidAI/LFM3-1.7B-GGUF
- LiquidAI/LFM3-VL-2B-GGUF
- LiquidAI/LFM2.5-2.6B-GGUF
- unsloth/Qwen3.5-2B-GGUF
- unsloth/Qwen3.5-4B-GGUF
- unsloth/Qwen3.5-9B-GGUF
- turintech/Qwen3.5-2B-Artemis-GGUF
- turintech/Qwen3.5-4B-Artemis-GGUF
- unsloth/Ministral-3-3B-Reasoning-2512-GGUF
- unsloth/Ministral-3-8B-Reasoning-2512-GGUF
- unsloth/NVIDIA-Nemotron-3-Nano-4B-GGUF
- openbmb/MiniCPM5-2B-GGUF
- openbmb/MiniCPM5-15B-A2.5B-GGUF
- ibm-granite/granite-4.2-3b-GGUF
- ibm-granite/granite-4.2-8b-GGUF
- google/gemma-4-12B-it-qat-q4_0-gguf
- unsloth/gemma-4-12b-it-GGUF

## Runtimes

- NVIDIA: llama.cpp `llama serve` / CUDA. It places GPU layers and fits the context itself (`--fit`, 1 GiB kept free, 4 slots sharing one KV cache).
- Snapdragon X+: GenieX (llama_cpp runtime via ggml-hexagon; QAIRT runtime for AI Hub bins)
- Snapdragon GGUF preferred quant: Q4_0
- Ministral: Reasoning variants (256K context)

## Notes

- Hybrid models (`Qwen3.5`: 1 in 4 layers full attention; `Nemotron-H`: 4 of 42; `LFM3`/`LFM2.5`: mostly convolution; `Gemma 4`: 8 of 48, one 512-dim KV head) need 12–32 KiB per token. Dense models (`Granite 4.2`, `Ministral 3`) need 80–160 KiB, so their context shrinks fast.
- 4GB cards: Windows and llama serve's margin leave about 2 GiB. Qwen3.5 (248K-token vocabulary, 0.5 GiB logits buffer, 0.6 GiB projector) does not fit; LFM3 is the practical choice.
- `Qwen3.5`, `Ministral 3` and `Gemma 4` repos ship a vision projector; the app loads it with the model, so its size is counted even for text use.
- `LFM3-VL-2B`: vision, OCR, video, and GUI analysis only; not for multi-turn chat, coding, or complex reasoning.
- `LFM3-1.7B`: text-only; fast tool calling, structured output, and instruction following; not recommended by Liquid AI for agentic coding or complex multi-step reasoning.
- `LFM3-1.7B` and `MiniCPM5-15B-A2.5B` quality rankings are provisional pending independent benchmarks and local testing.
- `Granite 4.2 3B`: no agentic-RL stage; `8B` has SWE/terminal/search RL.
- `MiniCPM5`: `--min-p 0.0`; `--repeat-penalty 1.05` if repetition persists. `MiniCPM5-2B` official GGUFs are Q4_K_M, Q8_0, F16 only (no Q4_0).
- Stock quantizations are the default; Artemis is an optional alternative with no statistically established advantage. Both Artemis repos ship `mmproj` BF16/F16.
- Rankings assume one active model per GPU.
- Qualcomm AI Hub QAIRT bundles: not functional on Snapdragon X Plus (X1P64100) with GenieX v0.12.1 / NPU driver 30.0.225.10000; use GGUF Q4_0 via llama_cpp (HTP0).
- Snapdragon X+: test `--compute npu` vs. `--compute hybrid` for hybrid linear-attention models (`Qwen3.5`, `LFM3`, `LFM2.5`); `Qwen3.5-9B Q4_0` is a stretch test candidate. NPU and multimodal compatibility remain unverified on the X Plus.

## Sources

- Model layouts: `config.json` in Qwen/Qwen3.5-2B, -4B, -9B; LiquidAI/LFM3-1.7B, LFM3-VL-2B, LFM2.5-2.6B; mistralai/Ministral-3-3B/8B-Reasoning-2512; openbmb/MiniCPM5-2B, MiniCPM5-15B-A2.5B; ibm-granite/granite-4.2-3b, -8b; google/gemma-4-12b-it; nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16.
- File sizes and GGUF context lengths: Hugging Face model API for each repo listed above.
- Sliding-window cache size: llama.cpp `src/llama-kv-cache-iswa.cpp`.
- Fit margin: llama.cpp `--fit-target` default (1024 MiB).
