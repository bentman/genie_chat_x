# Which Model Should I Use?

1. Find your graphics card's memory: **Task Manager → Performance → GPU → Dedicated GPU memory** (on Snapdragon X, check your system **Memory** instead).
2. Find that row in the table for what you want to do.
3. Search or filter by family in **Models → Explore**—check **Memory Estimate** (for chat) and **Coding Fit** (for `genie`) before downloading.

Quantization tags (`Q4_0`, `Q4_K_M`, `Q6_K`, `Q8_0`) control compression (`UD-` = Unsloth Dynamic, which keeps sensitive attention/tool-call layers at higher precision):
- **NVIDIA GPU:** `Q4_K_M` / `UD-Q4_K_M` (or Google's `qat-q4_0`) is the best balance of speed, tool-calling accuracy, and context room.
- **Snapdragon X (NPU):** **`Q4_0`** is the Hexagon NPU sweet spot—especially QAT (`qat-q4_0`) GGUFs.

---

## Everyday chat, web search and research

| Hardware / VRAM | Best | Also good |
|---|---|---|
| 4 GB VRAM | LFM3 1.7B · Q4_K_M | — |
| 6 GB VRAM | Qwen3.5 2B · Q8_0 | LFM3 1.7B · Q8_0 |
| 8 GB VRAM | Qwen3.5 4B · Q6_K | Qwen3.5 4B · Q4_K_M |
| 12 GB VRAM | Qwen3.5 9B · Q5_K_M | Gemma 4 12B QAT · Q4_0 |
| 16 GB VRAM | Qwen3.5 9B · Q8_0 | Gemma 4 12B · Q6_K |
| 24 GB VRAM | Qwen3.8 27B · UD-Q4_K_M | Gemma 4 26B-A4B · UD-Q4_K_M (faster) |
| Snapdragon X (16 GB+ RAM) | Granite 4.2 3B · Q4_0 | Ministral 3 3B · Q4_0 |
| Snapdragon X (32 GB+ RAM) | Gemma 4 12B QAT · Q4_0 | Qwen3.5 9B · Q4_0 |

---

## Coding agents (`genie`)

Coding agents (`agy`, `claude`, `codex`, `copilot`) need **32K–100K+ tokens** for instructions, tool schemas, and file reads. **Hybrid / sliding-window architectures** (Gemma 4, Qwen 3.5) use 4–5× less context memory per token than older dense-attention models (e.g. 14B full-attention GGUFs), so they stay fast on the GPU instead of spilling to RAM or hitting compaction walls.

| Hardware / VRAM | Best | Also good |
|---|---|---|
| 4–6 GB VRAM | Too small for coding agents | — |
| 8 GB VRAM | Qwen3.5 4B · Q6_K | Qwen3.5 4B · Q4_K_M |
| 12 GB VRAM | Gemma 4 12B QAT · Q4_0 | Qwen3.5 9B · Q5_K_M / Gemma 4 12B · UD-Q4_K_M |
| 16 GB VRAM | Qwen3.5 9B · Q8_0 | Gemma 4 12B · Q6_K |
| 24 GB VRAM | Gemma 4 26B-A4B · UD-Q4_K_M (fast MoE) | Qwen3.8 27B · UD-Q4_K_M |
| Snapdragon X (16 GB+ RAM) | Granite 4.2 3B · Q4_0 | Ministral 3 3B · Q4_0 |
| Snapdragon X (32 GB+ RAM) | Gemma 4 12B QAT · Q4_0 | Qwen3.5 9B · Q4_0 |

---

## Pictures, scanned pages and screenshots

| Hardware / VRAM | Best | Also good |
|---|---|---|
| 4 GB VRAM | LFM3-VL 2B · Q4_K_M | — |
| 6 GB VRAM | LFM3-VL 2B · Q8_0 | Qwen3.5 2B · Q8_0 |
| 8 GB VRAM | Qwen3.5 4B · Q6_K | LFM3-VL 2B · Q8_0 |
| 12 GB VRAM | Qwen3.5 9B · Q5_K_M | Gemma 4 12B QAT · Q4_0 |
| 16 GB VRAM | Qwen3.5 9B · Q8_0 | Gemma 4 12B · Q6_K |
| 24 GB VRAM | Qwen3.8 27B · UD-Q4_K_M | Gemma 4 26B-A4B · UD-Q4_K_M |
| Snapdragon X | Ministral 3 3B · Q4_0 | Qwen3.5 4B · Q4_0 |

LFM3 1.7B is text-only. LFM3-VL 2B is best for short image tasks, not long multi-turn chats.

---

## Want a stronger model?

MoE models larger than your GPU can still run (slower, since experts stay in system RAM with a GPU expert cache; more system RAM helps):

| Graphics memory | Try |
|---|---|
| 8–12 GB VRAM | Gemma 4 26B-A4B · UD-Q4_K_M |
| 16–24 GB VRAM | Qwen3.6 35B-A3B · UD-Q4_K_M |

On **llama.cpp**, **Model split (MoE)** defaults to **Automatic**—putting experts in RAM with a GPU expert cache (sized from remaining VRAM when paired with a drafter). For **chat**, select the model in **Models → Your models** to override **Model split (MoE)**, tune **Expert cache on GPU (MiB)** / **Expert layers in RAM** under **Advanced — Server settings**, or set **Context** to `32768` (or enable `Q8_0` KV cache + Flash Attention to fit more context in VRAM). For **`genie`**, context is auto-fitted—pass `--context 32768` if you want to override it.

---

## Tips

- **Thinking:** Turn it on for hard reasoning, off for quick answers or tight agent contexts.
- **Coding Fit badge:** In **Models → Explore**, look for green (**Good (32K+ on GPU)**) before downloading a model for `genie`.
- **Avoid:** Qualcomm AI Hub models (don't run on NVIDIA, fixed at 4,096 tokens, and unreliable on Snapdragon) and dense 14B+ full-attention models on 8–12 GB GPUs for coding agents.

---

## Where to download

Search for these exact names (or pick their family chip) in **Models → Explore**:

- `LiquidAI/LFM3-1.7B-GGUF`
- `LiquidAI/LFM3-VL-2B-GGUF`
- `ibm-granite/granite-4.2-3b-GGUF`
- `mistralai/Ministral-3-3B-Instruct-2512-GGUF`
- `unsloth/Qwen3.5-2B-GGUF`, `unsloth/Qwen3.5-4B-GGUF`, `unsloth/Qwen3.5-9B-GGUF`
- `google/gemma-4-E4B-it-qat-q4_0-gguf`
- `google/gemma-4-12B-it-qat-q4_0-gguf`, `unsloth/gemma-4-12b-it-GGUF`
- `unsloth/gemma-4-26B-A4B-it-GGUF`
- `unsloth/Qwen3.8-27B-GGUF`
- `unsloth/Qwen3.6-35B-A3B-GGUF`
