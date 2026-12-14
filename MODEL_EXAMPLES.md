# Which Model Should I Use?

1. Find your graphics card's memory: Task Manager > Performance > GPU > **Dedicated GPU memory**.
2. Find that row in the table for what you want to do.
3. Download that model and size from the **Models** tab.

The size (Q4_K_M, Q6_K, Q8_0) is how detailed the model is ("UD-" is an Unsloth Dynamic version that gives important layers extra precision). A higher number means better answers but a bigger download.

## Everyday chat, web search and research

| Graphics memory | Best | Also good |
|---|---|---|
| 4 GB | LFM3 1.7B · Q4_K_M | — |
| 6 GB | Qwen3.5 2B · Q8_0 | LFM3 1.7B · Q8_0 |
| 8 GB | Qwen3.5 4B · Q6_K | Qwen3.5 4B · Q4_K_M |
| 12 GB | Qwen3.5 9B · Q5_K_M | Gemma 4 12B QAT · Q4_0 |
| 16 GB | Qwen3.5 9B · Q8_0 | Gemma 4 12B · Q6_K |
| 24 GB | Qwen3.8 27B · UD-Q4_K_M | Gemma 4 26B-A4B · UD-Q4_K_M (faster) |
| Snapdragon X | Gemma 4 E4B QAT · Q4_0 | Qwen3.5 4B · Q4_0 |

## Coding agents (`genie`)

| Graphics memory | Best | Also good |
|---|---|---|
| 4–6 GB | Too small for coding agents | — |
| 8 GB | Qwen3.5 4B · Q6_K | Qwen3.5 4B · Q4_K_M |
| 12 GB | Qwen3.5 9B · Q5_K_M | Gemma 4 12B QAT · Q4_0 |
| 16 GB | Qwen3.5 9B · Q8_0 | Gemma 4 12B · Q6_K |
| 24 GB | Qwen3.8 27B · UD-Q4_K_M | Gemma 4 26B-A4B · UD-Q4_K_M (faster) |
| Snapdragon X | Qwen3.5 4B · Q4_0 | — |

## Pictures, scanned pages and screenshots

| Graphics memory | Best | Also good |
|---|---|---|
| 4 GB | LFM3-VL 2B · Q4_K_M | — |
| 6 GB | LFM3-VL 2B · Q8_0 | Qwen3.5 2B · Q8_0 |
| 8 GB | Qwen3.5 4B · Q6_K | LFM3-VL 2B · Q8_0 |
| 12 GB | Qwen3.5 9B · Q5_K_M | Gemma 4 12B QAT · Q4_0 |
| 16 GB | Qwen3.5 9B · Q8_0 | Gemma 4 12B · Q6_K |
| 24 GB | Qwen3.8 27B · UD-Q4_K_M | Gemma 4 26B-A4B · UD-Q4_K_M |
| Snapdragon X | Gemma 4 E4B QAT · Q4_0 | Qwen3.5 4B · Q4_0 |

LFM3 1.7B can't read pictures. LFM3-VL 2B is for pictures only, not long chats.

## Want a stronger model?

With 32 GB of computer memory (RAM), a model bigger than your graphics card can still run. It's slower, but gives better answers.

| Graphics memory | Try |
|---|---|
| 8–12 GB | Gemma 4 26B-A4B · UD-Q4_K_M |
| 16–24 GB | Qwen3.6 35B-A3B · UD-Q4_K_M |

After downloading it, open **Models > Profile** for that model and set **Context** to 32768 for chat (or pass `--context 32768` when starting `genie`). Without this, the model can only remember a short conversation.

## Tips

- **Thinking:** turn it on for hard questions, off for quick answers. Thinking is slower.
- **Models tab:** before you download, it shows whether a model fits your PC and how much it can remember.
- **Avoid:** Qualcomm AI Hub models (they don't run on NVIDIA and are unreliable on Snapdragon), and models bigger than your graphics card unless you follow the steps above.

## Where to download

Search for these names in the Models tab:

- LiquidAI/LFM3-1.7B-GGUF
- LiquidAI/LFM3-VL-2B-GGUF
- unsloth/Qwen3.5-2B-GGUF, unsloth/Qwen3.5-4B-GGUF, unsloth/Qwen3.5-9B-GGUF
- google/gemma-4-E4B-it-qat-q4_0-gguf
- google/gemma-4-12B-it-qat-q4_0-gguf, unsloth/gemma-4-12b-it-GGUF
- unsloth/gemma-4-26B-A4B-it-GGUF
- unsloth/Qwen3.8-27B-GGUF
- unsloth/Qwen3.6-35B-A3B-GGUF
