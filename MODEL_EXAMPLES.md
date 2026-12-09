# Local AI Models on Example Hardware — 2026-12-08

## Conversation / Search / Research / Thinking

| Hardware           | #1                      | #2                        | #3                       |
|--------------------|-------------------------|---------------------------|--------------------------|
| GTX 1650 SUPER 4GB | Qwen3.5-4B Q4_K_M       | Ministral 3 3B Q4_K_M     | LFM3-1.7B Q8_0           |
| RTX 2060 SC 6GB    | Qwen3.5-4B Q6_K         | Ministral 3 3B Q8_0       | LFM3-1.7B Q8_0           |
| RTX 3060 V2 12GB   | Qwen3.5-9B Q6_K         | Ministral 3 8B Q6_K       | Gemma 4 12B QAT Q4_0     |
| Snapdragon X+      | Qwen3.5-4B Q4_0         | LFM3-1.7B Q4_0            | Ministral 3 3B Q4_0      |

## Coding / Instruction Following / Agent Execution

| Hardware           | #1                      | #2                        | #3                        |
|--------------------|-------------------------|---------------------------|---------------------------|
| GTX 1650 SUPER 4GB | MiniCPM5-2B Q8_0        | LFM3-1.7B Q8_0            | Granite 4.2 3B Q5_K_M     |
| RTX 2060 SC 6GB    | MiniCPM5-2B Q8_0        | LFM3-1.7B Q8_0            | Granite 4.2 3B Q8_0       |
| RTX 3060 V2 12GB   | Granite 4.2 8B Q6_K     | Qwen3.5-9B Q6_K           | MiniCPM5-15B-A2.5B Q4_K_M |
| Snapdragon X+      | Qwen3.5-4B Q4_0         | LFM3-1.7B Q4_0            | LFM2.5-2.6B QAD Q4_0      |

## Vision / OCR / Documents / GUI

| Hardware           | #1                      | #2                        | #3                       |
|--------------------|-------------------------|---------------------------|--------------------------|
| GTX 1650 SUPER 4GB | LFM3-VL-2B Q8_0         | Qwen3.5-2B Q5_K_M         | Ministral 3 3B Q4_K_M    |
| RTX 2060 SC 6GB    | Qwen3.5-4B Q5_K_M       | LFM3-VL-2B Q8_0           | Ministral 3 3B Q6_K      |
| RTX 3060 V2 12GB   | Qwen3.5-9B Q6_K         | Gemma 4 12B QAT Q4_0      | Ministral 3 8B Q6_K      |
| Snapdragon X+      | LFM3-VL-2B Q4_0         | Qwen3.5-4B Q4_0           | Qwen3.5-2B Q4_0          |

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
- openbmb/MiniCPM5-2B-GGUF
- openbmb/MiniCPM5-15B-A2.5B-GGUF
- ibm-granite/granite-4.2-3b-GGUF
- ibm-granite/granite-4.2-8b-GGUF
- google/gemma-4-12B-it-qat-q4_0-gguf

## Runtimes

- NVIDIA: llama.cpp / CUDA
- Snapdragon X+: GenieX (llama_cpp runtime via ggml-hexagon; QAIRT runtime for AI Hub bins)
- Snapdragon GGUF preferred quant: Q4_0
- Ministral: Reasoning variants (128K context)

## Notes

- Qualcomm AI Hub QAIRT bundles: not functional on Snapdragon X Plus (X1P64100)
  with GenieX v0.12.1 / NPU driver 30.0.225.10000; use GGUF Q4_0 via llama_cpp (HTP0).
- Rankings assume one active model per GPU.
- Stock quantizations are the default; Artemis is an optional alternative with no statistically established advantage.
- Artemis 4B ships mmproj-BF16/F16; Artemis 2B mmproj availability unconfirmed.
- Vision slots use stock GGUF + `mmproj`; on RTX 2060 6GB, `Qwen3.5-4B Q5_K_M` leaves VRAM headroom for `mmproj` + image tokens.
- `LFM3-VL-2B`: vision, OCR, video, and GUI analysis only; not for multi-turn chat, coding, or complex reasoning.
- `LFM3-1.7B`: text-only; fast tool calling, structured output, and instruction following; not recommended by Liquid AI for agentic coding or complex multi-step reasoning.
- `LFM3-1.7B` and `MiniCPM5-15B-A2.5B` rankings are provisional pending independent benchmarks and local testing.
- `Granite 4.2 3B`: no agentic-RL stage; `8B` has SWE/terminal/search RL.
- `MiniCPM5`: `--min-p 0.0`; `--repeat-penalty 1.05` if repetition persists. `MiniCPM5-2B` official GGUFs are Q4_K_M, Q8_0, F16 only (no Q4_0).
- Tight VRAM (`Qwen3.5-4B Q4_K_M` and `MiniCPM5-2B Q8_0` on 4GB; `MiniCPM5-15B-A2.5B Q4_K_M` on 12GB): cap context, enable KV cache quantization (`-ctk q8_0 -ctv q8_0`), or drop weight quant one step.
- Snapdragon X+: test `--compute npu` vs. `--compute hybrid` for hybrid linear-attention models (`Qwen3.5`, `LFM3`, `LFM2.5`); `Qwen3.5-9B Q4_0` is a stretch test candidate. NPU and multimodal compatibility remain unverified on the X Plus.
