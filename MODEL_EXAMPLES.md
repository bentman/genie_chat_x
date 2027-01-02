# Which Model Should I Use?

Choose a task and find your PC. In **Task Manager → Performance**, use **Dedicated GPU memory** for NVIDIA and **Memory** for Snapdragon X.

These are models worth trying based on community reports and published examples. **Top pick** means the first one we'd try for that task. The hardware tiers and download tags are starting points. Reports come from different apps and PCs.

In **Models → Explore**, search for the model name and match the tag after it. Each link opens the exact Hugging Face repository. Check the memory estimate before downloading, especially if you want long chats.

## Everyday chat, web search and research

For **web search**, start with LFM2.5 on a small PC or Mistral Small on a larger one. For **summarizing articles or polishing a draft**, try Gemma 3. If you need current information, turn on **Web search** and check the sources in the reply.

| Your PC | Top pick | Good alternative |
|---|---|---|
| NVIDIA 4 GB | [LFM2.5 2.6B][lfm2.5-2.6b] · Q4_K_M | [LFM2.5 1.2B Instruct][lfm2.5-1.2b-instruct] · Q4_K_M |
| NVIDIA 6 GB | [Qwen3 4B Instruct 2507][qwen3-4b-instruct-2507] · Q4_K_M | [LFM2.5 2.6B][lfm2.5-2.6b] · Q4_K_M |
| NVIDIA 8 GB | [Ministral 3 8B Instruct][ministral-3-8b-instruct-2512] · Q4_K_M | [Gemma 3 4B IT][gemma-3-4b-it] · Q4_K_M |
| NVIDIA 12 GB | [Gemma 3 12B IT][gemma-3-12b-it] · Q4_K_M | [Ministral 3 8B Instruct][ministral-3-8b-instruct-2512] · Q4_K_M |
| NVIDIA 16 GB | [Ministral 3 14B Instruct][ministral-3-14b-instruct-2512] · Q4_K_M | [Gemma 3 12B IT][gemma-3-12b-it] · Q6_K |
| NVIDIA 24 GB | [Mistral Small 3.2 24B][mistral-small-3.2-24b-instruct-2506] · Q4_K_M | [Qwen3.6 35B-A3B][qwen3.6-35b-a3b] · UD-Q4_K_M ¹ |
| Snapdragon X · 16 GB RAM | [LFM2.5 2.6B][lfm2.5-2.6b] · Q4_0 | [Qwen3 4B Instruct 2507][qwen3-4b-instruct-2507] · Q4_0 |
| Snapdragon X · 32+ GB RAM | [Ministral 3 14B Instruct][ministral-3-14b-instruct-2512] · Q4_K_M | [Gemma 3 12B IT][gemma-3-12b-it] · Q4_0 |

**What people tried** — [LFM2.5 in a local search app](https://www.reddit.com/r/LocalLLaMA/comments/1vo4oxw) · [When small models call tools](https://www.reddit.com/r/LocalLLaMA/comments/1r4ie8z) · [Ministral tool use](https://www.reddit.com/r/LocalLLaMA/comments/1ppstef/) · [Everyday writing and research](https://www.reddit.com/r/LocalLLaMA/comments/1p8asbs) · [Mistral Small for fact-checking](https://www.reddit.com/r/LocalLLaMA/comments/1mxmyhx)

¹ For an experimental smaller download, Unsloth [demonstrated multi-site research in Studio](https://www.reddit.com/r/unsloth/comments/1sndis4/) with a **2-bit** Qwen3.6 35B. Look under **Show all quants**. The table uses a larger 4-bit version.

## Coding agents (`genie`)

For a **single fix or test**, try Jan-Code. For **edits across files**, look at Ornith or Devstral. Check **Coding Fit** for at least **32K** of context. If the model needs system RAM, expect slower replies.

| Your PC | Top pick | Good alternative |
|---|---|---|
| NVIDIA 4 GB | [Jan-Code 4B][jan-code-4b] · Q4_K_M | [Qwen3 4B Instruct 2507][qwen3-4b-instruct-2507] · Q4_K_M |
| NVIDIA 6 GB | [Jan-Code 4B][jan-code-4b] · Q4_K_M | [Qwen3 4B Instruct 2507][qwen3-4b-instruct-2507] · Q4_K_M |
| NVIDIA 8 GB | [Jan-Code 4B][jan-code-4b] · Q6_K | [OmniCoder 9B][omnicoder-9b] · Q4_K_M |
| NVIDIA 12 GB | [Ornith 1.0 9B][ornith-1.0-9b] · Q4_K_M | [OmniCoder 9B][omnicoder-9b] · Q4_K_M |
| NVIDIA 16 GB | [OmniCoder 9B][omnicoder-9b] · Q6_K | [Devstral Small 2 24B][devstral-small-2-24b-instruct-2512] · Q4_K_M |
| NVIDIA 24 GB | [Devstral Small 2 24B][devstral-small-2-24b-instruct-2512] · Q4_K_M | [Qwen3-Coder 30B-A3B][qwen3-coder-30b-a3b-instruct] · Q4_K_M |
| Snapdragon X · 16 GB RAM | [Jan-Code 4B][jan-code-4b] · Q4_0 | [Qwen3 4B Instruct 2507][qwen3-4b-instruct-2507] · Q4_0 |
| Snapdragon X · 32+ GB RAM | [Ornith 1.0 9B][ornith-1.0-9b] · Q4_K_M | [OmniCoder 9B][omnicoder-9b] · Q4_K_M |

- **4–6 GB** — Experimental for agents. [Small coding models](https://www.reddit.com/r/LocalLLaMA/comments/1oh8jt8/) can help with explanations, but a [4 GB user struggled with file edits](https://www.reddit.com/r/LocalLLaMA/comments/1r8aiok/). If 32K won't fit, try a short code snippet in chat. [Jan's own examples](https://huggingface.co/janhq/Jan-code-4b-gguf) focus on small, clearly defined tasks.
- **12–16 GB** — A [3060 owner](https://www.reddit.com/r/LocalLLM/comments/1uwbi7y/) reported success with Ornith in both OpenCode and Copilot. The [16 GB Devstral report](https://www.reddit.com/r/LocalLLaMA/comments/1q7zywf/) used 24K, so allow for system RAM at 32K.
- **24 GB** — For another approach, try [GLM-4.7 Flash][glm-4.7-flash] · Q4_K_M. [Unsloth's Claude Code and Codex guide](https://unsloth.ai/docs/basics) uses it for a multi-step coding task.

**More field reports** — [OmniCoder in OpenCode](https://www.reddit.com/r/LocalLLaMA/comments/1rsa8wd) · [Qwen3-Coder tool calls](https://www.reddit.com/r/LocalLLaMA/comments/1mje5o0) · [Unsloth Studio demo with Qwen3.6 27B](https://www.reddit.com/r/unsloth/comments/1stng93/2bit_qwen3627b_gguf_made_26_tool_calls_on_12gb_ram/)

## Pictures, scanned pages and screenshots

For **screenshots, charts or questions about a picture**, try Qwen3-VL. For **copying text from a scan**, [GLM-OCR][glm-ocr] · Q8_0 is a specialist worth trying even on a larger PC. Look for **Vision** in Explore and include the matching vision projector.

| Your PC | Top pick | Good alternative |
|---|---|---|
| NVIDIA 4 GB | [Qwen3-VL 2B Instruct][qwen3-vl-2b-instruct] · Q4_K_M | [GLM-OCR][glm-ocr] · Q8_0 |
| NVIDIA 6 GB | [Qwen3-VL 4B Instruct][qwen3-vl-4b-instruct] · Q4_K_M | [Qwen3-VL 2B Instruct][qwen3-vl-2b-instruct] · Q6_K |
| NVIDIA 8 GB | [Qwen3-VL 4B Instruct][qwen3-vl-4b-instruct] · Q8_0 | [Gemma 3 4B IT][gemma-3-4b-it] · Q4_K_M |
| NVIDIA 12 GB | [Qwen3-VL 8B Instruct][qwen3-vl-8b-instruct] · Q4_K_M | [Gemma 3 12B IT][gemma-3-12b-it] · Q4_K_M |
| NVIDIA 16 GB | [Qwen3-VL 8B Instruct][qwen3-vl-8b-instruct] · Q6_K | [Gemma 3 12B IT][gemma-3-12b-it] · Q6_K |
| NVIDIA 24 GB | [Qwen3-VL 30B-A3B][qwen3-vl-30b-a3b-instruct] · Q4_K_M | [Qwen3-VL 8B Instruct][qwen3-vl-8b-instruct] · Q8_0 |
| Snapdragon X · 16 GB RAM | [Qwen3-VL 4B Instruct][qwen3-vl-4b-instruct] · Q4_K_M | [Qwen3-VL 2B Instruct][qwen3-vl-2b-instruct] · Q4_0 |
| Snapdragon X · 32+ GB RAM | [Qwen3-VL 8B Instruct][qwen3-vl-8b-instruct] · Q4_0 | [Gemma 3 12B IT][gemma-3-12b-it] · Q4_0 |

Try one page at a time. Ask “Copy the text in reading order and mark anything you can't read as [unclear].” Check names, dates and amounts against the original.

**What people tried** — [Scanned reports](https://www.reddit.com/r/LocalLLM/comments/1wcnx46/800_pages_of_scanned_reports_will_a_local_llm_do/) · [Screenshot summaries](https://www.reddit.com/r/LocalLLaMA/comments/1qj9v8z) · [Charts and text extraction](https://www.reddit.com/r/LocalLLaMA/comments/1o9xf4q) · [Locating objects in images](https://www.reddit.com/r/LocalLLaMA/comments/1omr9rc/qwen3_vl_30b_a3b_is_pure_love/) · [Receipts and forms](https://www.reddit.com/r/LocalLLaMA/comments/1l33bph)

## If the model is slow or won't fit

- Try a smaller model or change from `Q6_K` to `Q4_K_M` to leave more memory for conversation.
- For a large mixture-of-experts model, leave **Model split (MoE)** on **Automatic** in llama.cpp so it can use system RAM.
- On Snapdragon X, check the estimate for the selected server. If GenieX doesn't support a model or its image input, try **Adreno GPU** with llama.cpp.

[lfm2.5-2.6b]: https://huggingface.co/LiquidAI/LFM2.5-2.6B-GGUF
[lfm2.5-1.2b-instruct]: https://huggingface.co/LiquidAI/LFM2.5-1.2B-Instruct-GGUF
[qwen3-4b-instruct-2507]: https://huggingface.co/unsloth/Qwen3-4B-Instruct-2507-GGUF
[ministral-3-8b-instruct-2512]: https://huggingface.co/mistralai/Ministral-3-8B-Instruct-2512-GGUF
[gemma-3-4b-it]: https://huggingface.co/unsloth/gemma-3-4b-it-GGUF
[gemma-3-12b-it]: https://huggingface.co/unsloth/gemma-3-12b-it-GGUF
[ministral-3-14b-instruct-2512]: https://huggingface.co/mistralai/Ministral-3-14B-Instruct-2512-GGUF
[mistral-small-3.2-24b-instruct-2506]: https://huggingface.co/unsloth/Mistral-Small-3.2-24B-Instruct-2506-GGUF
[qwen3.6-35b-a3b]: https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF
[jan-code-4b]: https://huggingface.co/janhq/Jan-code-4b-gguf
[omnicoder-9b]: https://huggingface.co/Tesslate/OmniCoder-9B-GGUF
[ornith-1.0-9b]: https://huggingface.co/ornith-ai/Ornith-1.0-9B-GGUF
[devstral-small-2-24b-instruct-2512]: https://huggingface.co/unsloth/Devstral-Small-2-24B-Instruct-2512-GGUF
[qwen3-coder-30b-a3b-instruct]: https://huggingface.co/unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF
[glm-4.7-flash]: https://huggingface.co/unsloth/GLM-4.7-Flash-GGUF
[glm-ocr]: https://huggingface.co/ggml-org/GLM-OCR-GGUF
[qwen3-vl-2b-instruct]: https://huggingface.co/unsloth/Qwen3-VL-2B-Instruct-GGUF
[qwen3-vl-4b-instruct]: https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct-GGUF
[qwen3-vl-8b-instruct]: https://huggingface.co/unsloth/Qwen3-VL-8B-Instruct-GGUF
[qwen3-vl-30b-a3b-instruct]: https://huggingface.co/unsloth/Qwen3-VL-30B-A3B-Instruct-GGUF
