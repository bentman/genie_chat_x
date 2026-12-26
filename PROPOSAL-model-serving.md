# Proposal: bigger models, faster replies, more runtime features

Date: 2026-12-25. Status: Phases 0 to 6 are built; the rest is proposal.

**Basis:** port what `..\jarvisv7` already does, then add what it does not.

## Aim

- **Show and explain, never hide or block.** The app says how a model will run; the user decides.
- **Auto can always be changed**, and the app shows what it picked.
- **Use `llama serve` options.** No engine of our own.

## 1. What to port from JARVISv7

Paths are under `jarvisv7\backend\app`. It uses `huggingface_hub` and `httpx`; here those calls become `urllib`, so no new dependency.

| JARVISv7 | What it does | Goes to |
|---|---|---|
| `models/gguf.py` | Stdlib GGUF header reader: architecture, layers, experts, base model, built-in drafter layers; reads a remote file's first 256 KiB | `read_gguf_metadata` (built-in drafter layers and size label added) |
| `models/drafters.py` | Drafter methods, sources, ranking, automatic choice, `spec-*` options | new `backend/app/api/drafters.py` |
| `models/library.py` | Tells drafters from chat models by name, architecture and size | `is_draft_gguf`, `llamacpp_store.py` |
| `services/model_hub.py` | Drafter list from `base_model:drafter:<model>` (skips superseded); recommended quant | `model_catalog.py` |
| `services/model_downloads.py` | Drafter download and delete | `model_jobs.py` |
| `hardware/llama_runtime.py` | Context fitting and memory use from `llama fit-params` | `llamacpp_adapter.py`, `model_catalog.py` |
| `services/local_llm_sidecar.py` | Launch through a preset file; split launch; drafter memory | `llamacpp_adapter.py` |
| `services/local_llm_startup.py` | Retry without the drafter if it fails | `llamacpp_adapter.py` |
| `config/models/llm_serving.yaml` | Checked drafters for Qwen3-4B, Qwen3-8B, Qwen3.5-4B, Qwen3.5-9B | a JSON file here |

## 2. Estimate and selection (as JARVISv7 does it)

| Step | Rule |
|---|---|
| Before download | The app's own estimate (model, context memory, working space). JARVISv7's rule, `size x 1.05 + 1.5 GiB`, ignores context and pads, so it was not ported |
| Recommended quant (built) | As JARVISv7: largest that fits on the GPU with 2 GiB for conversation, skipping F16 and Q1 to Q3; else Q4_K_M, UD-Q4_K_XL, Q4_K_S, Q4_0 (Q4_0 first on NPU) |
| Downloaded model (built) | `llama fit-params --fit-print on` measures memory at 4K and 32K context, which replaces the estimate for that file |
| Margins | llama's own 1 GiB free; no extra padding |
| Too big for the GPU (built) | Mixture-of-experts only: `moe-cache-fit`, with `gpu-layers`, `batch-size` and `ubatch-size` left to llama. Skipped if the user set GPU layers |

## 3. Launch

JARVISv7 starts `llama serve --host --port --models-preset <file.ini> --models-max 1 --offline`, one section per model holding its options. This keeps the server a process the app owns, without the shared background service.

**Built that way.** The app's section has a fixed name, `genie-chat-x`: llama rewrites a section named after a model (`UD-Q4_K_S` becomes `Q4_K_S`) and refuses the model's name as an alias. `/health` answers before the model loads, so readiness comes from `/v1/models`. A preset value ends at ` #` or ` ;`.

## 4. Drafters

- **Methods, tried in this order** (tokens guessed at once): LiLiCorr 7, DFlash2 7, DSpark 7, DFlash 15, MTP 2.
- **Sources, in order:** the model's own repo, the checked list, built into the model, declared by its publisher, made for the base model. Only the first three are picked automatically.
- **Memory:** file size plus 1 GiB (256 MiB for MTP). `fit-params` cannot measure a drafter, so this is set aside before fitting.
- **Options:** `spec-type`, `spec-draft-n-max`, `spec-draft-model`, `spec-draft-ngl all`.
- **In the app:** Auto / Off / each one found, with size and download button, then tokens per second and share of drafted tokens accepted after each reply.

## 5. Where this app differs

Decided by this app's rule of no caps: port JARVISv7's code, not these limits.

| JARVISv7 | Here |
|---|---|
| Caps context for a model too big for the GPU: 32K dense, 131K MoE | **No cap.** Auto is llama's own choice; a visible "conversation length" control shows what a longer one costs |
| Drops the drafter when model and drafter do not both fit on the GPU with 8K context | **Keeps it.** Say it may be slower; the user turns it off |
| No drafter with an MoE model that does not fit | `-cmoe --moe-cache-mib N` with the drafter; `N=4000` loaded here with Qwen3.6-35B-A3B. `--moe-cache-fit` is silently ignored with a drafter |
| `cache-ram 0`, one request at a time | Keep llama's prompt cache and parallel slots |

With a drafter and no context set, llama fell to 4,096 here. `--fit-ctx` sets a minimum, not a maximum, and prevents that.

## 6. Added here, beyond JARVISv7

- **Server options:** controls for GPU layers, parallel replies, cache size, CPU share, idle sleep; an "extra options" box (the app keeps host, port and model; warn on `--tools`, `--agent`, MCP); server log view.
- **Prompt cache on disk** (`--cache-disk`, experimental), **several GPUs**, **`--rpc`** to a second PC with a data warning (not tried).
- **Later:** audio input, "ask my documents" (embeddings, reranking), MCP, LoRA.
- **GenieX:** compute choice, load options, per-request drafting (`spec_type`, `spec_draft_model`, `spec_n_max`; the app downloads the drafter first). Built in Phase 6.

## 7. Build order

| Phase | Work | Done when (extend existing tests) |
|---|---|---|
| 0 | Launch without the shared service | **Done** (`serve-child`) |
| 1 | Port drafter detection into the existing header reader; stop listing drafters as chat models | **Done** |
| 2 | Port estimate, fit and recommendation | **Done** (recommendation as JARVISv7; app's estimate kept, llama's measurement for downloaded models) |
| 3 | Preset launch, split launch | **Done**. Retry without drafter moved to 4: the app cannot add a drafter yet |
| 4 | Drafter search, download, picker, retry without drafter | **Done**, except tokens per second and accepted share after each reply |
| 5 | Profile settings and extra options | **Done** |
| 6 | GenieX options and drafting | **Done** |

Phases 3, 5 and 6 touch chat launch or request code.

## Measured after Phase 3

Qwen3.6-35B-A3B UD-Q4_K_S, RTX 3060 12 GB, one short reply each:

| Launch | Context | Tokens per second |
|---|---|---|
| Before | 4,096 | 45 |
| With `moe-cache-fit`, Auto | 262,144 | 60 |
| With `moe-cache-fit`, profile set to 32K | 32,768 | 75 |

## Measured after Phase 4

RTX 3060 12 GB, one 400-token reply each. Speed in tokens per second, context in brackets.

| Model and drafter | Code: with / without | Prose: with / without | Context: with / without |
|---|---|---|---|
| gemma-4-12b Q4_K_M, its own MTP (automatic) | 79 / 38 | 60 / 39 | 51K / 100K |
| Qwen3.5-9B Q5_K_M, checked DFlash (automatic) | 159 / 50 | 75 / 50 | 38K / 99K |
| Qwen3.6-35B-A3B UD-Q4_K_S, DFlash2 (chosen by hand) | 77 / 52 | 51 / 59 | 108K / 262K |

## Checked after Phase 5

Qwen3.5-9B on the RTX 3060.

- Replies at once = 2: two slots, each with the full 41,472-token context (the app sets `kv-unified`).
- Unload when idle = 5 s: the model went to sleep and the next message woke it.
- llama accepts calls from any web page by default. The app now starts it with `--cors-origins localhost`; a foreign page gets 403.
- An unknown option or a bad value stops the load with llama's own one-line reason.
- `--tools` asks for confirmation when saved and adds a note when the model loads.

## Checked after Phase 6

Snapdragon X, 16 GB, GenieX 0.14.0. The options were read from `geniex serve --help` and the server's own API description.

**Built**
- Profile: **Run on** (Auto, NPU, GPU, CPU, Mixed) and **NPU power**, sent with each request. Auto sends nothing.
- Drafter picker for GGUF models. Files go to the same cache folder as with llama.cpp, and GenieX is given the path. The app downloads them itself, so llama.cpp is not needed. **Auto uses no drafter on GenieX**, because the one measured was slower on the NPU and GPU.
- **Repeat text from the chat** (`ngram-simple`): drafting with no download. Offered on GenieX, never automatic.
- **Extra GenieX options** under Hardware & setup, such as `--load-mode mmap`. Used the next time GenieX starts.

**GenieX behaviour the app handles**
- It refuses pictures while drafting, so those messages go without it, with a note.
- It answers 500 when a drafter does not suit the model. The app retries without the drafter, with a note.
- Qualcomm AI Hub models run on the NPU only and cannot draft.

**Measured**, one short reply each, tokens per second:

| Qwen3-4B Q4_K_M | Speed |
|---|---|
| NPU / CPU / GPU / Mixed, writing code | 19 / 29 / 18 / 17 |
| NPU, small code edit: without / with Repeat text | 19 / 27 |
| Repeating three lines: NPU without / CPU with Repeat text | 19 / 54 |

With the checked DFlash2 drafter (552 MB, downloaded by the app), without / with it:

| Qwen3-4B Q4_K_M | Code | Prose |
|---|---|---|
| NPU | 19 / 12 | 19 / 5 |
| CPU | 27 / 54 | 27 / 15 |
| GPU | 17 / 2 | 17 / 2 |

The first GPU load took 43 seconds. Changing Run on, power or drafter reloads the model.

**Not offered**
- Layer count (`ngl`): 10 layers on the NPU gave unreadable text.
- A drafter built into the model: GenieX's API asks for a separate drafter file, and no such model was here to try.

**Known gap:** a wrong value in the extra options (`--load-mode banana`) is only refused when a model loads, with GenieX's own unclear message.

## Compared with Magnitude

Read from its installed engine and data, 0.3.52. Same order: the model's own drafter, a checked one, one built in; a drafter the user enters is never automatic. Choices are recommended, none, or a named one. Differences: it leaves the automatic drafter off when the model only fits the computer without it (not copied; did not arise above), and it deletes its own drafters that no model uses (here the user deletes them). Its checked list also pairs Qwen3.6-35B-A3B with `magnitudedev/Qwen3.6-35B-A3B-DFlash-GGUF` (not added).

## Not tested

Nothing was run from JARVISv7; this comes from reading it. Also untested: disk streaming, `--rpc`, other drafters and other models on GenieX.
