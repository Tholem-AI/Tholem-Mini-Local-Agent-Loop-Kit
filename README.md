# Local Agent Loop Kit (`Ternary-Bonsai-2-2B` + SQLite + Python Stdlib)

A tiny, zero-framework, zero-`pip` educational kit showing how a **0.5 GB 2-bit local model** (`Ternary-Bonsai-2-2B-PQ2_0.gguf`) can perform reliable, zero-cross-contamination local tool calls over SQLite in under 5 minutes.

**No LangChain. No vector database. No cloud API key. Zero `pip install`s.** Just Python 3's standard library, SQLite, and `PrismML-Eng/llama.cpp`.

---

## Runs on (Almost!) Any Hardware — Minimum Specs

We intentionally chose **`Ternary-Bonsai-2-2B-PQ2_0.gguf` (`~517 MB`)** so you don't need an expensive AI workstation to try this pattern — it runs on almost any computer made in the last decade, plus modern phones:

- **Disk space:** `~600 MB` free (`~517 MB` model + `~30–80 MB` for `llama-server`)
- **Memory (RAM):** `~1.5 GB` free RAM (runs comfortably on an `8 GB` laptop, a mini-PC, or a modern smartphone)
- **Processor / GPU:** **Any 64-bit CPU works** (Windows x64/ARM64, macOS Apple Silicon or Intel, Linux x64/ARM64). A GPU (Vulkan, Metal, or CUDA) is **optional** — GPU replies finish in `< 1s`, while CPU-only (`-ngl 0`) still finishes in `~2–3s` per turn.
- **Python:** Python `3.10+` (`0` third-party packages required)

---

## Plain-English Primer (6 Terms You'll See Here)

New to running AI models locally? Here is every technical term used in this repo in one sentence each:

| Term | Plain-English Meaning |
|------|-----------------------|
| **Inference Engine** | The local runtime program that loads a model file into memory and generates text on your CPU or GPU — think of it like SQLite or Postgres, except it runs AI weights instead of SQL tables. |
| **`llama.cpp` / `llama-server`** | The open-source C++ inference engine that **runs almost everywhere** (Windows, macOS, Linux, Raspberry Pi, Android, iOS). Running `llama-server` gives your local machine a standard OpenAI-compatible HTTP API on `localhost` (`127.0.0.1`) with zero cloud traffic. |
| **GGUF & 2-Bit Quantization (`PQ2_0`)** | `GGUF` is the single-file format `llama.cpp` loads. Compression ("quantization") shrinks each model weight down to ~2 bits so a 2-billion-parameter model fits in `~517 MB` instead of `~4+ GB`. |
| **Jinja (`--jinja`)** | A prompt-formatting template built into `llama-server` that wraps your messages and tool definitions in the exact special tags the model was trained on, and parses the model's `<tool_call>` output back into standard JSON. |
| **Temperature (`0.0` vs `0.7`)** | Controls predictability vs. variety in word choice. `0.0` always picks the single most likely next token (best for deterministic tool-calling on Step 1); `0.7` produces natural, varied prose on Step 2. |
| **`presence_penalty` & `dry_multiplier` (DRY)** | Gentle anti-repetition brakes that discourage the model from reusing words (`presence_penalty`) or looping over phrases (`DRY` = *Don't Repeat Yourself*). Great for crisp replies — we explicitly set both to `0.0` on Step 1 so they don't penalize the `<tool_call>` tags! |
| **Context Window (`-c 4096`) & KV Cache** | The model's short-term working memory for the current chat (`4096` tokens ≈ 3,000 words). The **KV cache** is `llama-server`'s saved scratchpad of tokens it already read so follow-up turns stay fast instead of re-reading from scratch. |

---

## The Core Idea (Two Tables, One Tool)

Most developers overcomplicate small-model agents by giving them 12 tools and hoping a 2B model routes everything right. Flip the design instead:

1. **Known active state (`reference_items` table) → Direct SQLite lookup (`0` tool calls):**  
   If your app already knows what record, document, device, or item is on screen, read it from SQLite and inject a short snippet directly into the prompt. Never ask a 2B model to "call a tool" to fetch something your app already knows.
2. **Episodic memory (`past_sessions` table) → One tiny OpenAI tool (`search_past_sessions`):**  
   Tell the model how many saved sessions exist in one line (*the Archive Meter*). Only when the user asks about a past event or recurring thread does the model emit a single tool call, receive `< 820` chars of local SQLite matches, and answer cleanly with `tool_choice: "none"`.

---

## 3-Step Quickstart (Under 5 Minutes)

### Step 1 — Download Prism `llama-server` & `Ternary-Bonsai-2-2B-PQ2_0.gguf`

> **Important:** `Ternary-Bonsai-2-2B-PQ2_0.gguf` uses Prism's 2-bit ternary quantization (`PQ2_0`). Download **`PrismML-Eng/llama.cpp`** (release `prism-b10809` or newer — e.g. `prism-b12303-ba8becb` or latest). Older builds fail with `unsupported prism.hadamard.version: 2`.

- **Server binary:** Download the prebuilt archive for your OS from [PrismML-Eng/llama.cpp Releases](https://github.com/PrismML-Eng/llama.cpp/releases):
  - **Windows (CPU or Vulkan — zero CUDA setup):** `llama-prism-*-bin-win-vulkan-x64.zip` or `llama-prism-*-bin-win-cpu-x64.zip`
  - **macOS (Apple Silicon):** `llama-prism-*-bin-macos-arm64.tar.gz`
  - **Linux (Ubuntu x64 / Vulkan / ARM64):** `llama-prism-*-bin-ubuntu-x64.tar.gz` (or `-ubuntu-vulkan-x64.tar.gz`)
- **Model (`~517 MB`):** Download `Ternary-Bonsai-2-2B-PQ2_0.gguf` from [prism-ml/Ternary-Bonsai-2-2B-gguf](https://huggingface.co/prism-ml/Ternary-Bonsai-2-2B-gguf):
  ```text
  https://huggingface.co/prism-ml/Ternary-Bonsai-2-2B-gguf/resolve/main/Ternary-Bonsai-2-2B-PQ2_0.gguf
  ```

### Step 2 — Start `llama-server` on Localhost

Keep `--jinja` enabled (required for OpenAI-style `tools` parsing) and leave KV cache at default `f16` (do **not** pass `-ctk q4_0` on small tool-calling models).

**Windows (PowerShell):**
```powershell
.\llama-server.exe `
  -m .\Ternary-Bonsai-2-2B-PQ2_0.gguf `
  --alias Ternary-Bonsai-2-2B-PQ2_0.gguf `
  --host 127.0.0.1 --port 8081 `
  -ngl 99 -fa on -c 4096 -np 1 --jinja
```

**macOS / Linux:**
```bash
./llama-server \
  -m ./Ternary-Bonsai-2-2B-PQ2_0.gguf \
  --alias Ternary-Bonsai-2-2B-PQ2_0.gguf \
  --host 127.0.0.1 --port 8081 \
  -ngl 99 -fa on -c 4096 -np 1 --jinja
```

*(Running CPU-only without GPU offload? Swap `-ngl 99` to `-ngl 0` — 2B still runs comfortably on modern laptop CPUs.)*

### Step 3 — Seed SQLite & Run the Agent Loop

From inside this folder (`local-agent-loop-kit/`):

```bash
python seed_db.py
python agent_loop.py --check
```

Or try individual prompts interactively:

```bash
# 1. Personal comedy thread (triggers 1 tool call -> returns ONLY sourdough/pie sessions)
python agent_loop.py --ref dinner-protocol "I have dinner with my partner's dad tonight after the sourdough voice-memo and salty pie fiasco. What did my past notes say?"

# 2. Work cofounder thread (triggers 1 tool call -> returns ONLY agency/cofounder sessions)
python agent_loop.py --ref scope-guardrail "My cofounder wants to sign that custom enterprise consulting retainer before Friday's call. Based on my past agency sessions, what trap are we walking into?"

# 3. Unrelated question (0 tool calls -> answers directly on Step 1)
python agent_loop.py "What is the boiling point of water at sea level in Celsius?"
```

---

## "Did Everything Work?" Self-Check Checklist

Run `python agent_loop.py --check` (takes ~5–15 seconds depending on hardware) and confirm every box:

- [ ] **1/5** `GET http://127.0.0.1:8081/health` returns `{"status":"ok"}`
- [ ] **2/5** `demo.sqlite` exists and holds all `5` seeded `past_sessions`
- [ ] **3/5** Personal prompt emits `[TOOL CALL]` and cites **only** `Sourdough group-chat disaster` / `The salty apology pie` (`0` work or beehive hits)
- [ ] **4/5** Work prompt emits `[TOOL CALL]` and cites **only** `Leaving the agency to build solo` / `Cofounder enterprise contract split` (`0` sourdough or beehive hits)
- [ ] **5/5** Unrelated factual prompt answers directly with **`0` tool calls**

### Common Pitfalls (1-Line Fixes)

| Symptom | Fix |
|---------|-----|
| `unsupported prism.hadamard.version: 2` | Download a newer **`PrismML-Eng/llama.cpp`** release (`prism-b10809+`; stock upstream `llama.cpp` does not decode Prism `PQ2_0`). |
| Model outputs raw `<tool_call>` text instead of JSON `tool_calls` | Add `--jinja` to your `llama-server` command line. |
| Connection refused on `127.0.0.1:8081` | Check if another app is using port `8081`, or pass `--port 8082` to `llama-server` and `--url http://127.0.0.1:8082` to `agent_loop.py`. |
| `404` / model not found | Ensure `-m` points to your actual `Ternary-Bonsai-2-2B-PQ2_0.gguf` path and `--alias` matches `--model` (default `Ternary-Bonsai-2-2B-PQ2_0.gguf`). |

---

## What's Inside This Folder

| File | Purpose |
|------|---------|
| `schemas.sql` | Clean ~35-line SQLite schema separating `reference_items` (direct injection) from `past_sessions` (tool search) |
| `tool_definition.json` | Standalone OpenAI-compatible `search_past_sessions` JSON schema |
| `seed_db.py` | Stdlib Python script creating `demo.sqlite` with 3 reference cards + 5 story-driven sessions across 3 isolated threads |
| `agent_loop.py` | Commented stdlib Python loop (`urllib.request` + `sqlite3`) showing Step 1 → SQLite → Step 2 (`tool_choice: "none"`) + `--check` |
| `docs/llamacpp-tool-calls-and-phone-notes.md` | Six real `llama.cpp` `--jinja` gotchas (explicit Step-1 zero penalties, avoiding `tool_choice: "required"` loops, default `f16` KV, date-free Archive Meter, lazy `"recent"` guard) + high-level Android loopback notes |
| `docs/real-world-adaptation-examples.md` | 5 concrete business & personal workloads + a 4-step recipe for swapping in your own SQLite data |
| `LICENSE` | MIT License |

`seed_db.py` writes `demo.sqlite` in this folder. That database, `__pycache__`, downloaded `*.gguf` weights, and `llama-server` binaries stay local (see `.gitignore`).

---

## Where Can You Take This Pattern?

Swap the two SQLite tables and the system prompt, and this single-file Python stdlib loop fits real offline/private workloads — field-service equipment logs, private 1-on-1 manager prep, sensitive compliance/clinic intake notes, on-call postmortem runbooks, or `$0`-marginal-cost game NPC memory.

**Growing beyond `2B` / `4096` context:** Starting with a `0.5 GB` `2B` model at `-c 4096` proves how much you can do on everyday laptops and phones with tight SQLite retrieval. When your project outgrows short lookups, the exact same code scales right up — swapping to a **larger self-hosted model** (`4B`, `9B`, or `27B`) or **increasing the context window** (`-c 8192`, `16384`, etc.) unlocks richer reasoning, longer documents, and multi-session synthesis. Just keep the simple tradeoff in mind: bigger models and larger context windows ask for more RAM/VRAM and faster compute, so scale up only when your use case actually needs it.

Read **[`docs/real-world-adaptation-examples.md`](docs/real-world-adaptation-examples.md)** for the 5 concrete blueprints, a 4-step transition recipe, and a quick model-sizing guide, and **[`docs/llamacpp-tool-calls-and-phone-notes.md`](docs/llamacpp-tool-calls-and-phone-notes.md)** for the `llama.cpp` tool-calling gotchas we learned the hard way on a phone.

## License

MIT. Copyright (c) 2026 Tholem Labs LLC. See [LICENSE](LICENSE).
