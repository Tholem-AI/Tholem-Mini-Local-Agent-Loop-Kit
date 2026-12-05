# `llama.cpp` `--jinja` Tool Calls & On-Device Phone Hosting Notes

This note captures the practical engineering lessons that made a **0.52 GB 2-bit model** (`Ternary-Bonsai-2-2B-PQ2_0.gguf`) call local SQLite tools cleanly on both a laptop and an offline Android phone.

---

## 0. Quick Primer: Inference Engines, `llama.cpp`, and the Knobs Below

- **What is an inference engine?** A model file (`.gguf`) is just frozen numbers on disk — it can't run by itself. An **inference engine** is the local program that loads those weights into memory, feeds your prompt through them, and streams generated tokens back.
- **What is `llama.cpp`?** The lightweight, open-source C++ inference engine that **runs almost everywhere** — Windows, macOS (Apple Silicon & Intel), Linux, Raspberry Pi, Android, and iOS — on plain CPUs or GPUs (Vulkan, Metal, CUDA). Its `llama-server` binary exposes a standard OpenAI-compatible HTTP endpoint on `127.0.0.1` so your app talks to a local model the exact same way it talks to a cloud API.
- **What do the sampling & server knobs mean?**
  - **`--jinja`:** Uses the model's built-in chat template to format messages/tools and parse `<tool_call>` blocks back into structured OpenAI JSON.
  - **`temperature`:** Controls randomness (`0.0` = strictly pick the highest-probability next token, great for reliable tool calls; `0.7` = natural conversational variety).
  - **`presence_penalty`:** Mildly penalizes tokens that already appeared in the conversation so the model stays fresh instead of repeating itself.
  - **`dry_multiplier` (DRY = *Don't Repeat Yourself*):** Penalizes repeating whole multi-word phrases — great for stopping small models from looping, as long as you turn it off during tool routing!
  - **Context window (`-c`) & KV cache:** The conversation memory limit (in tokens) plus `llama-server`'s cached attention state for tokens it already processed so follow-up turns stay fast.

---

## 1. How `llama-server --jinja` Turns Model Tokens Into OpenAI `tool_calls`

When you start `llama-server` with `--jinja`, the server renders the model's built-in Jinja chat template (from GGUF metadata) and injects your OpenAI `tools` JSON array into the system header (for Qwen/Bonsai-style templates, inside a `# Tools` block showing `<tool_call>` tags).

When the model decides to invoke a tool, `llama-server` parses those `<tool_call>` tags server-side and returns standard OpenAI JSON:

```json
{
  "finish_reason": "tool_calls",
  "message": {
    "role": "assistant",
    "content": "",
    "tool_calls": [
      {
        "id": "call_1",
        "type": "function",
        "function": {
          "name": "search_past_sessions",
          "arguments": "{\"query\": \"sourdough pie\", \"limit\": 2}"
        }
      }
    ]
  }
}
```

For full server details, supported templates, and grammar flags, see upstream llama.cpp's official guide:
- [Upstream `llama.cpp/docs/function-calling.md`](https://github.com/ggml-org/llama.cpp/blob/master/docs/function-calling.md)
- [Prism fork `PrismML-Eng/llama.cpp/docs/function-calling.md`](https://github.com/PrismML-Eng/llama.cpp/blob/prism/docs/function-calling.md)

---

## 2. Six Small-Model Gotchas That Make or Break Tool Reliability

### Gotcha A — Explicitly Zero DRY & `presence_penalty` on Step 1 (Don't Just Omit Them!)
This was our biggest surprise on Qwen/Bonsai models:
- The Jinja `# Tools` system header literally contains `<tool_call>\n<function=...>` syntax examples inside your prompt.
- If `dry_multiplier` (e.g. `0.8`) or `presence_penalty` (e.g. `1.0–1.1`) is active on **Step 1**, the sampler sees `<tool_call>` already sitting inside the prompt window and **penalizes the model for emitting `<tool_call>`**!
- **Crucial detail:** Do **not** merely omit `presence_penalty` from the JSON body — if `llama-server` was launched with `--presence-penalty 1.0` on its CLI (common in Qwen/Bonsai recipes and on phones), omitting the field silently inherits `1.0`!
- **Fix:** Explicitly send `"presence_penalty": 0.0`, `"dry_multiplier": 0.0`, and deterministic `"temperature": 0.0` strictly on Step-1 tool-routing turns (`tools` non-empty and `tool_choice != "none"`). Restore full DRY (`0.8`), `presence_penalty` (`1.1`), and prose temperature (`0.7`) on **Step 2** (`tool_choice: "none"`).

### Gotcha B — Keep `tools` Identical + `tool_choice: "none"` on Step 2 (and Avoid `"required"` With Thinking OFF)
- On Step 2 (after your code runs SQLite and appends the `role: "tool"` message), do **not** strip the `tools` parameter from the JSON body! Stripping `tools` changes the rendered `# Tools` system prompt header, **invalidating `llama-server`'s KV cache** and forcing full re-prefill from token 0.
- Instead, send the **exact same `tools` array** with `"tool_choice": "none"`. The KV prefix stays 100% byte-identical (instant Step-2 time-to-first-token) AND the model cannot loop on another tool call.
- **Avoid `tool_choice: "required"` on small Qwen/Bonsai models with `enable_thinking: false`:** In `llama.cpp`, the grammar for `"required"` allows arbitrary prose *before* `<tool_call>` while blocking `<|im_end|>`. If a 2B model starts writing prose first, it can ramble all the way to `max_tokens` (`finish_reason: "length"`). Pure `tool_choice: "auto"` + explicit Step-1 zero penalties + `temperature: 0.0` avoids runaway loops cleanly.

### Gotcha C — Keep KV Cache at Default `f16` (Avoid `-ctk q4_0` on Tiny Models)
- Aggressively quantizing the KV cache (`--cache-type-k q4_0 --cache-type-v q4_0`) saves a few megabytes of RAM on a 2B model, but noticeably degrades attention precision over structured JSON tool schemas and argument quoting.
- On a 2B model at `-c 4096`, default `f16` KV cache is tiny (tens of megabytes) and keeps JSON tool arguments rock-solid.

### Gotcha D — Discard Any Step-1 Pre-Tool Filler Chatter
- In non-thinking mode (`"chat_template_kwargs": {"enable_thinking": false}`), small 2B models occasionally emit a brief sentence like *"Let me check your notes..."* right before `<tool_call>`.
- When appending the Step-1 assistant message into Step-2 history (and in your UI), clear Step-1 spoken text (`"content": ""`) while keeping `tool_calls` intact so the user sees one clean, grounded final response.

### Gotcha E — Keep Dates Out of the 1-Line Archive Meter
- When we included `(latest 2026-11-30)` inside our 1-line Archive Meter, `Bonsai 2 2B` periodically latched onto the date and hallucinated *"I recall your session from November 30th..."* instead of calling the search tool (even on brand-new unrelated topics!).
- State only the count and that the archive is **not loaded yet** (`Archive: 5 saved past sessions on device (not loaded — call search_past_sessions...)`). Zero stray dates = zero date hallucinations.

### Gotcha F — Guard Lazy `query: "recent"` Calls + Apply a `0.40×` Dominance Cutoff
- Even with a good tool schema, a 0.5 GB 2B model occasionally passes `{"query": "recent"}` when the user asks *"check my prior notes about the sourdough voice memo"*. Without a guard, `"recent"` blindly returns the newest rows from unrelated threads (e.g. a work session!).
- **Two-layer defense in `agent_loop.py`:** (1) If the model passes a recency-only query while the user's message contains real topic keywords, automatically narrow SQLite search to the user's topic tokens (`fallback_topic_context`); (2) drop any secondary hit scoring below `0.40×` of the top hit's lexical score (`RELATIVE_DOMINANCE_RATIO = 0.40`). Result: `0%` cross-thread contamination even under casual paraphrasing.

---

## 3. High-Level Architecture Notes: Running `llama-server` on an Android Phone

Curious how this exact HTTP loop runs **100% offline inside an Android app** (with Airplane Mode ON)? You do not even need a complex custom FFI binding on day one:

1. **Loopback Server Architecture (`127.0.0.1`):**  
   Package an `arm64-v8a` `llama-server` binary (built with Vulkan or CPU backend) alongside its shared `lib*.so` libraries inside your Android app's native library directory (`jniLibs/arm64-v8a/`). Android's package installer only extracts files matching `lib*.so`, so the executable is named e.g. `libllama-server.so` and launched as a child `ProcessBuilder` process bound strictly to `127.0.0.1:<port>` (never `0.0.0.0`).
2. **External App-Private Model Storage:**  
   Never bundle multi-hundred-megabyte GGUFs inside the APK. Store GGUFs in app-private storage (or download on first run) and pass `-m <path>` at startup.
3. **One Shared Client Contract Across Desktop & Phone:**  
   Because both your desktop dev machine and the Android child process speak the **exact same OpenAI `/v1/chat/completions` + `/health` HTTP API**, your entire tool harness, SQLite search layer, and prompt assembly code stay 100% identical across Windows, macOS, Linux, and Android!
4. **Phone-Friendly `llama-server` Defaults (`4096` Context):**  
   Use `-np 1` (single slot so RAM stays predictable), `-c 4096` (plenty for focused multi-turn chats), `-fa on` (Flash Attention), `--no-mmap` on Android if you see slow page-fault stalls, and `--jinja` for structured tool calls.
5. **Lifecycle Discipline:**  
   Wait for `GET /health` → `200 {"status":"ok"}` before enabling input, send a tiny warmup completion once on boot so GPU shaders compile before the user types, and cleanly terminate the child process when switching models or shutting down.
