# Real-World Adaptation Examples & 4-Step Transition Guide

The sample database in `seed_db.py` uses a lighthearted personal saga and a founder work saga so you can test cross-thread isolation in 30 seconds. Under the hood, however, this **two-table + one-tool pattern** (`reference_items` + `past_sessions`) transfers directly to practical personal and business software where **privacy, offline operation, or `$0` per-turn cost** matters.

---

## 5 Concrete Workloads Using This Exact 2-Table Split

| # | Workload | `reference_items` (Known Active Context → Direct SQLite, `0` Tool Calls) | `past_sessions` (Episodic History → 1 Tool Call on Demand) | Why Local Matters |
|---|----------|--------------------------------------------------------------------------|-------------------------------------------------------------|-------------------|
| **1** | **Offline Field Service / Equipment Repair** | Active machine model specs, torque limits, wiring pinouts, and safety warnings for the unit scanned on-site | Prior repair logs, recurring fault codes, and technician handoff notes for that exact serial number or site | Zero cellular signal in basements, plants, mines, and rooftops; instant lookup on a tablet or phone. |
| **2** | **Private Local Journal / 1-on-1 Manager Prep** | Today's direct report profile, active quarterly goals, or journal prompt card currently open | Past 1-on-1 check-ins, coaching commitments, or private personal reflections from weeks/months ago | Deeply personal career or life notes never leave your laptop or touch a third-party cloud log. |
| **3** | **Sensitive Intake / Compliance Sidekick (Clinic, Legal, HR)** | Active policy rubric, intake checklist, or jurisdiction-specific rules for the current form | Prior local case summaries or intake follow-ups stored strictly on owned office hardware | Air-gapped confidentiality; avoids pasting PII or privileged summaries into external SaaS endpoints. |
| **4** | **On-Call Incident / Support Runbook** | Active microservice runbook, alert thresholds, and rollback commands for the firing alert | Past incident postmortems and root-cause summaries matching the symptom or error signature | Works even when corporate VPN/cloud providers are degraded; deterministic SQLite match beats noisy chat search. |
| **5** | **Local Game NPC / Tabletop GM Companion** | Current tavern/room lore, item stats, or NPC faction sheet currently in play | Campaign log summaries of what the players promised or broke five sessions ago | `$0` marginal API cost per player turn and zero rate limits during a 4-hour game night. |

---

## 4-Step Transition Recipe: Adapt This Kit to Your Own Data

You only need to touch **four small places** to turn this demo into your own prototype:

### Step 1 — Map Your Data Into `schemas.sql` (or Point at Your Existing SQLite DB)
- Put **always-known current context** (the machine, customer, service, or screen currently open) in `reference_items` (or query your existing table directly in `fetch_reference_item()`). Keep each injected summary under **~350–400 characters** so a 2B model stays razor-focused.
- Put **searchable history** (past logs, notes, incidents, sessions) in `past_sessions` with a concise `title`, `question`/`summary`, and `outcome` (`<= 360` chars).

### Step 2 — Rename & Tighten `tool_definition.json`
- Rename `search_past_sessions` to match your domain (e.g. `search_repair_logs`, `search_postmortems`, `search_campaign_notes`).
- Keep the parameter schema tiny: **1 required `query` string + 1 optional `limit` integer (`1..3`)**. Every extra optional parameter hurts 2B tool accuracy!
- Make the `description` crystal clear about **when to call** and **when NOT to call** the tool.

### Step 3 — Tune Domain Filler Words & Keep the `0.40` Dominance Cutoff
- In `agent_loop.py`, update `FILLER_WORDS` with generic words that appear across every record in your domain (e.g. `"ticket"`, `"error"`, `"machine"`, `"meeting"`, `"update"`).
- Keep `RELATIVE_DOMINANCE_RATIO = 0.40` in `search_past_sessions()`. Dropping weak secondary matches below 40% of the top hit's lexical score is the single simplest defense against unrelated records bleeding into a small model's context window.

### Step 4 — Swap the 4-Line `SYSTEM_PROMPT` Persona
- Edit `SYSTEM_PROMPT` in `agent_loop.py` to define your assistant's voice, response length (e.g., 2–4 sentences or bullet checklist), and tool trigger rule.
- Re-run your own 3-case check (Topic A → only A, Topic B → only B, General question → `0` tool calls) whenever you tweak the prompt!

---

## Choosing a Model Size: When Is `2B` (`0.5 GB`) Enough?

| Model (`PrismML-Eng` / Bonsai family) | File Size | Best Fit |
|---------------------------------------|-----------|----------|
| **`Ternary-Bonsai-2-2B-PQ2_0.gguf`** | `~0.52 GB` | Phones, thin laptops, CPU-only boxes; fast single-tool routing + concise 2–4 sentence answers grounded in clean SQLite snippets. |
| **`Ternary-Bonsai-2-4B-PQ2_0.gguf`** | `~1.15 GB` | Mid/high-end phones & laptops when you want slightly richer nuance while keeping fast decode speed. |
| **`Ternary-Bonsai-2-9B-PQ2_0.gguf`** | `~2.42 GB` | Flagship phones (12–16 GB RAM) or desktops; noticeably stronger reasoning and prose quality across longer multi-turn threads. |
| **`Bonsai-27B-Q1_0.gguf`** | `~3.80 GB` | Workstations/GPUs (e.g. 8–24 GB VRAM) when you want maximum prose depth, complex synthesis, or longer thinking budgets. |

**Scaling context size (`-c`):** This kit starts at `-c 4096` (~3,000 words of working memory) so it runs comfortably on almost any laptop or phone. Raising `-c` (e.g. `8192` or `16384`) or stepping up to a larger self-hosted model unlocks longer documents, bigger chat histories, and deeper synthesis — at the straightforward tradeoff of higher RAM/VRAM usage and slower prefill on modest hardware.

**Rule of thumb:** Before jumping to a larger model or bigger context window, tighten your SQLite snippets (`<= 260` chars per hit, `<= 820` chars total) and keep your tool count to **1**. Clean retrieval beats brute-force parameter count almost every time.
