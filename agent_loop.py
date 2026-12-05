#!/usr/bin/env python3
"""Minimal 1-tool local agent loop for Prism llama-server + Ternary-Bonsai-2-2B.

Zero third-party packages — Python 3 standard library only (`urllib.request`,
`sqlite3`, `json`, `re`, `math`, `argparse`).

Demonstrates the 3 core tricks that make a 0.5 GB 2-bit model reliable:
  1. Direct SQLite injection for known active context (`reference_items`) -> 0 tool calls.
  2. Single tiny tool (`search_past_sessions`) + 1-line Archive Meter for episodic memory.
  3. Step 1 explicitly sets `presence_penalty: 0.0`, `dry_multiplier: 0.0`, and
     `temperature: 0.0` so server CLI defaults never suppress `<tool_call>`; Step 2
     keeps the EXACT same `tools` list with `tool_choice: "none"` to preserve the KV
     cache and prevent infinite tool loops.

Usage:
    python seed_db.py
    python agent_loop.py --check
    python agent_loop.py "I have dinner with my partner's dad tonight after the sourdough fiasco."
    python agent_loop.py --ref scope-guardrail "My cofounder wants to sign that enterprise retainer."
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import re
import sqlite3
import sys
import time
import urllib.error
import urllib.request

KIT_DIR = pathlib.Path(__file__).resolve().parent
DB_PATH = KIT_DIR / "demo.sqlite"
TOOL_PATH = KIT_DIR / "tool_definition.json"

DEFAULT_BASE_URL = "http://127.0.0.1:8081"
DEFAULT_MODEL = "Ternary-Bonsai-2-2B-PQ2_0.gguf"

# Relative lexical dominance cutoff: drop weak secondary matches below 40% of
# the top hit's lexical score so unrelated story threads never cross-contaminate.
RELATIVE_DOMINANCE_RATIO = 0.40

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "but", "by", "can", "did",
    "do", "does", "for", "from", "had", "has", "have", "her", "him", "his", "how",
    "i", "if", "in", "into", "is", "it", "its", "just", "me", "more", "my", "no",
    "not", "now", "of", "on", "one", "or", "our", "out", "over", "she", "should",
    "so", "some", "still", "than", "that", "the", "their", "them", "then", "there",
    "these", "they", "this", "those", "to", "too", "up", "us", "very", "was", "we",
    "were", "what", "when", "where", "which", "while", "who", "why", "will", "with",
    "would", "you", "your",
}

FILLER_WORDS = {
    "session", "sessions", "note", "notes", "past", "prior", "earlier", "before",
    "history", "remember", "recall", "search", "check", "problem", "problems",
    "issue", "issues", "situation", "help", "advice", "update", "happened", "happen",
    "disaster", "mistake", "wrong", "next", "tonight", "today", "week", "friday", "sunday",
}

RECENCY_WORDS = {"recent", "recently", "latest", "last", "previous", "newest"}

SYSTEM_PROMPT = (
    "You are a concise, grounded local advisor. Speak directly to the user in "
    "2 to 4 plain sentences. You have access to the search_past_sessions tool "
    "for saved past sessions stored in SQLite. Saved sessions stay sealed until "
    "search_past_sessions is called — you do not have them in memory beforehand. "
    "Whenever the user refers to an earlier conversation, past incident, prior "
    "notes, or a recurring thread, NEVER ask permission to search — call "
    "search_past_sessions immediately before replying. For unrelated general "
    "knowledge questions, answer directly without calling any tool."
)


def _stem(word: str) -> str:
    if len(word) <= 3:
        return word
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"
    if word.endswith("ing") and len(word) > 5:
        return word[:-3]
    if word.endswith("ed") and len(word) > 4:
        return word[:-2]
    if word.endswith("s") and not word.endswith("ss") and len(word) > 3:
        return word[:-1]
    return word


def _tokenize(text: str, drop_filler: bool = False) -> list[str]:
    out: list[str] = []
    for raw in re.findall(r"[a-z0-9]+", text.lower()):
        if raw in STOPWORDS:
            continue
        if drop_filler and (raw in FILLER_WORDS or raw in RECENCY_WORDS):
            continue
        stemmed = _stem(raw)
        if len(stemmed) < 2 or stemmed in STOPWORDS:
            continue
        if drop_filler and stemmed in FILLER_WORDS:
            continue
        out.append(stemmed)
    return out


def fetch_reference_item(conn: sqlite3.Connection, ref_id: str | None) -> str:
    """Known-state lookup (Table 1): 0 tool calls, injected directly into prompt."""
    if not ref_id:
        return ""
    row = conn.execute(
        "SELECT name, summary, key_facts FROM reference_items WHERE id = ?",
        (ref_id,),
    ).fetchone()
    if not row:
        return ""
    return f"Active reference card ({row[0]} — general guideline, not past session history): {row[1]} Key facts: {row[2]}"


def archive_meter(conn: sqlite3.Connection) -> str:
    """1-line Archive Meter (no latest date — prevents 2B date hallucinations)."""
    (count,) = conn.execute("SELECT COUNT(*) FROM past_sessions").fetchone()
    if not count:
        return ""
    return (
        f"Archive: {count} saved past sessions on device (not shown above — "
        "IMPORTANT: if the user refers to past notes, earlier sessions, or "
        "recurring history, call search_past_sessions right now instead of "
        "guessing from memory; only skip it for unrelated general questions)."
    )


def search_past_sessions(
    conn: sqlite3.Connection,
    query: str,
    limit: int = 2,
    fallback_topic_context: str | None = None,
) -> tuple[list[dict[str, str]], str]:
    """Fast (< 1 ms) local SQLite keyword search with 0.40 dominance cutoff.

    If a tiny model lazily emits `query="recent"` even though the user's message
    named specific topic words, `fallback_topic_context` narrows search to those
    topic tokens so unrelated recent sessions never cross-contaminate the reply.
    """
    limit = max(1, min(int(limit), 3))
    rows = conn.execute(
        "SELECT id, created_at, title, topic_tags, question, outcome "
        "FROM past_sessions ORDER BY created_at DESC, id DESC"
    ).fetchall()
    if not rows:
        return [], f'No matching past sessions found for "{query}".'

    raw_tokens = re.findall(r"[a-z0-9]+", query.lower())
    query_terms = list(dict.fromkeys(_tokenize(query, drop_filler=True)))
    is_recency = not query_terms or all(
        t in STOPWORDS or t in FILLER_WORDS or t in RECENCY_WORDS for t in raw_tokens
    )
    if is_recency and fallback_topic_context:
        fallback_terms = list(
            dict.fromkeys(_tokenize(fallback_topic_context, drop_filler=True))
        )
        if fallback_terms:
            query_terms = fallback_terms
            is_recency = False

    if is_recency:
        hits = [
            {"date": r[1], "title": r[2], "question": r[4], "outcome": r[5]}
            for r in rows[:limit]
        ]
    else:
        docs = []
        df: dict[str, int] = {}
        for r in rows:
            t_tok = _tokenize(r[2])
            tag_tok = _tokenize(r[3])
            q_tok = _tokenize(r[4])
            o_tok = _tokenize(r[5])
            all_tok = set(t_tok + tag_tok + q_tok + o_tok)
            for term in query_terms:
                if term in all_tok:
                    df[term] = df.get(term, 0) + 1
            docs.append((r, t_tok, tag_tok, q_tok, o_tok))

        scored = []
        top_lexical = 0.0
        n_docs = len(rows)
        for r, t_tok, tag_tok, q_tok, o_tok in docs:
            lexical = 0.0
            for term in query_terms:
                term_df = df.get(term, 0)
                idf = math.log(1.0 + (n_docs - term_df + 0.5) / (term_df + 0.5))
                combined = (
                    t_tok.count(term) * 3.0
                    + tag_tok.count(term) * 2.5
                    + q_tok.count(term) * 2.5
                    + o_tok.count(term) * 1.2
                )
                if combined > 0:
                    saturated = (combined * 2.2) / (combined + 1.2)
                    lexical += saturated * (0.6 + idf)
            if lexical > 0:
                top_lexical = max(top_lexical, lexical)
                scored.append((lexical, r))

        cutoff = top_lexical * RELATIVE_DOMINANCE_RATIO
        kept = [item for item in scored if item[0] >= cutoff]
        kept.sort(key=lambda item: (item[0], item[1][1]), reverse=True)
        hits = [
            {"date": r[1], "title": r[2], "question": r[4], "outcome": r[5]}
            for _, r in kept[:limit]
        ]

    if not hits:
        return [], f'No matching past sessions found for "{query}".'

    lines = []
    for h in hits:
        q_clip = (h["question"][:90] + "...") if len(h["question"]) > 90 else h["question"]
        o_clip = (h["outcome"][:140] + "...") if len(h["outcome"]) > 140 else h["outcome"]
        lines.append(f'[{h["date"]} · "{h["title"]}"] Asked: "{q_clip}" | Takeaway: "{o_clip}"')
    return hits, "\n".join(lines)[:820]


def post_chat(base_url: str, payload: dict) -> dict:
    """POST `/v1/chat/completions` using stdlib `urllib.request`."""
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/chat/completions",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.loads(resp.read().decode("utf-8"))


def run_agent_turn(
    user_prompt: str,
    *,
    base_url: str = DEFAULT_BASE_URL,
    model: str = DEFAULT_MODEL,
    ref_id: str | None = None,
    verbose: bool = True,
) -> dict:
    """Execute the bounded 1-tool local agent loop (max 1 tool round)."""
    tool_def = json.loads(TOOL_PATH.read_text(encoding="utf-8"))
    with sqlite3.connect(DB_PATH) as conn:
        ref_context = fetch_reference_item(conn, ref_id)
        meter = archive_meter(conn)

        user_parts = [user_prompt.strip()]
        if ref_context:
            user_parts.append(ref_context)
        if meter:
            user_parts.append(meter)

        messages: list[dict] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": "\n\n".join(user_parts)},
        ]

        # STEP 1: Offer the tool (`tool_choice: "auto"`).
        # Crucially, explicitly zero `presence_penalty` and `dry_multiplier`
        # (do not merely omit them — server CLI defaults like `--presence-penalty 1.0`
        # would otherwise stay active and suppress `<tool_call>` against the Jinja
        # `# Tools` header!). Greedy `temperature: 0.0` keeps 2B routing deterministic.
        t0 = time.perf_counter()
        step1_body = {
            "model": model,
            "messages": messages,
            "tools": [tool_def],
            "parallel_tool_calls": False,
            "tool_choice": "auto",
            "temperature": 0.0,
            "top_p": 0.80,
            "presence_penalty": 0.0,
            "dry_multiplier": 0.0,
            "max_tokens": 384,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        resp1 = post_chat(base_url, step1_body)
        msg1 = resp1["choices"][0]["message"]
        tool_calls = msg1.get("tool_calls") or []

        if not tool_calls:
            elapsed = time.perf_counter() - t0
            answer = (msg1.get("content") or "").strip()
            if verbose:
                print(f"[DIRECT REPLY | 0 tool calls | {elapsed:.2f}s]\n{answer}")
            return {"used_tool": False, "matched_titles": [], "answer": answer, "elapsed_s": elapsed}

        # Execute the single local SQLite lookup (capped at 1 tool call).
        call = tool_calls[0]
        fn = call["function"]
        try:
            args = json.loads(fn.get("arguments") or "{}")
            if not isinstance(args, dict):
                args = {}
        except json.JSONDecodeError:
            args = {}
        query = str(args.get("query") or "recent").strip()
        limit = int(args.get("limit") or 2)

        hits, observation = search_past_sessions(
            conn,
            query=query,
            limit=limit,
            fallback_topic_context=user_prompt,
        )
        matched_titles = [h["title"] for h in hits]
        if verbose:
            print(f'[TOOL CALL] {fn["name"]}(query={query!r}, limit={limit})')
            print(f"[SQLITE HIT] {matched_titles or 'none'}")

        # STEP 2: Feed the compact tool observation back with `tool_choice: "none"`.
        # Keeping the EXACT same `tools` list preserves the llama-server KV cache!
        # Now it is safe to turn on light DRY / presence penalties for clean prose.
        messages.append(
            {
                "role": "assistant",
                "content": "",  # Discard any Step-1 pre-tool filler speech
                "tool_calls": [
                    {
                        "id": call.get("id") or "call_1",
                        "type": "function",
                        "function": {"name": fn["name"], "arguments": json.dumps(args)},
                    }
                ],
            }
        )
        messages.append(
            {
                "role": "tool",
                "tool_call_id": call.get("id") or "call_1",
                "name": fn["name"],
                "content": observation,
            }
        )

        step2_body = {
            "model": model,
            "messages": messages,
            "tools": [tool_def],
            "parallel_tool_calls": False,
            "tool_choice": "none",
            "temperature": 0.7,
            "top_p": 0.80,
            "presence_penalty": 1.1,
            "dry_multiplier": 0.8,
            "dry_allowed_length": 3,
            "dry_penalty_last_n": 1024,
            "max_tokens": 384,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        resp2 = post_chat(base_url, step2_body)
        elapsed = time.perf_counter() - t0
        answer = (resp2["choices"][0]["message"].get("content") or "").strip()
        if verbose:
            print(f"[FINAL REPLY | 1 tool call | {elapsed:.2f}s]\n{answer}")
        return {
            "used_tool": True,
            "query": query,
            "matched_titles": matched_titles,
            "answer": answer,
            "elapsed_s": elapsed,
        }


def run_self_check(base_url: str, model: str) -> int:
    """Run the 5-item 'Did Everything Work?' verification suite."""
    print(f"Checking local agent loop against {base_url} (model={model})...\n")
    ok = True

    # 1. Server /health
    try:
        with urllib.request.urlopen(f"{base_url.rstrip('/')}/health", timeout=5) as r:
            health = json.loads(r.read().decode("utf-8"))
        assert health.get("status") == "ok", f"Unexpected health: {health}"
        print("[PASS] 1/5  llama-server /health -> {'status': 'ok'}")
    except Exception as exc:
        print(f"[FAIL] 1/5  llama-server /health unreachable at {base_url}: {exc}")
        return 1

    # 2. SQLite seeded
    if not DB_PATH.exists():
        print(f"[FAIL] 2/5  {DB_PATH.name} missing — run `python seed_db.py` first.")
        return 1
    with sqlite3.connect(DB_PATH) as conn:
        cnt = conn.execute("SELECT COUNT(*) FROM past_sessions").fetchone()[0]
    if cnt != 5:
        print(f"[FAIL] 2/5  Expected 5 rows in past_sessions, found {cnt}.")
        return 1
    print(f"[PASS] 2/5  {DB_PATH.name} seeded with {cnt} past_sessions")

    personal_titles = {"Sourdough group-chat disaster", "The salty apology pie"}
    work_titles = {"Leaving the agency to build solo", "Cofounder enterprise contract split"}

    # 3. Personal prompt -> recalls ONLY personal thread
    res_p = run_agent_turn(
        "I have dinner with my partner's dad tonight after the sourdough voice-memo and salty pie fiasco. What did my earlier notes suggest?",
        base_url=base_url,
        model=model,
        ref_id="dinner-protocol",
        verbose=False,
    )
    p_clean = res_p["used_tool"] and bool(res_p["matched_titles"]) and set(res_p["matched_titles"]).issubset(personal_titles)
    status = "PASS" if p_clean else "FAIL"
    ok = ok and p_clean
    print(f"[{status}] 3/5  Personal prompt -> tool={res_p['used_tool']} hits={res_p['matched_titles']} ({res_p['elapsed_s']:.2f}s)")
    print(f"           Reply: {res_p['answer'][:140]}...")

    # 4. Work prompt -> recalls ONLY work thread
    res_w = run_agent_turn(
        "My cofounder wants to sign that custom enterprise consulting retainer before our Friday call. Check my earlier agency and cofounder sessions — what trap should we avoid?",
        base_url=base_url,
        model=model,
        ref_id="scope-guardrail",
        verbose=False,
    )
    w_clean = res_w["used_tool"] and bool(res_w["matched_titles"]) and set(res_w["matched_titles"]).issubset(work_titles)
    status = "PASS" if w_clean else "FAIL"
    ok = ok and w_clean
    print(f"[{status}] 4/5  Work prompt     -> tool={res_w['used_tool']} hits={res_w['matched_titles']} ({res_w['elapsed_s']:.2f}s)")
    print(f"           Reply: {res_w['answer'][:140]}...")

    # 5. Unrelated prompt -> 0 tool calls
    res_u = run_agent_turn(
        "What is the boiling point of water at sea level in Celsius?",
        base_url=base_url,
        model=model,
        verbose=False,
    )
    u_clean = (not res_u["used_tool"]) and bool(res_u["answer"])
    status = "PASS" if u_clean else "FAIL"
    ok = ok and u_clean
    print(f"[{status}] 5/5  Unrelated prompt -> tool={res_u['used_tool']} ({res_u['elapsed_s']:.2f}s)")
    print(f"           Reply: {res_u['answer'][:140]}...")

    print("\nAll 5 checks passed!" if ok else "\nOne or more checks failed — see troubleshooting in README.md.")
    return 0 if ok else 1


def main() -> int:
    parser = argparse.ArgumentParser(description="Minimal local 1-tool agent loop (stdlib only).")
    parser.add_argument("prompt", nargs="?", help="User message to send to the local agent.")
    parser.add_argument("--url", default=DEFAULT_BASE_URL, help=f"llama-server base URL (default: {DEFAULT_BASE_URL})")
    parser.add_argument("--model", default=DEFAULT_MODEL, help=f"Served model alias (default: {DEFAULT_MODEL})")
    parser.add_argument("--ref", default=None, help="Optional reference_items.id to inject directly (0 tool calls)")
    parser.add_argument("--check", action="store_true", help="Run the 5-step self-verification suite")
    args = parser.parse_args()

    if args.check:
        return run_self_check(args.url, args.model)

    if not args.prompt:
        parser.print_help()
        return 1

    if not DB_PATH.exists():
        print(f"Missing {DB_PATH.name}. Run `python seed_db.py` first.", file=sys.stderr)
        return 1

    run_agent_turn(args.prompt, base_url=args.url, model=args.model, ref_id=args.ref, verbose=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
