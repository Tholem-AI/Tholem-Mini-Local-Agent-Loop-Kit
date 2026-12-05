-- Local Agent Loop Kit — Two-Table SQLite Pattern
--
-- Table 1 (`reference_items`): KNOWN ACTIVE STATE.
--   If your app already knows which item/record is open on screen, query it
--   directly in SQLite and inject a short snippet into the prompt.
--   Cost: 0 tool calls, 0 extra round-trips, 0 hallucinations.
--
-- Table 2 (`past_sessions`): EPISODIC MEMORY (UNKNOWN RELEVANCE).
--   Only searched when the user asks about past events or recurring threads.
--   Exposed via a single OpenAI-compatible tool (`search_past_sessions`).

DROP TABLE IF EXISTS reference_items;
DROP TABLE IF EXISTS past_sessions;

CREATE TABLE reference_items (
    id          TEXT PRIMARY KEY,
    name        TEXT NOT NULL,
    category    TEXT NOT NULL,
    summary     TEXT NOT NULL,
    key_facts   TEXT NOT NULL
);

CREATE TABLE past_sessions (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at  TEXT NOT NULL,     -- ISO date (YYYY-MM-DD)
    title       TEXT NOT NULL,     -- Short human title
    topic_tags  TEXT NOT NULL,     -- Optional comma-separated tags
    question    TEXT NOT NULL,     -- User's original question + key follow-up details
    outcome     TEXT NOT NULL      -- Compact takeaway / resolution (<= 360 chars)
);

CREATE INDEX idx_past_sessions_created_at
    ON past_sessions (created_at DESC);
