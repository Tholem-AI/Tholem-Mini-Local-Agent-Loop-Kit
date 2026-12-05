#!/usr/bin/env python3
"""Seed `demo.sqlite` with sample reference items and 5 episodic past sessions.

Uses Python 3 standard library only (`sqlite3`, `pathlib`, `datetime`).
Run once before `agent_loop.py`:

    python seed_db.py
"""

from __future__ import annotations

import datetime as dt
import pathlib
import sqlite3

KIT_DIR = pathlib.Path(__file__).resolve().parent
DB_PATH = KIT_DIR / "demo.sqlite"
SCHEMA_PATH = KIT_DIR / "schemas.sql"

REFERENCE_ITEMS = [
    (
        "dinner-protocol",
        "Family Dinner Etiquette Card",
        "personal",
        "Keep apologies direct, short, and free of defensive excuses.",
        "Rule 1: Own the slip in one sentence. Rule 2: Do not invent backup alibis. Rule 3: Bring store-bought dessert.",
    ),
    (
        "scope-guardrail",
        "Founder Retainer Checklist",
        "work",
        "Evaluate consulting retainers against core product runway and team focus.",
        "Hard cap: <= 20% engineering hours. Fixed deliverables only. No bespoke roadmap forks.",
    ),
    (
        "lease-clause-14",
        "Apartment Balcony Policy",
        "home",
        "Standard residential lease clause distinguishing potted plants from livestock.",
        "Container gardens permitted up to 150 lbs; animals other than approved indoor pets require written landlord addendum.",
    ),
]


def _days_ago(days: int) -> str:
    return (dt.date.today() - dt.timedelta(days=days)).isoformat()


def build_sample_sessions() -> list[tuple[str, str, str, str, str]]:
    """Return 5 sessions across 3 non-overlapping stories (Personal, Work, Decoy)."""
    return [
        # Thread A — Humorous Personal Comedy Saga (2 linked sessions)
        (
            _days_ago(16),
            "Sourdough group-chat disaster",
            "family,sourdough,dinner",
            (
                "Tried to whisper a voice memo from the guest bathroom to my best friend "
                "saying my partner's dad's prized 7-year heirloom sourdough tasted like wet drywall, "
                "and accidentally sent it to the entire family group chat at dinner. "
                "Panicked and blamed a pocket-dialed podcast even though I used his first name; "
                "he has since mailed two rock-hard sourdough loaves with zero note."
            ),
            (
                "Stop inventing cover stories and stop replaying the group chat. "
                "Own the slip directly instead of waiting for the passive-aggressive bread mail to stop."
            ),
        ),
        (
            _days_ago(6),
            "The salty apology pie",
            "family,pie,dinner",
            (
                "To make amends with my partner's dad after the sourdough voice-memo fiasco, "
                "I baked an apology apple pie from scratch for family dinner, accidentally swapped "
                "salt for sugar, and watched him eat a whole slice holding unbroken eye contact. "
                "Debating one more grand culinary peace offering vs apologizing like a normal adult."
            ),
            (
                "Retire the baking gestures immediately. A plain, honest two-sentence apology "
                "will repair more than another kitchen stunt."
            ),
        ),
        # Thread B — Serious Professional Founder Saga (2 linked sessions)
        (
            _days_ago(19),
            "Leaving the agency to build solo",
            "work,agency,startup",
            (
                "Resigning as engineering lead at my client agency to build an independent "
                "software product full-time with my cofounder. Weighing director-bonus golden "
                "handcuffs and six months of saved runway against another year fixing someone else's roadmap."
            ),
            (
                "Do not confuse burnout with readiness. Verify the product holds real demand "
                "and keep six months of runway protected before handing in notice."
            ),
        ),
        (
            _days_ago(4),
            "Cofounder enterprise contract split",
            "work,cofounder,retainer",
            (
                "My cofounder wants to sign a lucrative custom enterprise consulting retainer "
                "for fast cash, while I fear sliding right back into agency work and stalling "
                "our core software product. Torn between walking away or setting a hard scope boundary."
            ),
            (
                "Only accept the enterprise retainer if you lock a strict scope ceiling in writing; "
                "unbounded consulting work will quietly recreate the agency you just left."
            ),
        ),
        # Thread C — Non-Sequitur Decoy (1 session, zero overlap with A or B)
        (
            _days_ago(11),
            "Balcony beehive negotiations",
            "home,bees,landlord",
            (
                "Trying to convince my apartment landlord that two honeybee hives on my "
                "fourth-floor balcony count as pollinator gardening rather than unauthorized "
                "livestock. Bees do not bark or scratch hardwood floors, though six thousand "
                "visited the neighbor's hummingbird feeder."
            ),
            (
                "Oral banter will not move a written lease. Submit a concise written pollinator "
                "proposal with liability coverage or relocate the hives to a community garden."
            ),
        ),
    ]


def seed_database(db_path: pathlib.Path = DB_PATH) -> int:
    schema_sql = SCHEMA_PATH.read_text(encoding="utf-8")
    sessions = build_sample_sessions()

    with sqlite3.connect(db_path) as conn:
        conn.executescript(schema_sql)
        conn.executemany(
            "INSERT INTO reference_items (id, name, category, summary, key_facts) VALUES (?, ?, ?, ?, ?)",
            REFERENCE_ITEMS,
        )
        conn.executemany(
            "INSERT INTO past_sessions (created_at, title, topic_tags, question, outcome) VALUES (?, ?, ?, ?, ?)",
            sessions,
        )
        conn.commit()
    return len(sessions)


if __name__ == "__main__":
    count = seed_database()
    print(f"Seeded {DB_PATH.name}: {len(REFERENCE_ITEMS)} reference_items, {count} past_sessions.")
