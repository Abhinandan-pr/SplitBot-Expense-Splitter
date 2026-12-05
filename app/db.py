"""Database persistence layer supporting PostgreSQL (Neon/Render) and SQLite fallback."""

from __future__ import annotations

import json
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from typing import Any, Iterator

try:
    import psycopg2
    from psycopg2.extras import RealDictCursor
except ImportError:  # pragma: no cover - optional when using SQLite only
    psycopg2 = None  # type: ignore[assignment]
    RealDictCursor = None  # type: ignore[assignment]


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _month_prefix() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m")


class _ConnAdapter:
    """Uniform DBAPI wrapper so the same queries run on both SQLite and PostgreSQL."""

    def __init__(self, raw_conn: Any, is_postgres: bool) -> None:
        self.raw_conn = raw_conn
        self.is_postgres = is_postgres

    def execute(self, sql: str, params: tuple[Any, ...] | list[Any] = ()) -> Any:
        if self.is_postgres:
            pg_sql = sql.replace("?", "%s")
            cur = self.raw_conn.cursor()
            cur.execute(pg_sql, params)
            return cur
        return self.raw_conn.execute(sql, params)

    def executescript(self, ddl: str) -> None:
        if self.is_postgres:
            cur = self.raw_conn.cursor()
            cur.execute(ddl)
            cur.close()
        else:
            self.raw_conn.executescript(ddl)


class Database:
    """Thread-safe PostgreSQL / SQLite wrapper implementing the Transactions & Splits schema."""

    def __init__(
        self,
        db_path: str = "data/splitbot.db",
        database_url: str = "",
        auto_init: bool = True,
    ) -> None:
        self.db_path = db_path
        self.database_url = (database_url or "").strip()
        self.is_postgres = self.database_url.startswith(("postgres://", "postgresql://"))
        if self.database_url.startswith("postgres://"):
            self.database_url = "postgresql://" + self.database_url[len("postgres://") :]

        self._initialized = False
        self._mem_conn: sqlite3.Connection | None = None
        if self.is_postgres:
            if psycopg2 is None:
                raise RuntimeError("psycopg2 is required when DATABASE_URL is set.")
        elif db_path == ":memory:":
            self._mem_conn = sqlite3.connect(":memory:", check_same_thread=False)
            self._mem_conn.row_factory = sqlite3.Row
            self._mem_conn.execute("PRAGMA foreign_keys = ON;")
        else:
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        if auto_init:
            self.init()

    def init(self) -> None:
        if not self._initialized:
            self._init_schema()
            self._initialized = True

    @contextmanager
    def connection(self) -> Iterator[_ConnAdapter]:
        if self.is_postgres:
            raw = psycopg2.connect(
                self.database_url,
                cursor_factory=RealDictCursor,
                connect_timeout=15,
            )
            try:
                yield _ConnAdapter(raw, is_postgres=True)
                raw.commit()
            except Exception:
                raw.rollback()
                raise
            finally:
                raw.close()
            return

        if self._mem_conn is not None:
            try:
                yield _ConnAdapter(self._mem_conn, is_postgres=False)
                self._mem_conn.commit()
            except Exception:
                self._mem_conn.rollback()
                raise
            return

        conn = sqlite3.connect(self.db_path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        try:
            yield _ConnAdapter(conn, is_postgres=False)
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        self._initialized = True
        auto_pk = "SERIAL PRIMARY KEY" if self.is_postgres else "INTEGER PRIMARY KEY AUTOINCREMENT"
        with self.connection() as conn:
            conn.executescript(
                f"""
                CREATE TABLE IF NOT EXISTS users (
                    phone_number TEXT PRIMARY KEY,
                    display_name TEXT NOT NULL,
                    tier TEXT NOT NULL DEFAULT 'free' CHECK (tier IN ('free', 'premium')),
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS user_active_group (
                    phone_number TEXT PRIMARY KEY,
                    group_id TEXT NOT NULL,
                    FOREIGN KEY (phone_number) REFERENCES users(phone_number) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS groups (
                    group_id TEXT PRIMARY KEY,
                    group_name TEXT NOT NULL,
                    created_by TEXT,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS group_members (
                    group_id TEXT NOT NULL,
                    phone_number TEXT NOT NULL,
                    alias TEXT NOT NULL,
                    joined_at TEXT NOT NULL,
                    PRIMARY KEY (group_id, phone_number),
                    FOREIGN KEY (group_id) REFERENCES groups(group_id) ON DELETE CASCADE,
                    FOREIGN KEY (phone_number) REFERENCES users(phone_number) ON DELETE CASCADE
                );

                -- Core spec table: Transactions
                CREATE TABLE IF NOT EXISTS transactions (
                    txn_id TEXT PRIMARY KEY,
                    date TEXT NOT NULL,
                    payer_number TEXT NOT NULL,
                    amount NUMERIC NOT NULL,
                    description TEXT NOT NULL,
                    group_id TEXT,
                    payment_method TEXT NOT NULL DEFAULT 'unspecified',
                    split_rule TEXT NOT NULL DEFAULT 'equal',
                    FOREIGN KEY (payer_number) REFERENCES users(phone_number)
                );

                -- Core spec table: Splits
                CREATE TABLE IF NOT EXISTS splits (
                    id {auto_pk},
                    txn_id TEXT NOT NULL,
                    ower_number TEXT NOT NULL,
                    amount_owed NUMERIC NOT NULL,
                    settled_flag INTEGER NOT NULL DEFAULT 0,
                    FOREIGN KEY (txn_id) REFERENCES transactions(txn_id) ON DELETE CASCADE,
                    FOREIGN KEY (ower_number) REFERENCES users(phone_number)
                );

                -- Interactive AI receipt claiming sessions
                CREATE TABLE IF NOT EXISTS receipt_sessions (
                    session_id TEXT PRIMARY KEY,
                    group_id TEXT,
                    payer_number TEXT NOT NULL,
                    merchant TEXT NOT NULL,
                    subtotal NUMERIC NOT NULL,
                    tax_amount NUMERIC NOT NULL DEFAULT 0,
                    delivery_fee NUMERIC NOT NULL DEFAULT 0,
                    discount_amount NUMERIC NOT NULL DEFAULT 0,
                    grand_total NUMERIC NOT NULL,
                    raw_ocr_text TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'open' CHECK (status IN ('open', 'finalized', 'cancelled')),
                    created_at TEXT NOT NULL,
                    txn_id TEXT
                );

                CREATE TABLE IF NOT EXISTS receipt_items (
                    item_id {auto_pk},
                    session_id TEXT NOT NULL,
                    line_index INTEGER NOT NULL,
                    name TEXT NOT NULL,
                    quantity INTEGER NOT NULL DEFAULT 1,
                    total_price NUMERIC NOT NULL,
                    claimed_by_json TEXT NOT NULL DEFAULT '[]',
                    FOREIGN KEY (session_id) REFERENCES receipt_sessions(session_id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_txns_group_date ON transactions(group_id, date);
                CREATE INDEX IF NOT EXISTS idx_txns_payer_date ON transactions(payer_number, date);
                CREATE INDEX IF NOT EXISTS idx_splits_txn ON splits(txn_id);
                CREATE INDEX IF NOT EXISTS idx_splits_ower ON splits(ower_number, settled_flag);
                """
            )

    # ------------------------------------------------------------------
    # Users & Groups
    # ------------------------------------------------------------------
    def upsert_user(
        self, phone_number: str, display_name: str, tier: str | None = None
    ) -> dict[str, Any]:
        now = _utc_now_iso()
        with self.connection() as conn:
            existing = conn.execute(
                "SELECT * FROM users WHERE phone_number = ?", (phone_number,)
            ).fetchone()
            if existing is None:
                chosen_tier = tier if tier in ("free", "premium") else "free"
                conn.execute(
                    "INSERT INTO users (phone_number, display_name, tier, created_at) VALUES (?, ?, ?, ?)",
                    (phone_number, display_name, chosen_tier, now),
                )
            else:
                new_tier = tier if tier in ("free", "premium") else existing["tier"]
                new_name = display_name or existing["display_name"]
                conn.execute(
                    "UPDATE users SET display_name = ?, tier = ? WHERE phone_number = ?",
                    (new_name, new_tier, phone_number),
                )
            row = conn.execute(
                "SELECT * FROM users WHERE phone_number = ?", (phone_number,)
            ).fetchone()
            return dict(row)

    def get_user(self, phone_number: str) -> dict[str, Any] | None:
        with self.connection() as conn:
            row = conn.execute(
                "SELECT * FROM users WHERE phone_number = ?", (phone_number,)
            ).fetchone()
            return dict(row) if row else None

    def set_user_tier(self, phone_number: str, tier: str) -> dict[str, Any] | None:
        if tier not in ("free", "premium"):
            raise ValueError("tier must be 'free' or 'premium'")
        with self.connection() as conn:
            conn.execute(
                "UPDATE users SET tier = ? WHERE phone_number = ?", (tier, phone_number)
            )
            row = conn.execute(
                "SELECT * FROM users WHERE phone_number = ?", (phone_number,)
            ).fetchone()
            return dict(row) if row else None

    def ensure_group(
        self, group_id: str, group_name: str, created_by: str | None = None
    ) -> dict[str, Any]:
        now = _utc_now_iso()
        with self.connection() as conn:
            existing = conn.execute(
                "SELECT * FROM groups WHERE group_id = ?", (group_id,)
            ).fetchone()
            if existing is None:
                conn.execute(
                    "INSERT INTO groups (group_id, group_name, created_by, created_at) VALUES (?, ?, ?, ?)",
                    (group_id, group_name, created_by, now),
                )
            row = conn.execute(
                "SELECT * FROM groups WHERE group_id = ?", (group_id,)
            ).fetchone()
            return dict(row)

    def add_group_member(
        self, group_id: str, phone_number: str, alias: str
    ) -> None:
        now = _utc_now_iso()
        self.upsert_user(phone_number, alias)
        with self.connection() as conn:
            conn.execute(
                """
                INSERT INTO group_members (group_id, phone_number, alias, joined_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(group_id, phone_number) DO UPDATE SET alias = excluded.alias
                """,
                (group_id, phone_number, alias, now),
            )

    def get_group_members(self, group_id: str) -> list[dict[str, Any]]:
        with self.connection() as conn:
            rows = conn.execute(
                """
                SELECT gm.group_id, gm.phone_number, gm.alias, u.display_name, u.tier
                FROM group_members gm
                JOIN users u ON u.phone_number = gm.phone_number
                WHERE gm.group_id = ?
                ORDER BY gm.joined_at ASC
                """,
                (group_id,),
            ).fetchall()
            return [dict(r) for r in rows]

    def list_groups(self) -> list[dict[str, Any]]:
        with self.connection() as conn:
            rows = conn.execute("SELECT * FROM groups ORDER BY created_at ASC").fetchall()
            return [dict(r) for r in rows]

    def get_user_groups(self, phone_number: str) -> list[dict[str, Any]]:
        with self.connection() as conn:
            rows = conn.execute(
                """
                SELECT g.*
                FROM groups g
                JOIN group_members gm ON gm.group_id = g.group_id
                WHERE gm.phone_number = ?
                ORDER BY g.created_at ASC
                """,
                (phone_number,),
            ).fetchall()
            return [dict(r) for r in rows]

    def set_active_group(self, phone_number: str, group_id: str) -> None:
        with self.connection() as conn:
            conn.execute(
                """
                INSERT INTO user_active_group (phone_number, group_id)
                VALUES (?, ?)
                ON CONFLICT(phone_number) DO UPDATE SET group_id = excluded.group_id
                """,
                (phone_number, group_id),
            )

    def get_active_group(self, phone_number: str) -> str | None:
        with self.connection() as conn:
            row = conn.execute(
                "SELECT group_id FROM user_active_group WHERE phone_number = ?",
                (phone_number,),
            ).fetchone()
            return str(row["group_id"]) if row else None

    # ------------------------------------------------------------------
    # Freemium Tier Usage Checks
    # ------------------------------------------------------------------
    def get_user_monthly_txn_count(self, phone_number: str) -> int:
        prefix = f"{_month_prefix()}%"
        with self.connection() as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS cnt FROM transactions WHERE payer_number = ? AND date LIKE ?",
                (phone_number, prefix),
            ).fetchone()
            return int(row["cnt"]) if row else 0

    def get_user_group_count(self, phone_number: str) -> int:
        with self.connection() as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS cnt FROM group_members WHERE phone_number = ?",
                (phone_number,),
            ).fetchone()
            return int(row["cnt"]) if row else 0

    def is_group_premium(self, group_id: str | None, actor_phone: str) -> bool:
        user = self.get_user(actor_phone)
        if user and user["tier"] == "premium":
            return True
        if group_id:
            for m in self.get_group_members(group_id):
                if m["tier"] == "premium":
                    return True
        return False

    # ------------------------------------------------------------------
    # Transactions & Splits
    # ------------------------------------------------------------------
    def create_transaction(
        self,
        payer_number: str,
        amount: float | Decimal,
        description: str,
        splits: list[tuple[str, float | Decimal]],
        group_id: str | None = None,
        payment_method: str = "unspecified",
        split_rule: str = "equal",
        date_iso: str | None = None,
    ) -> dict[str, Any]:
        txn_id = str(uuid.uuid4())
        ts = date_iso or _utc_now_iso()
        amt_val = float(
            Decimal(str(amount)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        )
        with self.connection() as conn:
            conn.execute(
                """
                INSERT INTO transactions
                    (txn_id, date, payer_number, amount, description, group_id, payment_method, split_rule)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    txn_id,
                    ts,
                    payer_number,
                    amt_val,
                    description,
                    group_id,
                    payment_method,
                    split_rule,
                ),
            )
            for ower_number, owed in splits:
                owed_val = float(
                    Decimal(str(owed)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
                )
                settled = 1 if ower_number == payer_number else 0
                conn.execute(
                    """
                    INSERT INTO splits (txn_id, ower_number, amount_owed, settled_flag)
                    VALUES (?, ?, ?, ?)
                    """,
                    (txn_id, ower_number, owed_val, settled),
                )
        return self.get_transaction(txn_id)  # type: ignore[return-value]

    def get_transaction(self, txn_id: str) -> dict[str, Any] | None:
        with self.connection() as conn:
            txn = conn.execute(
                "SELECT * FROM transactions WHERE txn_id = ?", (txn_id,)
            ).fetchone()
            if not txn:
                return None
            splits = conn.execute(
                "SELECT * FROM splits WHERE txn_id = ?", (txn_id,)
            ).fetchall()
            data = dict(txn)
            data["amount"] = float(data["amount"])
            norm_splits = []
            for s in splits:
                sd = dict(s)
                sd["amount_owed"] = float(sd["amount_owed"])
                norm_splits.append(sd)
            data["splits"] = norm_splits
            return data

    def fetch_transactions_and_splits(
        self, group_id: str | None = None
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        with self.connection() as conn:
            if group_id is not None:
                txns = conn.execute(
                    "SELECT * FROM transactions WHERE group_id = ? ORDER BY date ASC",
                    (group_id,),
                ).fetchall()
                splits = conn.execute(
                    """
                    SELECT s.*
                    FROM splits s
                    JOIN transactions t ON t.txn_id = s.txn_id
                    WHERE t.group_id = ?
                    """,
                    (group_id,),
                ).fetchall()
            else:
                txns = conn.execute(
                    "SELECT * FROM transactions ORDER BY date ASC"
                ).fetchall()
                splits = conn.execute("SELECT * FROM splits").fetchall()
            return [dict(t) for t in txns], [dict(s) for s in splits]

    def settle_between(
        self,
        group_id: str | None,
        payer_a: str,
        payer_b: str | None = None,
    ) -> int:
        """Mark unsettled splits between payer_a and payer_b (or all in group) as settled."""
        with self.connection() as conn:
            if payer_b:
                if group_id:
                    cur = conn.execute(
                        """
                        UPDATE splits
                        SET settled_flag = 1
                        WHERE settled_flag = 0
                          AND txn_id IN (SELECT txn_id FROM transactions WHERE group_id = ?)
                          AND (
                              (ower_number = ? AND txn_id IN (SELECT txn_id FROM transactions WHERE payer_number = ?))
                              OR
                              (ower_number = ? AND txn_id IN (SELECT txn_id FROM transactions WHERE payer_number = ?))
                          )
                        """,
                        (group_id, payer_a, payer_b, payer_b, payer_a),
                    )
                else:
                    cur = conn.execute(
                        """
                        UPDATE splits
                        SET settled_flag = 1
                        WHERE settled_flag = 0
                          AND (
                              (ower_number = ? AND txn_id IN (SELECT txn_id FROM transactions WHERE payer_number = ?))
                              OR
                              (ower_number = ? AND txn_id IN (SELECT txn_id FROM transactions WHERE payer_number = ?))
                          )
                        """,
                        (payer_a, payer_b, payer_b, payer_a),
                    )
            else:
                if group_id:
                    cur = conn.execute(
                        """
                        UPDATE splits
                        SET settled_flag = 1
                        WHERE settled_flag = 0
                          AND txn_id IN (SELECT txn_id FROM transactions WHERE group_id = ?)
                        """,
                        (group_id,),
                    )
                else:
                    cur = conn.execute(
                        "UPDATE splits SET settled_flag = 1 WHERE settled_flag = 0"
                    )
            return cur.rowcount

    # ------------------------------------------------------------------
    # Receipt Sessions
    # ------------------------------------------------------------------
    def create_receipt_session(
        self,
        group_id: str | None,
        payer_number: str,
        merchant: str,
        subtotal: float,
        tax_amount: float,
        delivery_fee: float,
        discount_amount: float,
        grand_total: float,
        raw_ocr_text: str,
        items: list[dict[str, Any]],
    ) -> dict[str, Any]:
        session_id = str(uuid.uuid4())[:8]
        now = _utc_now_iso()
        with self.connection() as conn:
            # Close any older open receipt session in this group so claiming is unambiguous
            if group_id:
                conn.execute(
                    "UPDATE receipt_sessions SET status = 'cancelled' WHERE group_id = ? AND status = 'open'",
                    (group_id,),
                )
            conn.execute(
                """
                INSERT INTO receipt_sessions
                    (session_id, group_id, payer_number, merchant, subtotal, tax_amount,
                     delivery_fee, discount_amount, grand_total, raw_ocr_text, status, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'open', ?)
                """,
                (
                    session_id,
                    group_id,
                    payer_number,
                    merchant,
                    subtotal,
                    tax_amount,
                    delivery_fee,
                    discount_amount,
                    grand_total,
                    raw_ocr_text,
                    now,
                ),
            )
            for idx, item in enumerate(items, start=1):
                conn.execute(
                    """
                    INSERT INTO receipt_items
                        (session_id, line_index, name, quantity, total_price, claimed_by_json)
                    VALUES (?, ?, ?, ?, ?, '[]')
                    """,
                    (
                        session_id,
                        idx,
                        item["name"],
                        int(item.get("quantity", 1)),
                        float(item["total_price"]),
                    ),
                )
        return self.get_receipt_session(session_id)  # type: ignore[return-value]

    def get_open_receipt_session(self, group_id: str | None) -> dict[str, Any] | None:
        with self.connection() as conn:
            if group_id:
                row = conn.execute(
                    "SELECT session_id FROM receipt_sessions WHERE group_id = ? AND status = 'open' ORDER BY created_at DESC LIMIT 1",
                    (group_id,),
                ).fetchone()
            else:
                row = conn.execute(
                    "SELECT session_id FROM receipt_sessions WHERE group_id IS NULL AND status = 'open' ORDER BY created_at DESC LIMIT 1"
                ).fetchone()
            if not row:
                return None
            return self.get_receipt_session(row["session_id"])

    def get_receipt_session(self, session_id: str) -> dict[str, Any] | None:
        with self.connection() as conn:
            sess = conn.execute(
                "SELECT * FROM receipt_sessions WHERE session_id = ?", (session_id,)
            ).fetchone()
            if not sess:
                return None
            items = conn.execute(
                "SELECT * FROM receipt_items WHERE session_id = ? ORDER BY line_index ASC",
                (session_id,),
            ).fetchall()
            data = dict(sess)
            for k in ("subtotal", "tax_amount", "delivery_fee", "discount_amount", "grand_total"):
                data[k] = float(data[k])
            parsed_items = []
            for it in items:
                d = dict(it)
                d["total_price"] = float(d["total_price"])
                d["claimed_by"] = json.loads(d.pop("claimed_by_json"))
                parsed_items.append(d)
            data["items"] = parsed_items
            return data

    def update_item_claims(self, item_id: int, claimed_by: list[str]) -> None:
        deduped = list(dict.fromkeys(claimed_by))
        with self.connection() as conn:
            conn.execute(
                "UPDATE receipt_items SET claimed_by_json = ? WHERE item_id = ?",
                (json.dumps(deduped), item_id),
            )

    def finalize_receipt_session(self, session_id: str, txn_id: str) -> None:
        with self.connection() as conn:
            conn.execute(
                "UPDATE receipt_sessions SET status = 'finalized', txn_id = ? WHERE session_id = ?",
                (txn_id, session_id),
            )

    # ------------------------------------------------------------------
    # Demo Seeding for Simulator
    # ------------------------------------------------------------------
    def seed_demo_workspace(self) -> str:
        """Seed a realistic WhatsApp group ('Goa Trip 2026') if empty."""
        group_id = "grp_goa_trip"
        if self.get_group_members(group_id):
            return group_id

        members = [
            ("+919876543210", "Abhinav", "premium"),
            ("+919876543211", "Swati", "free"),
            ("+919876543212", "Rahul", "free"),
            ("+919876543213", "Neha", "free"),
        ]
        for phone, name, tier in members:
            self.upsert_user(phone, name, tier=tier)
        self.ensure_group(group_id, "Goa Trip 2026", created_by="+919876543210")
        for phone, name, _ in members:
            self.add_group_member(group_id, phone, name)

        # Also create a free-tier sandbox group so users can test Free vs Premium limits
        free_grp = "grp_flatmates"
        self.ensure_group(free_grp, "Flatmates 402", created_by="+919876543211")
        for phone, name, _ in members[1:]:
            self.add_group_member(free_grp, phone, name)

        return group_id
