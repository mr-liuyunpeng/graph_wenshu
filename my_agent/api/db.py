"""SQLite 数据库层：存储用户配置、会话、消息、画像"""
import sqlite3
import json
from decimal import Decimal
import uuid
import threading
from datetime import datetime
from typing import Optional, List, Dict, Any

DB_PATH = None
_local = threading.local()


def _json_default(value):
    if isinstance(value, Decimal):
        return int(value) if value == value.to_integral_value() else float(value)
    return str(value)


def init_db(path: str):
    global DB_PATH
    DB_PATH = path
    conn = _get_conn()
    conn.execute("PRAGMA journal_mode=WAL")
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS users (
            user_id TEXT PRIMARY KEY,
            username TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL,
            created_at TEXT
        );

        CREATE TABLE IF NOT EXISTS user_config (
            user_id TEXT PRIMARY KEY,
            llm_config TEXT DEFAULT '{}',
            db_config TEXT DEFAULT '{}',
            neo4j_config TEXT DEFAULT '{}',
            embedding_config TEXT DEFAULT '{}',
            updated_at TEXT
        );

        CREATE TABLE IF NOT EXISTS conversations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT UNIQUE NOT NULL,
            user_id TEXT NOT NULL,
            title TEXT DEFAULT '新对话',
            last_message TEXT DEFAULT '',
            message_count INTEGER DEFAULT 0,
            created_at TEXT,
            updated_at TEXT
        );
        CREATE INDEX IF NOT EXISTS idx_conv_user ON conversations(user_id);

        CREATE TABLE IF NOT EXISTS messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT NOT NULL,
            role TEXT NOT NULL,
            content TEXT DEFAULT '',
            msg_type TEXT DEFAULT 'text',
            metadata TEXT DEFAULT '{}',
            feedback TEXT,
            created_at TEXT
        );
        CREATE INDEX IF NOT EXISTS idx_msg_session ON messages(session_id);

        CREATE TABLE IF NOT EXISTS user_profile (
            user_id TEXT PRIMARY KEY,
            total_queries INTEGER DEFAULT 0,
            satisfaction_count INTEGER DEFAULT 0,
            total_feedback_count INTEGER DEFAULT 0,
            top_tables TEXT DEFAULT '[]',
            top_indicators TEXT DEFAULT '[]',
            top_dimensions TEXT DEFAULT '[]',
            query_period TEXT DEFAULT '未知',
            contributed_indicators INTEGER DEFAULT 0,
            contributed_fewshots INTEGER DEFAULT 0,
            common_errors TEXT DEFAULT '[]',
            last_active TEXT
        );
    """)
    conn.commit()

    # 迁移：给旧版 messages 表添加 metadata 列（若不存在）
    _migrate_add_metadata_column()


def _migrate_add_metadata_column():
    conn = _get_conn()
    try:
        cols = conn.execute("PRAGMA table_info(messages)").fetchall()
        if not any(c["name"] == "metadata" for c in cols):
            conn.execute("ALTER TABLE messages ADD COLUMN metadata TEXT DEFAULT '{}';")
            conn.commit()
    except Exception:
        pass


def _get_conn() -> sqlite3.Connection:
    if not hasattr(_local, 'conn') or _local.conn is None:
        _local.conn = sqlite3.connect(DB_PATH, check_same_thread=False)
        _local.conn.row_factory = sqlite3.Row
    return _local.conn


def close_db():
    if hasattr(_local, 'conn') and _local.conn:
        _local.conn.close()
        _local.conn = None


# ---------- Auth ----------

def create_user(username: str, password_hash: str) -> str:
    conn = _get_conn()
    user_id = f"u_{uuid.uuid4().hex[:12]}"
    now = datetime.now().isoformat()
    conn.execute(
        "INSERT INTO users (user_id, username, password_hash, created_at) VALUES (?,?,?,?)",
        (user_id, username, password_hash, now)
    )
    conn.execute(
        "INSERT OR IGNORE INTO user_config (user_id) VALUES (?)", (user_id,)
    )
    conn.execute(
        "INSERT OR IGNORE INTO user_profile (user_id) VALUES (?)", (user_id,)
    )
    conn.commit()
    return user_id


def get_user_by_username(username: str) -> Optional[dict]:
    conn = _get_conn()
    row = conn.execute("SELECT * FROM users WHERE username=?", (username,)).fetchone()
    return dict(row) if row else None


def get_user_by_id(user_id: str) -> Optional[dict]:
    conn = _get_conn()
    row = conn.execute("SELECT * FROM users WHERE user_id=?", (user_id,)).fetchone()
    return dict(row) if row else None


def ensure_user_resources(user_id: str):
    conn = _get_conn()
    conn.execute("INSERT OR IGNORE INTO user_config (user_id) VALUES (?)", (user_id,))
    conn.execute("INSERT OR IGNORE INTO user_profile (user_id) VALUES (?)", (user_id,))
    conn.commit()


# ---------- Config ----------

def save_llm_config(user_id: str, config: dict):
    conn = _get_conn()
    conn.execute(
        "UPDATE user_config SET llm_config=?, updated_at=? WHERE user_id=?",
        (json.dumps(config), datetime.now().isoformat(), user_id)
    )
    conn.commit()


def save_db_config(user_id: str, config: dict):
    conn = _get_conn()
    conn.execute(
        "UPDATE user_config SET db_config=?, updated_at=? WHERE user_id=?",
        (json.dumps(config), datetime.now().isoformat(), user_id)
    )
    conn.commit()


def save_neo4j_config(user_id: str, config: dict):
    conn = _get_conn()
    conn.execute(
        "UPDATE user_config SET neo4j_config=?, updated_at=? WHERE user_id=?",
        (json.dumps(config), datetime.now().isoformat(), user_id)
    )
    conn.commit()


def save_embedding_config(user_id: str, config: dict):
    conn = _get_conn()
    conn.execute(
        "UPDATE user_config SET embedding_config=?, updated_at=? WHERE user_id=?",
        (json.dumps(config), datetime.now().isoformat(), user_id)
    )
    conn.commit()


def get_user_config(user_id: str) -> dict:
    conn = _get_conn()
    row = conn.execute("SELECT * FROM user_config WHERE user_id=?", (user_id,)).fetchone()
    if not row:
        return {}
    return {
        "llm": json.loads(row["llm_config"] or "{}"),
        "db": json.loads(row["db_config"] or "{}"),
        "neo4j": json.loads(row["neo4j_config"] or "{}"),
        "embedding": json.loads(row["embedding_config"] or "{}"),
    }


# ---------- Conversations ----------

def create_conversation(session_id: str, user_id: str = "default") -> dict:
    conn = _get_conn()
    now = datetime.now().isoformat()
    conn.execute(
        "INSERT OR IGNORE INTO conversations (session_id, user_id, created_at, updated_at) VALUES (?,?,?,?)",
        (session_id, user_id, now, now)
    )
    conn.commit()
    return {"session_id": session_id}


def get_conversations(user_id: str = "default") -> List[dict]:
    conn = _get_conn()
    rows = conn.execute(
        "SELECT * FROM conversations WHERE user_id=? ORDER BY updated_at DESC LIMIT 50",
        (user_id,)
    ).fetchall()
    return [dict(r) for r in rows]


def update_conversation_title(session_id: str, title: str, last_message: str):
    conn = _get_conn()
    conn.execute(
        "UPDATE conversations SET title=?, last_message=?, message_count=message_count+1, updated_at=? WHERE session_id=?",
        (title, last_message, datetime.now().isoformat(), session_id)
    )
    conn.commit()


def save_message(session_id: str, role: str, content: str, msg_type: str = "text", metadata: dict = None) -> int:
    conn = _get_conn()
    cur = conn.execute(
        "INSERT INTO messages (session_id, role, content, msg_type, metadata, created_at) VALUES (?,?,?,?,?,?)",
        (session_id, role, content, msg_type, json.dumps(metadata or {}, ensure_ascii=False, default=_json_default), datetime.now().isoformat())
    )
    conn.commit()
    return cur.lastrowid


def get_messages(session_id: str) -> List[dict]:
    conn = _get_conn()
    rows = conn.execute(
        "SELECT * FROM messages WHERE session_id=? ORDER BY id ASC",
        (session_id,)
    ).fetchall()
    result = []
    for r in rows:
        d = dict(r)
        try:
            d["metadata"] = json.loads(d.get("metadata", "{}"))
        except Exception:
            d["metadata"] = {}
        result.append(d)
    return result


def update_message_feedback(message_id: int, feedback: str):
    conn = _get_conn()
    conn.execute("UPDATE messages SET feedback=? WHERE id=?", (feedback, message_id))
    conn.commit()


# ---------- User Profile ----------

def get_profile(user_id: str = "default") -> dict:
    conn = _get_conn()
    row = conn.execute("SELECT * FROM user_profile WHERE user_id=?", (user_id,)).fetchone()
    if not row:
        return {}
    d = dict(row)
    d["top_tables"] = json.loads(d.get("top_tables", "[]"))
    d["top_indicators"] = json.loads(d.get("top_indicators", "[]"))
    d["top_dimensions"] = json.loads(d.get("top_dimensions", "[]"))
    d["common_errors"] = json.loads(d.get("common_errors", "[]"))
    d["satisfaction_rate"] = round(
        d["satisfaction_count"] / max(d["total_feedback_count"], 1) * 100, 1
    )
    return d


def increment_query_count(user_id: str = "default"):
    conn = _get_conn()
    conn.execute("UPDATE user_profile SET total_queries=total_queries+1, last_active=? WHERE user_id=?",
                 (datetime.now().isoformat(), user_id))
    conn.commit()


def record_feedback(user_id: str, rating: str):
    conn = _get_conn()
    if rating == "positive":
        conn.execute("UPDATE user_profile SET total_feedback_count=total_feedback_count+1, satisfaction_count=satisfaction_count+1 WHERE user_id=?",
                     (user_id,))
    else:
        conn.execute("UPDATE user_profile SET total_feedback_count=total_feedback_count+1 WHERE user_id=?",
                     (user_id,))
    conn.commit()


def increment_contributed_indicator(user_id: str = "default"):
    conn = _get_conn()
    conn.execute("UPDATE user_profile SET contributed_indicators=contributed_indicators+1 WHERE user_id=?",
                 (user_id,))
    conn.commit()


def increment_contributed_fewshot(user_id: str = "default"):
    conn = _get_conn()
    conn.execute("UPDATE user_profile SET contributed_fewshots=contributed_fewshots+1 WHERE user_id=?",
                 (user_id,))
    conn.commit()


def reset_profile(user_id: str = "default"):
    conn = _get_conn()
    conn.execute("DELETE FROM user_profile WHERE user_id=?", (user_id,))
    conn.execute("INSERT INTO user_profile (user_id) VALUES (?)", (user_id,))
    conn.commit()
