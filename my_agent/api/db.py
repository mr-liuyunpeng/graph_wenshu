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
            memory_items TEXT DEFAULT '[]',
            memory_summary TEXT DEFAULT '',
            last_active TEXT
        );
    """)
    conn.commit()

    # 迁移：给旧版 messages 表添加 metadata 列（若不存在）
    _migrate_add_metadata_column()
    _migrate_user_profile_columns()


def _migrate_add_metadata_column():
    conn = _get_conn()
    try:
        cols = conn.execute("PRAGMA table_info(messages)").fetchall()
        if not any(c["name"] == "metadata" for c in cols):
            conn.execute("ALTER TABLE messages ADD COLUMN metadata TEXT DEFAULT '{}';")
            conn.commit()
    except Exception:
        pass


def _migrate_user_profile_columns():
    conn = _get_conn()
    try:
        cols = conn.execute("PRAGMA table_info(user_profile)").fetchall()
        names = {c["name"] for c in cols}
        migrations = {
            "top_dimensions": "ALTER TABLE user_profile ADD COLUMN top_dimensions TEXT DEFAULT '[]';",
            "query_period": "ALTER TABLE user_profile ADD COLUMN query_period TEXT DEFAULT '未知';",
            "memory_items": "ALTER TABLE user_profile ADD COLUMN memory_items TEXT DEFAULT '[]';",
            "memory_summary": "ALTER TABLE user_profile ADD COLUMN memory_summary TEXT DEFAULT '';",
        }
        for name, sql in migrations.items():
            if name not in names:
                conn.execute(sql)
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


def get_recent_conversation_context(user_id: str = "default", session_id: str = None, limit: int = 12) -> str:
    conn = _get_conn()
    target_session_id = session_id
    if not target_session_id:
        row = conn.execute(
            "SELECT session_id FROM conversations WHERE user_id=? ORDER BY updated_at DESC LIMIT 1",
            (user_id,),
        ).fetchone()
        target_session_id = row["session_id"] if row else None
    if not target_session_id:
        return ""

    rows = conn.execute(
        """
        SELECT role, content, msg_type, metadata, created_at
        FROM messages
        WHERE session_id=?
        ORDER BY id DESC
        LIMIT ?
        """,
        (target_session_id, limit),
    ).fetchall()
    rows = list(reversed(rows))
    parts = []
    for row in rows:
        role = row["role"]
        content = row["content"] or ""
        metadata_text = ""
        try:
            metadata = json.loads(row["metadata"] or "{}")
            sql = metadata.get("sqlContent") or ""
            query_result = metadata.get("queryResult") or {}
            if sql:
                metadata_text += f"\nSQL:\n{sql}"
            if query_result:
                metadata_text += f"\n结构化结果:\n{json.dumps(query_result, ensure_ascii=False, default=_json_default)[:3000]}"
        except Exception:
            pass
        if content or metadata_text:
            parts.append(f"[{role}]\n{content}{metadata_text}")
    return "\n\n".join(parts)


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
    d["memory_items"] = json.loads(d.get("memory_items", "[]"))
    d["satisfaction_rate"] = round(
        d["satisfaction_count"] / max(d["total_feedback_count"], 1) * 100, 1
    )
    return d


def _json_count_list_increment(items: list, names: list, key: str = "name", limit: int = 20) -> list:
    if not names:
        return items or []
    merged = {str(item.get(key)): dict(item) for item in (items or []) if item.get(key)}
    for name in names:
        if not name:
            continue
        item = merged.get(str(name), {key: str(name), "count": 0})
        item["count"] = int(item.get("count", 0)) + 1
        merged[str(name)] = item
    return sorted(merged.values(), key=lambda x: x.get("count", 0), reverse=True)[:limit]


def _json_string_list_merge(items: list, names: list, limit: int = 20) -> list:
    result = list(items or [])
    for name in names or []:
        if name and name not in result:
            result.append(name)
    return result[:limit]


def record_profile_signal(
        user_id: str = "default",
        tables: list = None,
        indicators: list = None,
        dimensions: list = None,
        query_period: str = None,
        error_type: str = None,
):
    conn = _get_conn()
    profile = get_profile(user_id) or {}
    top_tables = _json_count_list_increment(profile.get("top_tables", []), tables or [], "name")
    top_indicators = _json_count_list_increment(profile.get("top_indicators", []), indicators or [], "name")
    top_dimensions = _json_string_list_merge(profile.get("top_dimensions", []), dimensions or [])
    common_errors = _json_count_list_increment(profile.get("common_errors", []), [error_type] if error_type else [], "type")
    conn.execute(
        """
        UPDATE user_profile
        SET top_tables=?, top_indicators=?, top_dimensions=?, query_period=?, common_errors=?, last_active=?
        WHERE user_id=?
        """,
        (
            json.dumps(top_tables, ensure_ascii=False),
            json.dumps(top_indicators, ensure_ascii=False),
            json.dumps(top_dimensions, ensure_ascii=False),
            query_period or profile.get("query_period", "未知"),
            json.dumps(common_errors, ensure_ascii=False),
            datetime.now().isoformat(),
            user_id,
        ),
    )
    conn.commit()


def list_user_memories(user_id: str = "default") -> List[Dict[str, Any]]:
    profile = get_profile(user_id) or {}
    memories = profile.get("memory_items", [])
    return sorted(memories, key=lambda m: (not m.get("pinned", False), m.get("updatedAt", "")), reverse=False)


def add_user_memory(user_id: str, category: str, content: str, source: str = "manual", pinned: bool = False) -> Dict[str, Any]:
    conn = _get_conn()
    memories = list_user_memories(user_id)
    now = datetime.now().isoformat()
    item = {
        "id": f"mem_{uuid.uuid4().hex[:10]}",
        "category": category or "preference",
        "content": content.strip(),
        "source": source or "manual",
        "pinned": bool(pinned),
        "createdAt": now,
        "updatedAt": now,
    }
    memories.append(item)
    conn.execute(
        "UPDATE user_profile SET memory_items=?, memory_summary=?, last_active=? WHERE user_id=?",
        (
            json.dumps(memories, ensure_ascii=False, default=_json_default),
            build_user_memory_summary(memories),
            now,
            user_id,
        ),
    )
    conn.commit()
    return item


def update_user_memory(user_id: str, memory_id: str, updates: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    conn = _get_conn()
    memories = list_user_memories(user_id)
    now = datetime.now().isoformat()
    updated_item = None
    for item in memories:
        if item.get("id") == memory_id:
            for key in ["category", "content", "source", "pinned"]:
                if key in updates and updates[key] is not None:
                    item[key] = updates[key]
            item["updatedAt"] = now
            updated_item = item
            break
    if not updated_item:
        return None
    conn.execute(
        "UPDATE user_profile SET memory_items=?, memory_summary=?, last_active=? WHERE user_id=?",
        (
            json.dumps(memories, ensure_ascii=False, default=_json_default),
            build_user_memory_summary(memories),
            now,
            user_id,
        ),
    )
    conn.commit()
    return updated_item


def delete_user_memory(user_id: str, memory_id: str) -> bool:
    conn = _get_conn()
    memories = list_user_memories(user_id)
    next_memories = [m for m in memories if m.get("id") != memory_id]
    if len(next_memories) == len(memories):
        return False
    conn.execute(
        "UPDATE user_profile SET memory_items=?, memory_summary=?, last_active=? WHERE user_id=?",
        (
            json.dumps(next_memories, ensure_ascii=False, default=_json_default),
            build_user_memory_summary(next_memories),
            datetime.now().isoformat(),
            user_id,
        ),
    )
    conn.commit()
    return True


def build_user_memory_summary(memories: list = None, user_id: str = None) -> str:
    if memories is None and user_id:
        memories = list_user_memories(user_id)
    memories = memories or []
    pinned = [m for m in memories if m.get("pinned")]
    normal = [m for m in memories if not m.get("pinned")]
    ordered = pinned + normal
    lines = []
    for item in ordered[:20]:
        category = item.get("category", "memory")
        content = item.get("content", "")
        if content:
            lines.append(f"- [{category}] {content}")
    return "\n".join(lines)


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
