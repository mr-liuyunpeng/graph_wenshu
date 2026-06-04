"""对话路由：会话管理 + SSE 流式对话"""
import os
import sys
import json
import traceback
import uuid
import re
import time
from decimal import Decimal
from fastapi import APIRouter, Request
from fastapi.responses import StreamingResponse
from google.adk.sessions import DatabaseSessionService
from google.adk.sessions.base_session_service import BaseSessionService
from google.adk.sessions.database_session_service import StorageEvent, StorageSession
from sqlalchemy import delete, select

from utility.logger.logger import logger

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from api.models import ChatSendRequest, ApiResponse
from api.db import (
    create_conversation, get_conversations, get_messages,
    save_message, update_conversation_title, update_message_feedback,
    increment_query_count, record_feedback, build_user_memory_summary,
    record_profile_signal, get_user_config,
)
from api.deps import get_llm_config, get_current_user_id
from config.conf import setting

router = APIRouter()

AGENT_CACHE = {}

# 全局 ADK DatabaseSessionService（跨请求/重启持久化上下文）
_db_session_service = None


def _session_max_events() -> int:
    value = os.getenv("SESSION_MAX_EVENTS") or os.getenv("ADK_SESSION_MAX_EVENTS") or getattr(setting, "SESSION_MAX_EVENTS", 6)
    try:
        return max(1, int(value))
    except Exception:
        return 6


class FilteredSessionService(DatabaseSessionService):
    """Persist only compact conversational events for ADK session replay."""

    def __init__(self, *args, max_events: int = None, **kwargs):
        super().__init__(*args, **kwargs)
        self.max_events = max_events or _session_max_events()

    async def append_event(self, session, event):
        if getattr(event, "partial", False):
            return event

        if self._should_skip_event(event):
            return await self._apply_state_without_persisting_event(session, event)

        appended_event = await super().append_event(session, event)
        await self._trim_old_events(session)
        return appended_event

    def _should_skip_event(self, event) -> bool:
        return (
            self._has_react_thought(event)
            or self._has_tool_call(event)
            or self._has_tool_response(event)
        )

    def _has_react_thought(self, event) -> bool:
        content = getattr(event, "content", None)
        parts = getattr(content, "parts", None) or []
        if any(getattr(part, "thought", False) for part in parts):
            return True
        react_tags = ("/*PLANNING*/", "/*REASONING*/", "/*ACTION*/", "/*REPLANNING*/")
        for part in parts:
            text = getattr(part, "text", None)
            if text and any(tag in text.upper() for tag in react_tags):
                return True
        return False

    def _has_tool_call(self, event) -> bool:
        try:
            if event.get_function_calls():
                return True
        except Exception:
            pass
        content = getattr(event, "content", None)
        return any(
            getattr(part, "function_call", None)
            for part in (getattr(content, "parts", None) or [])
        )

    def _has_tool_response(self, event) -> bool:
        try:
            if event.get_function_responses():
                return True
        except Exception:
            pass
        content = getattr(event, "content", None)
        return any(
            getattr(part, "function_response", None)
            for part in (getattr(content, "parts", None) or [])
        )

    async def _apply_state_without_persisting_event(self, session, event):
        if self._has_tool_call(event) or self._has_tool_response(event):
            runtime_event = await BaseSessionService.append_event(self, session=session, event=event)
            await self._persist_state_delta(session, runtime_event)
            return runtime_event

        event = self._trim_temp_delta_state(event)
        self._update_session_state(session, event)
        await self._persist_state_delta(session, event)
        return event

    async def _persist_state_delta(self, session, event):
        if not event.actions or not event.actions.state_delta:
            return
        async with self.database_session_factory() as sql_session:
            storage_session = await sql_session.get(
                StorageSession,
                (session.app_name, session.user_id, session.id),
            )
            if storage_session:
                storage_session.state = storage_session.state | dict(session.state)
                await sql_session.commit()
                await sql_session.refresh(storage_session)
                session.last_update_time = storage_session.update_timestamp_tz

    async def _trim_old_events(self, session):
        if self.max_events <= 0:
            return
        async with self.database_session_factory() as sql_session:
            result = await sql_session.execute(
                select(StorageEvent.id)
                .where(
                    StorageEvent.app_name == session.app_name,
                    StorageEvent.user_id == session.user_id,
                    StorageEvent.session_id == session.id,
                )
                .order_by(StorageEvent.timestamp.desc())
            )
            event_ids = list(result.scalars().all())
            stale_ids = event_ids[self.max_events:]
            if stale_ids:
                await sql_session.execute(
                    delete(StorageEvent).where(
                        StorageEvent.app_name == session.app_name,
                        StorageEvent.user_id == session.user_id,
                        StorageEvent.session_id == session.id,
                        StorageEvent.id.in_(stale_ids),
                    )
                )
                await sql_session.commit()

WORKFLOW_DEFAULT_STATE = {
    "graph_info": "",
    "sql_plan": "",
    "query_result": "",
    "sql": "",
    "error": "",
    "plot_metadata": "",
    "database_data": "",
    "plot_data": "",
    "query_summary": "",
    "sql_query_success": "",
    "sql_plan_retry_count": 0,
    "sql_executor_retry_reason": "",
    "route_task": "",
    "route_reason": "",
    "route_decision": {},
    "previous_sql": "",
    "previous_sql_plan": "",
    "previous_query_result": "",
    "previous_database_data": "",
    "previous_plot_metadata": "",
    "previous_graph_info": "",
    "user_memory": "",
    "user_id": "",
}


def _ensure_workflow_state(session):
    if not session or not hasattr(session, "state"):
        return
    if session.state is None:
        session.state = {}
    for key, default_value in WORKFLOW_DEFAULT_STATE.items():
        session.state.setdefault(key, default_value)
    session.state.pop("embedding_config", None)


def _get_db_session_service():
    global _db_session_service
    if _db_session_service is None:
        # 项目根目录：my_agent/api/chat_routes.py -> 向上三级
        project_root = os.path.dirname(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        )
        db_dir = os.path.join(project_root, "data")
        os.makedirs(db_dir, exist_ok=True)
        db_path = os.path.join(db_dir, "sessions.db")
        # SQLAlchemy SQLite URL：三个斜杠后接绝对路径（Windows 路径统一使用 / 分隔）
        db_url = f"sqlite+aiosqlite:///{db_path.replace(os.sep, '/')}"
        _db_session_service = FilteredSessionService(db_url=db_url)
        print("db_url", db_url)
        # 开启 WAL 模式：提升并发写入性能，避免长时间 SSE 连接时 database is locked
        try:
            import sqlite3
            with sqlite3.connect(db_path) as conn:
                conn.execute("PRAGMA journal_mode=WAL;")
        except Exception:
            traceback.print_exc()
    return _db_session_service


def _json_default(value):
    if isinstance(value, Decimal):
        return int(value) if value == value.to_integral_value() else float(value)
    return str(value)


def _sse(payload):
    return f"data: {json.dumps(payload, ensure_ascii=False, default=_json_default)}\n\n"


def _parse_json_like(value):
    if not value:
        return None
    if isinstance(value, (dict, list)):
        return value
    if not isinstance(value, str):
        return None

    text = value.strip()
    if "```" in text:
        parts = text.split("```")
        for part in parts:
            candidate = part.strip()
            if candidate.startswith("json"):
                candidate = candidate[4:].strip()
            if candidate.startswith("{") or candidate.startswith("["):
                try:
                    return json.loads(candidate)
                except Exception:
                    pass

    start_candidates = [idx for idx in [text.find("{"), text.find("[")] if idx >= 0]
    if start_candidates:
        start = min(start_candidates)
        end = max(text.rfind("}"), text.rfind("]"))
        if end > start:
            try:
                return json.loads(text[start:end + 1])
            except Exception:
                pass

    try:
        return json.loads(text)
    except Exception:
        return None


def _extract_final_answer(text):
    if not text:
        return ""
    if not isinstance(text, str):
        return str(text)
    match = re.search(r"/?\*?\s*FINAL_ANSWER\s*\*?/?", text)
    if match:
        final_text = text[match.end():].strip()
        return final_text or text[:match.start()].strip()
    return text.strip()


def _clean_process_tags(text):
    """Remove Plan/ReAct control tags before rendering markdown in the UI."""
    if not text:
        return ""
    if not isinstance(text, str):
        text = str(text)

    cleaned = _extract_final_answer(text)
    cleaned = re.sub(
        r"/?\*?\s*(PLANNING|PLANNIG|REPLANNING|ACTION|REASONING|REASIN|FINAL_ANSWER|RSO)\s*\*?/?",
        "",
        cleaned,
        flags=re.IGNORECASE,
    )
    return cleaned.strip()


def _normalize_query_result(data):
    parsed = _parse_json_like(data)
    if parsed is None:
        parsed = data

    rows = []
    if isinstance(parsed, list):
        rows = [row for row in parsed if isinstance(row, dict)]
    elif isinstance(parsed, dict):
        if isinstance(parsed.get("rows"), list):
            rows = [row for row in parsed["rows"] if isinstance(row, dict)]
        elif isinstance(parsed.get("data"), list):
            rows = [row for row in parsed["data"] if isinstance(row, dict)]

    if not rows:
        return None

    columns = []
    for row in rows:
        for key in row.keys():
            if key not in columns:
                columns.append(key)

    return {
        "columns": columns,
        "rows": rows,
        "rowCount": len(rows),
    }


def _query_result_to_markdown(result):
    if not result:
        return ""
    columns = result.get("columns") or []
    rows = result.get("rows") or []
    if not columns or not rows:
        return ""

    def fmt(value):
        if value is None:
            return ""
        return str(value).replace("|", "\\|").replace("\n", " ")

    lines = [
        "## 查询数据",
        "",
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join(["---"] * len(columns)) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(fmt(row.get(column)) for column in columns) + " |")
    return "\n".join(lines)


def _extract_profile_signals(final_state: dict) -> dict:
    graph_info = _parse_json_like(final_state.get("graph_info", "")) or {}
    if not isinstance(graph_info, dict):
        graph_info = {}

    table_names = set()
    for table in graph_info.get("tables") or []:
        if isinstance(table, dict) and table.get("table_name"):
            table_names.add(table["table_name"])
    for column in graph_info.get("columns") or []:
        if isinstance(column, dict) and column.get("table_name"):
            table_names.add(column["table_name"])

    indicators = [
        item.get("name")
        for item in (graph_info.get("indicators") or [])
        if isinstance(item, dict) and item.get("name")
    ]

    dimensions = []
    plot_metadata = _parse_json_like(final_state.get("plot_metadata", "")) or {}
    if isinstance(plot_metadata, dict):
        for key in ("x_axis", "xAxis", "group_axis", "groupAxis"):
            value = plot_metadata.get(key)
            if value:
                dimensions.append(str(value))

    query_text = ""
    try:
        for value in [
            final_state.get("route_reason", ""),
            final_state.get("sql_plan", ""),
            final_state.get("query_result", ""),
        ]:
            if value:
                query_text += f" {value}"
    except Exception:
        pass

    query_period = None
    period_match = re.search(r"(20\d{2}(?:年|[-/])?\s*(?:Q[1-4]|第[一二三四]季度|[01]?\d月)?)", query_text)
    if period_match:
        query_period = period_match.group(1).strip()

    return {
        "tables": list(table_names),
        "indicators": indicators,
        "dimensions": dimensions,
        "query_period": query_period,
        "error_type": "SQL执行错误" if final_state.get("error") else None,
    }


def _get_or_create_agent(llm_config: dict = None, db_config: dict = None):
    from agents.sql_agent import SQLGenerateSearchAgent
    from tools.database_tool import DatabaseConnector
    from tools.neo4j_tool import Neo4jConnector
    from config.conf import setting

    cache_key = json.dumps(
        {"llm": llm_config or {}, "db": db_config or {}},
        sort_keys=True,
    )
    if cache_key not in AGENT_CACHE:
        db = DatabaseConnector(db_config)
        db.connect()
        neo4j = Neo4jConnector({
            "uri": setting.DEFAULT_NEO4J_URI,
            "username": setting.DEFAULT_NEO4J_USERNAME,
            "password": setting.DEFAULT_NEO4J_PASSWORD,
            "database": setting.DEFAULT_NEO4J_DATABASE,
        })
        neo4j.connect()
        agent = SQLGenerateSearchAgent(
            db_connector=db,
            neo4j_connector=neo4j,
            llm_config=llm_config or get_llm_config(),
            use_loop_agent=True,
        )
        AGENT_CACHE[cache_key] = agent
    return AGENT_CACHE[cache_key]


@router.post("/new")
async def chat_new(request: Request):
    uid = get_current_user_id(request)
    session_id = f"session_{uuid.uuid4().hex[:12]}"
    create_conversation(session_id, uid)
    return {"sessionId": session_id}


@router.get("/history")
async def chat_history(request: Request):
    uid = get_current_user_id(request)
    convs = get_conversations(uid)
    return ApiResponse(success=True, data=[
        {
            "id": str(c["id"]),
            "sessionId": c["session_id"],
            "title": c["title"],
            "lastMessage": c["last_message"],
            "messageCount": c["message_count"],
            "updatedAt": c["updated_at"],
        }
        for c in convs
    ])


@router.get("/messages/{session_id}")
async def chat_messages(session_id: str):
    msgs = get_messages(session_id)
    return ApiResponse(success=True, data=[
        {
            "id": str(m["id"]),
            "role": m["role"],
            "content": m["content"],
            "type": m["msg_type"],
            "metadata": m.get("metadata", {}),
            "timestamp": m["created_at"],
        }
        for m in msgs
    ])


@router.post("/send")
async def chat_send(payload: ChatSendRequest, request: Request):
    uid = get_current_user_id(request)
    user_config = get_user_config(uid)
    llm_config = get_llm_config(user_config)

    save_message(payload.session_id, "user", payload.query, "text")
    update_conversation_title(
        payload.session_id,
        payload.query[:30] + ("..." if len(payload.query) > 30 else ""),
        payload.query[:80],
    )
    increment_query_count(uid)

    async def event_stream():
        thinking_accumulated = ""
        final_text_accumulated = ""  # /*FINAL_ANSWER*/ 后的正文（不进入 thinking）
        assistant_msg_id = None
        thinking_msg_id = None
        sent_sql = False       # 是否已发送过 sql 事件
        sent_data = False      # 是否已发送过 query_data 事件
        sent_plot = False      # 是否已发送过 plot 事件
        tag_star_buf = {}      # author → 缓冲文本，等待 /* 标签确认（≥15 字符后冲刷）
        tool_calls = []        # 工具调用记录，用于前端面板展示
        tool_id_counter = 0    # 工具调用 ID 自增

        def _tool_panel_update():
            """发送当前工具调用状态快照"""
            def _fmt_tool(t):
                # 创建副本并确保 JSON 序列化兼容，移除 None 字段
                tc = dict(t)
                for key in ('startTime', 'endTime'):
                    if tc.get(key) is None:
                        tc.pop(key, None)
                return tc
            return _sse({'type': 'tool_panel', 'tools': [_fmt_tool(t) for t in tool_calls]})

        def _normalize_tool_name(tool_name: str):
            name = str(tool_name or "")
            if name.startswith("functions."):
                name = name[len("functions."):]
            parts = [part for part in name.split(".") if part]
            if len(parts) >= 2 and parts[-1] == parts[-2]:
                return parts[-1]
            return name

        def _find_running_tool(tool_name: str):
            """找到最后一个运行中的指定工具"""
            normalized = _normalize_tool_name(tool_name)
            for tc in reversed(tool_calls):
                if tc.get('status') == 'running' and _normalize_tool_name(tc.get('name')) == normalized:
                    return tc
            return None

        def _mark_tool_done(tool_name: str, *, success: bool = True, result=None):
            """标记工具执行完成或失败"""
            tc = _find_running_tool(tool_name)
            if tc:
                tc['status'] = 'completed' if success else 'failed'
                tc['endTime'] = time.time()
                if result is not None:
                    tc['result'] = result
                return True
            return False
            # 未找到对应 running 工具 → 补偿性追加记录
            return False

        def _parse_tool_response(fr):
            resp_data = None
            success = True
            try:
                raw = getattr(fr, 'response', None)
                if isinstance(raw, dict):
                    success = raw.get('success', True) is not False and not raw.get('error')
                    resp_data = raw.get('data') or raw.get('display_text') or raw.get('error') or str(raw)[:300]
                elif isinstance(raw, str):
                    try:
                        d = json.loads(raw)
                        success = d.get('success', True) is not False and not d.get('error')
                        resp_data = d.get('data') or d.get('display_text') or d.get('error') or str(d)[:300]
                    except Exception:
                        resp_data = raw[:300]
                else:
                    resp_data = str(raw)[:300] if raw is not None else ''
            except Exception as resp_err:
                success = False
                resp_data = f"解析失败: {resp_err}"
            return success, resp_data

        def _upsert_tool_done(tool_name: str, *, success: bool = True, result=None):
            found = _mark_tool_done(tool_name, success=success, result=result)
            if not found:
                nonlocal tool_id_counter
                tool_id_counter += 1
                tool_calls.append({
                    'id': f'tool_{tool_id_counter}',
                    'name': _normalize_tool_name(tool_name),
                    'status': 'completed' if success else 'failed',
                    'startTime': time.time(),
                    'endTime': time.time(),
                    'result': result,
                })

        def _finish_running_tools(*, success: bool = True, result: str = "调用结束"):
            changed = False
            for tc in tool_calls:
                if tc.get('status') == 'running':
                    tc['status'] = 'completed' if success else 'failed'
                    tc['endTime'] = time.time()
                    tc['result'] = result
                    changed = True
            return changed

        yield _sse({'type': 'status', 'content': 'started'})

        try:
            agent = _get_or_create_agent(llm_config, user_config.get("db"))

            from google.adk.runners import Runner
            from google.adk.agents import RunConfig
            from google.adk.agents.run_config import StreamingMode
            from google.genai import types

            session_service = _get_db_session_service()
            runner = Runner(
                agent=agent._adk_agent,
                app_name="sql_query",
                session_service=session_service
            )

            adk_session_id = payload.session_id
            # get-first：已存在的 session 直接复用，首次对话才创建
            session = await session_service.get_session(
                app_name="sql_query",
                user_id=uid,
                session_id=adk_session_id
            )
            if not session:
                session = await session_service.create_session(
                    app_name="sql_query",
                    user_id=uid,
                    session_id=adk_session_id,
                    state=dict(WORKFLOW_DEFAULT_STATE),
                )
            _ensure_workflow_state(session)
            session.state["user_id"] = uid
            session.state["user_memory"] = build_user_memory_summary(user_id=uid)

            run_config = RunConfig()
            run_config.streaming_mode = StreamingMode.SSE

            async for event in runner.run_async(
                user_id=uid, session_id=adk_session_id,
                new_message=types.Content(role="user", parts=[types.Part(text=payload.query)]),
                run_config=run_config
            ):
                if event.partial is False:
                    logger.info(event)
                author = getattr(event, 'author', '')
                handled_tool_responses = set()

                if hasattr(event, 'content') and event.content and event.content.parts:
                    for part in event.content.parts:
                        # ── 工具调用 ──
                        if hasattr(part, 'function_call') and part.function_call:
                            fc = part.function_call
                            tool_id_counter += 1
                            tool_info = {
                                'id': f'tool_{tool_id_counter}',
                                'name': fc.name,
                                'args': fc.args,
                                'status': 'running',
                                'startTime': time.time(),
                            }
                            tool_calls.append(tool_info)
                            yield _sse({'type': 'tool_call', 'content': fc.name, 'args': fc.args})
                            yield _tool_panel_update()
                            continue
                        if hasattr(part, 'function_response') and part.function_response:
                            fr = part.function_response
                            tool_name = getattr(fr, 'name', '')
                            success, resp_data = _parse_tool_response(fr)
                            _upsert_tool_done(tool_name, success=success, result=resp_data)
                            handled_tool_responses.add(_normalize_tool_name(tool_name))
                            yield _sse({
                                'type': 'tool_result',
                                'content': f'{tool_name} {"完成" if success else "失败"}',
                                'tool': tool_name,
                                'data': resp_data,
                            })
                            yield _tool_panel_update()
                            continue
                        # ── 思考过程 ──
                        if hasattr(part, 'text') and part.text and event.partial is True:
                            try:
                                if author == 'PlotGenerator':
                                    continue
                                text = part.text
                                if "/*" in text or "/*" in tag_star_buf.get(author, ''):
                                    # 检测到 /* 或正在缓冲 → 累积直到有 ≥15 字符确认标签
                                    buf = tag_star_buf.get(author, '') + text
                                    star_idx = buf.find('/*')
                                    if star_idx >= 0 and len(buf) - star_idx >= 15:
                                        # 标签已完整可确认，冲刷缓冲区
                                        match = re.search(r"/\*PLANNING\*/|/\*ACTION\*/|/\*REASONING\*/|/\*REPLANNING\*/|/\*FINAL_ANSWER\*/", buf)
                                        if match:
                                            key_word = match[0]
                                            match_start = match.start()
                                            match_end = match.end()

                                            # 标签前面的正文 → 立刻 flush，不再残留到下一轮
                                            pre_text = buf[:match_start].strip()
                                            if pre_text:
                                                thinking_accumulated += pre_text
                                                yield _sse({'type': 'thinking', 'content': pre_text})

                                            # 标签本身 → 发出（保留原有行为）
                                            thinking_accumulated += key_word
                                            yield _sse({'type': 'thinking', 'content': key_word})

                                            # 标签尾部之后的新内容 → 放入 buffer，而不是 re.sub 残留整段
                                            tag_star_buf[author] = buf[match_end:]
                                        else:
                                            thinking_accumulated += buf
                                            yield _sse({'type': 'thinking', 'content': buf})
                                            tag_star_buf[author] = ""
                                        continue
                                    # 还不够 15 字符，继续缓冲
                                    tag_star_buf[author] = buf
                                    continue

                                if tag_star_buf.get(author):
                                    text = tag_star_buf.get(author) + text
                                    thinking_accumulated += text
                                    yield _sse({'type': 'thinking', 'content': text})
                                    tag_star_buf[author] = ""
                                else:
                                    thinking_accumulated += text
                                    yield _sse({'type': 'thinking', 'content': text})
                                final_text_accumulated += text
                            except:
                                traceback.print_exc()

                        # # ── 普通文本（非 thought 的文本 → /*FINAL_ANSWER*/ 后的正文）
                        # if getattr(part, 'thought', False) and part.text:
                        #     # 基于作者累计文本去重，防止分片或前后空白导致重复
                        #     curr = visible_author_output.get(author, '')
                        #     candidate = curr + part.text
                        #     full_hash = hash(candidate)
                        #     if full_hash not in processed_content_hashes:
                        #         thinking_accumulated += part.text
                        #         print(f"[================THINKING===============] {part.text}")
                        #         yield _sse({'type': 'thinking', 'content': part.text})
                        #         processed_content_hashes.add(full_hash)
                        #         visible_author_output[author] = candidate
                        #     continue

                # ── 工具执行结果 ──
                if hasattr(event, 'function_response') and event.function_response:
                    fr = event.function_response
                    tool_name = getattr(fr, 'name', '')
                    if _normalize_tool_name(tool_name) in handled_tool_responses:
                        continue

                    # ── 解析工具返回值 ──
                    resp_data = None
                    success = True
                    try:
                        raw = getattr(fr, 'response', None)
                        if isinstance(raw, dict):
                            resp_data = raw.get('data') or raw.get('display_text', str(raw)[:300])
                        elif isinstance(raw, str):
                            try:
                                d = json.loads(raw)
                                resp_data = d.get('data') or d.get('display_text', str(d)[:300])
                            except:
                                resp_data = str(raw)[:300]
                        else:
                            resp_data = str(raw)[:300] if raw is not None else ''
                    except Exception as resp_err:
                        success = False
                        resp_data = f"解析失败: {resp_err}"

                    # 标记工具完成（成功或失败）
                    found = _mark_tool_done(tool_name, success=success, result=resp_data)

                    # 兜底：如果 running 记录找不到了，补偿追加一条
                    if not found:
                        tool_id_counter += 1
                        tool_calls.append({
                            'id': f'tool_{tool_id_counter}',
                            'name': tool_name,
                            'status': 'completed' if success else 'failed',
                            'startTime': time.time(),
                            'endTime': time.time(),
                            'result': resp_data,
                        })

                    yield _sse({
                        'type': 'tool_result',
                        'content': f'{tool_name} {"完成" if success else "失败"}',
                        'tool': tool_name,
                        'data': resp_data
                    })
                    yield _tool_panel_update()

                # ── 实时状态检测：SQL / 数据一旦就绪立即推送 ──
                if hasattr(event, 'actions') and event.actions and hasattr(event.actions, 'state_delta'):
                    delta = event.actions.state_delta
                    delta_route_name = None
                    if isinstance(delta.get('kimi_tool_compat'), dict):
                        compat = delta.get('kimi_tool_compat') or {}
                        tool_name = compat.get('tool') or 'tool'
                        success = compat.get('success', True) is not False
                        _upsert_tool_done(
                            tool_name,
                            success=success,
                            result='兼容层执行完成' if success else delta.get('kimi_tool_compat_error', '兼容层执行失败'),
                        )
                        yield _tool_panel_update()
                    if delta.get('kimi_tool_compat_error'):
                        _upsert_tool_done('tool', success=False, result=delta.get('kimi_tool_compat_error'))
                        yield _tool_panel_update()
                    if delta.get('route_decision'):
                        route_decision = delta.get('route_decision')
                        delta_route_name = route_decision.get('route') if isinstance(route_decision, dict) else str(route_decision)
                        yield _sse({
                            'type': 'status',
                            'content': f'route:{delta_route_name}',
                            'route': route_decision,
                        })
                        if delta_route_name == "PLOT_ONLY":
                            sent_sql = True
                            sent_data = True
                    skip_delta_cards = delta_route_name == "PLOT_ONLY"
                    if not skip_delta_cards and not sent_sql and delta.get('sql'):
                        sent_sql = True
                        yield _sse({'type': 'sql', 'content': delta['sql']})
                    if not skip_delta_cards and not sent_data and (delta.get('database_data') or delta.get('query_result')):
                        current_sql_success = delta.get('sql_query_success', session.state.get('sql_query_success', ''))
                        if delta.get('query_result') and str(current_sql_success).lower() == 'false':
                            continue
                        sent_data = True
                        dd = delta.get('database_data', '')
                        qr = delta.get('query_result', '')
                        summary = delta.get('query_summary') or ''
                        if dd:
                            normalized = _normalize_query_result(dd)
                            if normalized:
                                yield _sse({'type': 'query_data', 'content': '', 'queryResult': normalized, 'summary': summary})
                        elif qr:
                            cleaned = _clean_process_tags(qr)
                            if cleaned:
                                yield _sse({'type': 'query_result', 'content': cleaned, 'summary': summary})

            # ======== Agent 完成 → 最终卡片 ========
            final_session = await session_service.get_session(
                app_name="sql_query", user_id=uid, session_id=adk_session_id,
            )
            final_state = final_session.state if final_session else {}

            if tool_calls and any(tc.get('status') == 'running' for tc in tool_calls):
                finish_success = not bool(final_state.get("error"))
                _finish_running_tools(
                    success=finish_success,
                    result="调用结束" if finish_success else str(final_state.get("error")),
                )
                yield _tool_panel_update()

            sql = final_state.get("sql", "")
            query_result = final_state.get("query_result", "")
            database_data = final_state.get("database_data", "")
            plot_metadata = final_state.get("plot_metadata", "")
            plot_data = final_state.get("plot_data", "")
            query_summary = final_state.get("query_summary", "")
            route_task = final_state.get("route_task", "")
            skip_sql_data_cards = route_task == "PLOT_ONLY"

            try:
                record_profile_signal(uid, **_extract_profile_signals(final_state))
            except Exception:
                traceback.print_exc()

            # 卡片1: SQL 语句（仅当流式阶段未发送）
            if sql and not sent_sql and not skip_sql_data_cards:
                yield _sse({'type': 'sql', 'content': sql})

            # 数据卡片：优先 database_data（工具直接输出）
            if not sent_data and not skip_sql_data_cards:
                has_data = False
                if database_data:
                    normalized = _normalize_query_result(database_data)
                    if normalized:
                        yield _sse({'type': 'query_data', 'content': '', 'queryResult': normalized, 'summary': query_summary})
                        has_data = True
                        sent_data = True
                if not has_data:
                    clean_result = _clean_process_tags(query_result) or query_summary
                    if clean_result:
                        yield _sse({'type': 'query_result', 'content': clean_result, 'summary': query_summary})
                        sent_data = True

            # 卡片3: 图表
            if not sent_plot:
                plot_payload = {}
                if plot_metadata:
                    pm = _parse_json_like(plot_metadata)
                    if pm:
                        plot_payload["metadata"] = pm
                    else:
                        plot_payload["metadataRaw"] = str(plot_metadata)
                if database_data:
                    dd = _parse_json_like(database_data)
                    if dd is not None:
                        plot_payload["data"] = dd
                    else:
                        plot_payload["rawData"] = str(database_data)[:2000]
                if plot_data:
                    pd = _parse_json_like(plot_data)
                    if pd:
                        plot_payload["plotData"] = pd
                if plot_payload:
                    sent_plot = True
                    yield _sse({'type': 'plot', 'content': '', **plot_payload})

            # 组装结构化元数据，供历史会话复现卡片渲染
            assistant_metadata = {}
            if sql and not skip_sql_data_cards:
                assistant_metadata['sqlContent'] = sql
            if sent_data and not skip_sql_data_cards:
                if query_summary:
                    assistant_metadata['querySummary'] = query_summary
                # 提取最后规范化结果：复用 _normalize_query_result 逻辑
                normalized_final = None
                if database_data:
                    normalized_final = _normalize_query_result(database_data)
                elif query_result:
                    clean = _clean_process_tags(query_result)
                    if clean:
                        normalized_final = _normalize_query_result(clean)
                if normalized_final:
                    assistant_metadata['queryResult'] = normalized_final
            if sent_plot and 'plot_payload' in locals() and plot_payload:
                assistant_metadata['plotData'] = plot_payload
            elif not sent_plot:
                plot_payload = {}
                if plot_metadata:
                    pm = _parse_json_like(plot_metadata)
                    if pm:
                        plot_payload['metadata'] = pm
                    else:
                        plot_payload['metadataRaw'] = str(plot_metadata)
                if database_data:
                    dd = _parse_json_like(database_data)
                    if dd is not None:
                        plot_payload['data'] = dd
                    else:
                        plot_payload['rawData'] = str(database_data)[:2000]
                if plot_data:
                    pd = _parse_json_like(plot_data)
                    if pd:
                        plot_payload['plotData'] = pd
                if plot_payload:
                    assistant_metadata['plotData'] = plot_payload

            # 保存工具调用快照（供历史会话复现 tool_panel）
            if tool_calls:
                import copy
                tool_snapshot = copy.deepcopy(tool_calls)
                for tc in tool_snapshot:
                    # 移除函数引用等不可序列化对象，确保 JSON 安全
                    tc.pop('callable', None)
                    # 秒级时间戳转毫秒整数，适配前端
                    for key in ('startTime', 'endTime'):
                        v = tc.get(key)
                        if isinstance(v, float):
                            tc[key] = int(v * 1000)
                        elif v is None:
                            tc.pop(key, None)
                assistant_metadata['toolCalls'] = tool_snapshot

            # 保存思考过程
            if thinking_accumulated.strip():
                thinking_msg_id = save_message(
                    payload.session_id, "assistant",
                    thinking_accumulated.strip(), "thinking", {}
                )

            # 保存最终助手消息（结构化元数据留在 metadata 中，content 保持纯文本用于降级兼容）
            display_text = _clean_process_tags(final_text_accumulated) if final_text_accumulated else ""
            accumulated_sql = "" if skip_sql_data_cards else sql
            accumulated_text = "\n".join(filter(None, [display_text or "", accumulated_sql]))
            assistant_msg_id = save_message(
                payload.session_id, "assistant",
                accumulated_text or "查询完成", "result_card", assistant_metadata
            )

        except Exception as e:
            # Agent 整体异常 → 所有运行中的工具标记为失败
            for tc in tool_calls:
                if tc.get('status') == 'running':
                    tc['status'] = 'failed'
                    tc['endTime'] = time.time()
                    tc['result'] = f'中断: {e}'
            if tool_calls:
                yield _tool_panel_update()

            yield _sse({'type': 'error', 'content': f'运行错误: {str(e)}'})
            if not assistant_msg_id:
                save_message(payload.session_id, "assistant", f"错误: {e}", "text", {})

        yield _sse({'type': 'done', 'content': '', 'messageId': assistant_msg_id, 'thinkingMessageId': thinking_msg_id})

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        }
    )


@router.post("/feedback")
async def chat_feedback(request: Request):
    try:
        uid = get_current_user_id(request)
        body = await request.json()
        message_id = body.get("message_id", "")
        rating = body.get("rating", "")

        if message_id:
            update_message_feedback(int(message_id), rating)

        record_feedback(uid, rating)

        return ApiResponse(success=True, data={"saved": True})
    except Exception as e:
        return ApiResponse(success=False, error=str(e))
