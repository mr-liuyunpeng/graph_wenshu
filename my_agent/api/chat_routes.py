"""对话路由：会话管理 + SSE 流式对话"""
import os
import sys
import json
import uuid
import re
from decimal import Decimal
from fastapi import APIRouter, Request
from fastapi.responses import StreamingResponse

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from api.models import ChatSendRequest, ApiResponse
from api.db import (
    create_conversation, get_conversations, get_messages,
    save_message, update_conversation_title, update_message_feedback,
    increment_query_count, record_feedback,
)
from api.deps import get_llm_config, get_current_user_id

router = APIRouter()

AGENT_CACHE = {}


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


PLAN_START_MARKER = "/*FINAL_ANSWER*/"


def _split_final_answer(author, text, buf, marker_seen):
    """缓冲区检测 /*FINAL_ANSWER*/ → 返回 (before, after_began)。
    before: 标记前的文本（空字符串表示已被缓冲）
    after_began: True 表示本次/之前已跨过标记，后续文本为 plan 正文。
    对所有 author 生效。"""
    if marker_seen.get(author):
        return text, True

    pending = buf.get(author, "") + text
    idx = pending.find(PLAN_START_MARKER)
    if idx >= 0:
        buf[author] = ""
        marker_seen[author] = True
        after = pending[idx + len(PLAN_START_MARKER):]
        return after, True

    keep = len(PLAN_START_MARKER) - 1
    if len(pending) <= keep:
        buf[author] = pending
        return "", False
    buf[author] = pending[-keep:]
    return pending[:-keep], False


def _get_or_create_agent(llm_config: dict = None):
    from agents.sql_agent import SQLGenerateSearchAgent
    from tools.database_tool import DatabaseConnector
    from tools.neo4j_tool import Neo4jConnector
    from config.conf import setting

    cache_key = json.dumps(llm_config or {}, sort_keys=True)
    if cache_key not in AGENT_CACHE:
        db = DatabaseConnector()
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
            "timestamp": m["created_at"],
        }
        for m in msgs
    ])


@router.post("/send")
async def chat_send(payload: ChatSendRequest, request: Request):
    uid = get_current_user_id(request)
    user_config = {}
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
        visible_author_output = {}
        processed_content_hashes = set()  # 防止重复内容
        sent_sql = False       # 是否已发送过 sql 事件
        sent_data = False      # 是否已发送过 query_data 事件
        sent_plot = False      # 是否已发送过 plot 事件

        yield _sse({'type': 'status', 'content': 'started'})

        try:
            agent = _get_or_create_agent(llm_config)

            from google.adk.runners import Runner
            from google.adk.sessions import InMemorySessionService
            from google.adk.agents import RunConfig
            from google.adk.agents.run_config import StreamingMode
            from google.genai import types

            session_service = InMemorySessionService()
            runner = Runner(
                agent=agent._adk_agent,
                app_name="sql_query",
                session_service=session_service,
            )

            initial_state = {
                "user_question": payload.query,
                "graph_info": "",
                "sql_plan": "",
                "query_result": "",
                "sql": "",
                "error": "",
                "plot_metadata": "",
                "database_data": "",
                "plot_data": "",
            }

            session = await session_service.create_session(
                app_name="sql_query",
                user_id="user",
                state=initial_state,
            )

            run_config = RunConfig()
            run_config.streaming_mode = StreamingMode.SSE

            async for event in runner.run_async(
                user_id="user", session_id=session.id,
                new_message=types.Content(role="user", parts=[types.Part(text=payload.query)]),
                run_config=run_config,
            ):
                author = getattr(event, 'author', '')

                if hasattr(event, 'content') and event.content and event.content.parts:
                    for part in event.content.parts:
                        # ── 思考过程 ──
                        if getattr(part, 'thought', False) and part.text:
                            # 基于作者累计文本去重，防止分片或前后空白导致重复
                            curr = visible_author_output.get(author, '')
                            candidate = curr + part.text
                            full_hash = hash(candidate)
                            if full_hash not in processed_content_hashes:
                                thinking_accumulated += part.text
                                yield _sse({'type': 'thinking', 'content': part.text})
                                processed_content_hashes.add(full_hash)
                                visible_author_output[author] = candidate
                            continue

                        # ── 工具调用 ──
                        if hasattr(part, 'function_call') and part.function_call:
                            fc = part.function_call
                            yield _sse({'type': 'tool_call', 'content': fc.name, 'args': fc.args})
                            continue

                        # ── 普通文本（非 thought 的文本 → /*FINAL_ANSWER*/ 后的正文）
                        if hasattr(part, 'text') and part.text:
                            if author == 'PlotGenerator':
                                continue

                            text = part.text

                            # 标签标记（PLANNING/REASONING/ACTION 等）→ 进入 thinking
                            if any(text.strip().startswith(m) for m in (
                                '/*PLANNING', '/*REPLANNING', '/*ACTION', '/*REASONING',
                                '/*REASIN', '/*PLANNIG', '/*RSO'
                            )):
                                curr = visible_author_output.get(author, '')
                                candidate = curr + text
                                full_hash = hash(candidate)
                                if full_hash not in processed_content_hashes:
                                    thinking_accumulated += text
                                    yield _sse({'type': 'thinking', 'content': text})
                                    processed_content_hashes.add(full_hash)
                                    visible_author_output[author] = candidate
                                continue

                            # 其他普通文本 → /*FINAL_ANSWER*/ 后的正文，不进入 thinking
                            final_text_accumulated += text

                # ── 工具执行结果 ──
                if hasattr(event, 'function_response') and event.function_response:
                    fr = event.function_response
                    resp_data = None
                    try:
                        if hasattr(fr, 'response'):
                            raw = fr.response
                            if isinstance(raw, dict):
                                resp_data = raw.get('data') or raw.get('display_text', str(raw)[:300])
                            elif isinstance(raw, str):
                                try:
                                    d = json.loads(raw)
                                    resp_data = d.get('data') or d.get('display_text', str(d)[:300])
                                except:
                                    resp_data = str(raw)[:300]
                    except:
                        resp_data = str(getattr(fr, 'response', ''))[:300]
                    yield _sse({'type': 'tool_result', 'content': f'{fr.name} 完成', 'tool': fr.name, 'data': resp_data})

                # ── 实时状态检测：SQL / 数据一旦就绪立即推送 ──
                if hasattr(event, 'actions') and event.actions and hasattr(event.actions, 'state_delta'):
                    delta = event.actions.state_delta
                    if not sent_sql and delta.get('sql'):
                        sent_sql = True
                        yield _sse({'type': 'sql', 'content': delta['sql']})
                    if not sent_data and (delta.get('database_data') or delta.get('query_result')):
                        sent_data = True
                        dd = delta.get('database_data', '')
                        qr = delta.get('query_result', '')
                        if dd:
                            normalized = _normalize_query_result(dd)
                            if normalized:
                                yield _sse({'type': 'query_data', 'content': '', 'queryResult': normalized})
                        elif qr:
                            cleaned = _clean_process_tags(qr)
                            if cleaned:
                                yield _sse({'type': 'query_result', 'content': cleaned})

            # ======== Agent 完成 → 最终卡片 ========
            final_session = await session_service.get_session(
                app_name="sql_query", user_id="user", session_id=session.id,
            )
            final_state = final_session.state if final_session else {}

            sql = final_state.get("sql", "")
            query_result = final_state.get("query_result", "")
            database_data = final_state.get("database_data", "")
            plot_metadata = final_state.get("plot_metadata", "")
            plot_data = final_state.get("plot_data", "")

            # 卡片1: SQL 语句（仅当流式阶段未发送）
            if sql and not sent_sql:
                yield _sse({'type': 'sql', 'content': sql})

            # 数据卡片：优先 database_data（工具直接输出）
            if not sent_data:
                has_data = False
                if database_data:
                    normalized = _normalize_query_result(database_data)
                    if normalized:
                        yield _sse({'type': 'query_data', 'content': '', 'queryResult': normalized})
                        has_data = True
                if not has_data:
                    clean_result = _clean_process_tags(query_result)
                    if clean_result:
                        yield _sse({'type': 'query_result', 'content': clean_result})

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

            # 保存思考过程
            if thinking_accumulated.strip():
                thinking_msg_id = save_message(
                    payload.session_id, "assistant",
                    thinking_accumulated.strip(), "thinking"
                )

            # 清理 final_text（移除标签标记）用于历史消息存储
            display_text = _clean_process_tags(final_text_accumulated) if final_text_accumulated else ""
            accumulated_text = "\n".join(filter(None, [display_text or "", sql]))
            assistant_msg_id = save_message(
                payload.session_id, "assistant",
                accumulated_text or "查询完成", "text"
            )

        except Exception as e:
            yield _sse({'type': 'error', 'content': f'运行错误: {str(e)}'})
            if not assistant_msg_id:
                save_message(payload.session_id, "assistant", f"错误: {e}", "text")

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
