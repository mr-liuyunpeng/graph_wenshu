"""知识管理路由：指标定义 + Query+SQL 示例 + 图谱同步"""
import os
import sys
import asyncio
import threading
import json
from datetime import datetime
from fastapi import APIRouter, Request

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from api.models import (
    IndicatorCreate, IndicatorUpdate, FewShotCreate, FewShotUpdate,
    KnowledgeExtractRequest, ApiResponse, SyncStatusResponse,
)
from api.db import (
    increment_contributed_indicator, increment_contributed_fewshot,
    get_recent_conversation_context, get_user_config,
)
from api.deps import get_neo4j_connector, get_embedding_service, get_current_user_id, get_llm_config

router = APIRouter()

_sync_status = {
    "status": "idle",
    "progress": 0,
    "lastSyncTime": None,
    "tablesCount": 0,
    "columnsCount": 0,
    "valuesCount": 0,
    "message": None,
}
_sync_lock = threading.Lock()


def _neo4j():
    return get_neo4j_connector()


def _clean_llm_config(user_config: dict) -> dict:
    cfg = get_llm_config(user_config)
    return {
        "model": cfg.get("model"),
        "base_url": cfg.get("base_url") or cfg.get("baseUrl"),
        "api_key": cfg.get("api_key") or cfg.get("apiKey"),
    }


def _knowledge_context(uid: str, payload: KnowledgeExtractRequest) -> str:
    if payload.source == "manual" and payload.text:
        return payload.text.strip()
    if payload.text and len(payload.text.strip()) > 20:
        return payload.text.strip()
    return get_recent_conversation_context(uid, payload.session_id, limit=14)


def _normalize_extraction_payload(data: dict) -> dict:
    indicators = data.get("indicators") or data.get("indicator_candidates") or []
    fewshots = data.get("fewshots") or data.get("few_shots") or data.get("sql_examples") or []
    return {
        "indicators": indicators if isinstance(indicators, list) else [],
        "fewshots": fewshots if isinstance(fewshots, list) else [],
    }


async def _extract_knowledge_with_llm(context: str, types: list, user_config: dict) -> dict:
    from tools.llm_tool import create_llm_service

    llm = create_llm_service(_clean_llm_config(user_config))
    type_hint = "、".join(types or ["indicator", "fewshot"])
    system_prompt = f"""
你是 BI 知识库治理助手，需要从对话上下文中提取可复用的知识草稿。
只提取上下文中有明确依据的信息，不要编造表名、字段名、指标或 SQL。

需要提取的类型：{type_hint}

输出严格 JSON：
{{
  "indicators": [
    {{
      "name": "指标名称",
      "description": "业务含义、口径说明",
      "formula": "计算公式",
      "confidence": 0.0,
      "reason": "为什么可沉淀为指标"
    }}
  ],
  "fewshots": [
    {{
      "question": "用户自然语言问题",
      "sql": "可执行 SQL",
      "description": "适用场景和口径",
      "confidence": 0.0,
      "reason": "为什么可沉淀为 Query+SQL 示例"
    }}
  ]
}}

规则：
- indicator 适合稳定业务口径，如留存率、ARPU、终端差值、活跃用户数。
- fewshot 必须同时有用户问题和 SQL；没有 SQL 时不要提取 fewshot。
- 如果用户只是临时筛选或图表改样式，不要提取成指标。
- confidence 取 0 到 1。
"""
    data = await llm.generate_json(system_prompt, context, temperature=0.1)
    return _normalize_extraction_payload(data)


@router.post("/indicator")
async def create_indicator(payload: IndicatorCreate, request: Request):
    try:
        uid = get_current_user_id(request)
        user_config = get_user_config(uid)
        nc = _neo4j()
        embedding_svc = get_embedding_service(user_config.get("embedding"))

        text_for_embed = f"指标名称: {payload.name}. 描述: {payload.description}. 公式: {payload.formula}"
        embedding = await embedding_svc.embed_text(text_for_embed)

        nc.create_indicator_node_with_embedding(
            name=payload.name,
            description=payload.description,
            formula=payload.formula,
            embedding=embedding,
        )
        now = datetime.now().isoformat()
        nc.execute_write(
            """
            MATCH (i:Indicator {name: $name})
            SET i.user_id = $user_id,
                i.source = $source,
                i.created_at = coalesce(i.created_at, $now),
                i.updated_at = $now
            """,
            {"name": payload.name, "user_id": uid, "source": payload.source or "manual", "now": now},
        )

        related_tables, related_columns = await _infer_indicator_relations(payload, user_config)

        if related_columns:
            table_columns = [{"table": c["table"], "column": c["column"]} for c in related_columns]
            nc.link_indicator_to_columns(payload.name, table_columns)

        increment_contributed_indicator(uid)

        return ApiResponse(success=True, data={
            "name": payload.name,
            "relatedTables": related_tables,
            "relatedColumns": [
                {"tableName": c.get("table"), "columnName": c.get("column")}
                for c in related_columns
            ],
            "createdAt": datetime.now().isoformat(),
        })
    except Exception as e:
        return ApiResponse(success=False, error=str(e))


async def _infer_indicator_relations(payload: IndicatorCreate, user_config: dict = None):
    try:
        nc = _neo4j()
        embedding_svc = get_embedding_service((user_config or {}).get("embedding"))

        query_vec = await embedding_svc.embed_text(f"{payload.name} {payload.description} {payload.formula}")
        search_results = nc.hybrid_semantic_search_all_with_related(
            query_text=payload.name,
            query_vector=query_vec,
            search_type="all",
            top_k=5,
        )

        tables = [t.get("table_name", "") for t in search_results.get("tables", [])]
        columns = [
            {"table": c.get("table_name", ""), "column": c.get("column_name", "")}
            for c in search_results.get("columns", [])
        ]

        related_tables = list(set(tables))
        related_columns = [dict(t) for t in {tuple(c.items()) for c in columns}]

        return related_tables, related_columns
    except Exception as e:
        from utility import logger
        logger.warning(f"[INDICATOR_INFER] 推理关联失败: {e}")
        return [], []


@router.get("/indicators")
async def list_indicators(request: Request):
    try:
        uid = get_current_user_id(request)
        nc = _neo4j()
        results = nc.execute_query("""
            MATCH (i:Indicator)
            WHERE i.user_id IS NULL OR i.user_id = $user_id
            OPTIONAL MATCH (i)-[:USES_COLUMN]->(c:Column)
            RETURN i.name as name, i.description as description, i.formula as formula,
                   i.source as source, i.created_at as createdAt, i.updated_at as updatedAt,
                   collect(DISTINCT {tableName: c.table, columnName: c.name}) as relatedColumns
            ORDER BY i.name
        """, {"user_id": uid})
        indicators = []
        for row in results:
            indicators.append({
                "id": row.get("name"),
                "name": row.get("name"),
                "description": row.get("description", ""),
                "formula": row.get("formula", ""),
                "source": row.get("source", "manual"),
                "createdAt": row.get("createdAt", ""),
                "updatedAt": row.get("updatedAt", ""),
                "relatedColumns": [
                    c for c in (row.get("relatedColumns") or [])
                    if c and c.get("tableName")
                ],
                "relatedTables": list(set(
                    c["tableName"] for c in (row.get("relatedColumns") or [])
                    if c and c.get("tableName")
                )),
            })
        return ApiResponse(success=True, data=indicators)
    except Exception as e:
        return ApiResponse(success=False, error=str(e))


@router.put("/indicator/{indicator_id}")
async def update_indicator(indicator_id: str, payload: IndicatorUpdate):
    try:
        nc = _neo4j()
        sets = []
        params = {"name": indicator_id}
        if payload.name is not None:
            sets.append("i.name = $new_name")
            params["new_name"] = payload.name
        if payload.description is not None:
            sets.append("i.description = $desc")
            params["desc"] = payload.description
        if payload.formula is not None:
            sets.append("i.formula = $formula")
            params["formula"] = payload.formula
        if sets:
            sets.append("i.updated_at = $updated_at")
            params["updated_at"] = datetime.now().isoformat()
            query = f"MATCH (i:Indicator {{name: $name}}) SET {', '.join(sets)}"
            nc.execute_write(query, params)
        return ApiResponse(success=True, data={"updated": True})
    except Exception as e:
        return ApiResponse(success=False, error=str(e))


@router.delete("/indicator/{indicator_id}")
async def delete_indicator(indicator_id: str):
    try:
        nc = _neo4j()
        nc.execute_write(
            "MATCH (i:Indicator {name: $name}) DETACH DELETE i",
            {"name": indicator_id}
        )
        return ApiResponse(success=True, data={"deleted": True})
    except Exception as e:
        return ApiResponse(success=False, error=str(e))


@router.post("/fewshot")
async def create_fewshot(payload: FewShotCreate, request: Request):
    try:
        uid = get_current_user_id(request)
        user_config = get_user_config(uid)
        nc = _neo4j()

        nc.create_sql_example_node(
            question=payload.question,
            sql=payload.sql,
            description=payload.description,
        )
        now = datetime.now().isoformat()
        nc.execute_write(
            """
            MATCH (s:SQLExample {question: $question})
            SET s.user_id = $user_id,
                s.source = $source,
                s.created_at = coalesce(s.created_at, $now),
                s.updated_at = $now
            """,
            {"question": payload.question, "user_id": uid, "source": payload.source or "manual", "now": now},
        )

        try:
            embedding_svc = get_embedding_service(user_config.get("embedding"))
            text_for_embed = f"问题: {payload.question}. SQL: {payload.sql}"
            embedding = await embedding_svc.embed_text(text_for_embed)
            nc.set_node_embedding("SQLExample", "question", payload.question, embedding)
        except Exception:
            pass

        try:
            related_columns = _parse_sql_columns(payload.sql)
            if related_columns:
                nc.link_sql_to_columns(payload.question, related_columns)
        except Exception:
            pass

        increment_contributed_fewshot(uid)

        return ApiResponse(success=True, data={
            "question": payload.question,
            "createdAt": datetime.now().isoformat(),
        })
    except Exception as e:
        return ApiResponse(success=False, error=str(e))


def _parse_sql_columns(sql: str) -> list:
    import re
    pattern = re.compile(r'\b([a-zA-Z_][a-zA-Z0-9_]*)\.([a-zA-Z_][a-zA-Z0-9_]*)\b')
    matches = pattern.findall(sql)
    seen = set()
    result = []
    for table, column in matches:
        key = (table.lower(), column.lower())
        if key not in seen:
            seen.add(key)
            result.append({"table": table, "column": column})
    return result


@router.get("/fewshots")
async def list_fewshots(request: Request):
    try:
        uid = get_current_user_id(request)
        nc = _neo4j()
        results = nc.execute_query("""
            MATCH (s:SQLExample)
            WHERE s.user_id IS NULL OR s.user_id = $user_id
            OPTIONAL MATCH (s)-[:USES_COLUMN]->(c:Column)
            RETURN s.question as question, s.sql as sql, s.description as description,
                   s.source as source, s.created_at as createdAt, s.updated_at as updatedAt,
                   collect(DISTINCT {tableName: c.table, columnName: c.name}) as relatedColumns
            ORDER BY s.question
        """, {"user_id": uid})
        fewshots = []
        for row in results:
            fewshots.append({
                "id": row.get("question"),
                "question": row.get("question"),
                "sql": row.get("sql", ""),
                "description": row.get("description", ""),
                "source": row.get("source", "manual"),
                "createdAt": row.get("createdAt", ""),
                "updatedAt": row.get("updatedAt", ""),
                "relatedColumns": [
                    c for c in (row.get("relatedColumns") or [])
                    if c and c.get("tableName")
                ],
            })
        return ApiResponse(success=True, data=fewshots)
    except Exception as e:
        return ApiResponse(success=False, error=str(e))


@router.put("/fewshot/{fewshot_id}")
async def update_fewshot(fewshot_id: str, payload: FewShotUpdate):
    try:
        nc = _neo4j()
        sets = []
        params = {"question": fewshot_id}
        if payload.question is not None:
            sets.append("s.question = $new_question")
            params["new_question"] = payload.question
        if payload.sql is not None:
            sets.append("s.sql = $sql")
            params["sql"] = payload.sql
        if payload.description is not None:
            sets.append("s.description = $description")
            params["description"] = payload.description
        if sets:
            sets.append("s.updated_at = $updated_at")
            params["updated_at"] = datetime.now().isoformat()
            query = f"MATCH (s:SQLExample {{question: $question}}) SET {', '.join(sets)}"
            nc.execute_write(query, params)
        return ApiResponse(success=True, data={"updated": True})
    except Exception as e:
        return ApiResponse(success=False, error=str(e))


@router.post("/extract")
async def extract_knowledge(payload: KnowledgeExtractRequest, request: Request):
    try:
        uid = get_current_user_id(request)
        context = _knowledge_context(uid, payload)
        if not context:
            return ApiResponse(success=False, error="没有可提取的上下文，请选择最近对话或粘贴文本")

        user_config = get_user_config(uid)
        result = await _extract_knowledge_with_llm(context, payload.types, user_config)

        allowed = set(payload.types or ["indicator", "fewshot"])
        if "indicator" not in allowed:
            result["indicators"] = []
        if "fewshot" not in allowed:
            result["fewshots"] = []

        return ApiResponse(success=True, data={
            **result,
            "source": payload.source,
            "contextPreview": context[:500],
        })
    except Exception as e:
        return ApiResponse(success=False, error=str(e))


@router.delete("/fewshot/{fewshot_id}")
async def delete_fewshot(fewshot_id: str):
    try:
        nc = _neo4j()
        nc.execute_write(
            "MATCH (s:SQLExample {question: $question}) DETACH DELETE s",
            {"question": fewshot_id}
        )
        return ApiResponse(success=True, data={"deleted": True})
    except Exception as e:
        return ApiResponse(success=False, error=str(e))


# ==================== 图谱同步 ====================

@router.post("/sync-schema")
async def sync_schema(request: Request):
    global _sync_status
    with _sync_lock:
        if _sync_status["status"] == "running":
            return ApiResponse(success=False, error="同步任务正在进行中")
        _sync_status = {
            "status": "running", "progress": 0, "lastSyncTime": None,
            "tablesCount": 0, "columnsCount": 0, "valuesCount": 0, "message": "正在连接数据库...",
        }

    async def run_sync():
        global _sync_status
        try:
            from scripts.sync_db_to_neo4j import sync_database_to_neo4j
            with _sync_lock:
                _sync_status["progress"] = 30
                _sync_status["message"] = "正在同步..."
            await sync_database_to_neo4j()
            with _sync_lock:
                _sync_status["status"] = "completed"
                _sync_status["progress"] = 100
                _sync_status["lastSyncTime"] = datetime.now().isoformat()
                _sync_status["message"] = "同步完成"
        except Exception as e:
            with _sync_lock:
                _sync_status["status"] = "failed"
                _sync_status["progress"] = 0
                _sync_status["message"] = str(e)

    asyncio.create_task(run_sync())
    return ApiResponse(success=True, data={"message": "同步任务已启动"})


@router.get("/sync-status")
async def sync_status():
    with _sync_lock:
        return SyncStatusResponse(**_sync_status)
