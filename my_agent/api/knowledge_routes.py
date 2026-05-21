"""知识管理路由：指标定义 + Query+SQL 示例 + 图谱同步"""
import os
import sys
import asyncio
import threading
from datetime import datetime
from fastapi import APIRouter, Request

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from api.models import IndicatorCreate, IndicatorUpdate, FewShotCreate, FewShotUpdate, ApiResponse, SyncStatusResponse
from api.db import increment_contributed_indicator, increment_contributed_fewshot
from api.deps import get_neo4j_connector, get_embedding_service, get_current_user_id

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


@router.post("/indicator")
async def create_indicator(payload: IndicatorCreate, request: Request):
    try:
        uid = get_current_user_id(request)
        nc = _neo4j()
        embedding_svc = get_embedding_service()

        text_for_embed = f"指标名称: {payload.name}. 描述: {payload.description}. 公式: {payload.formula}"
        embedding = await embedding_svc.embed_text(text_for_embed)

        nc.create_indicator_node_with_embedding(
            name=payload.name,
            description=payload.description,
            formula=payload.formula,
            embedding=embedding,
        )

        related_tables, related_columns = await _infer_indicator_relations(payload)

        if related_columns:
            table_columns = [{"table": c["table"], "column": c["column"]} for c in related_columns]
            nc.link_indicator_to_columns(payload.name, table_columns)

        increment_contributed_indicator(uid)

        return ApiResponse(success=True, data={
            "name": payload.name,
            "relatedTables": related_tables,
            "relatedColumns": related_columns,
            "createdAt": datetime.now().isoformat(),
        })
    except Exception as e:
        return ApiResponse(success=False, error=str(e))


async def _infer_indicator_relations(payload: IndicatorCreate):
    try:
        nc = _neo4j()
        embedding_svc = get_embedding_service()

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
async def list_indicators():
    try:
        nc = _neo4j()
        results = nc.execute_query("""
            MATCH (i:Indicator)
            OPTIONAL MATCH (i)-[:USES_COLUMN]->(c:Column)
            RETURN i.name as name, i.description as description, i.formula as formula,
                   collect(DISTINCT {tableName: c.table, columnName: c.name}) as relatedColumns
            ORDER BY i.name
        """)
        indicators = []
        for row in results:
            indicators.append({
                "id": row.get("name"),
                "name": row.get("name"),
                "description": row.get("description", ""),
                "formula": row.get("formula", ""),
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
        nc = _neo4j()

        nc.create_sql_example_node(
            question=payload.question,
            sql=payload.sql,
        )

        try:
            embedding_svc = get_embedding_service()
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
async def list_fewshots():
    try:
        nc = _neo4j()
        results = nc.execute_query("""
            MATCH (s:SQLExample)
            OPTIONAL MATCH (s)-[:USES_COLUMN]->(c:Column)
            RETURN s.question as question, s.sql as sql, s.description as description,
                   collect(DISTINCT {tableName: c.table, columnName: c.name}) as relatedColumns
            ORDER BY s.question
        """)
        fewshots = []
        for row in results:
            fewshots.append({
                "id": row.get("question"),
                "question": row.get("question"),
                "sql": row.get("sql", ""),
                "description": row.get("description", ""),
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
        if sets:
            query = f"MATCH (s:SQLExample {{question: $question}}) SET {', '.join(sets)}"
            nc.execute_write(query, params)
        return ApiResponse(success=True, data={"updated": True})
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
