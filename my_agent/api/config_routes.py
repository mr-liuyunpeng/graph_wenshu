"""配置管理路由"""
import os
import sys
from fastapi import APIRouter, Request

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from api.models import (
    LLMConfigModel, DBConfigModel, Neo4jConfigModel,
    EmbeddingConfigModel, ApiResponse,
)
from api.db import (
    save_llm_config, save_db_config, save_neo4j_config,
    save_embedding_config, get_user_config,
)
from api.deps import get_current_user_id

router = APIRouter()


@router.post("/save-llm")
async def save_llm(config: LLMConfigModel, request: Request):
    uid = get_current_user_id(request)
    save_llm_config(uid, config.model_dump())
    return ApiResponse(success=True, data={"saved": True})


@router.post("/save-db")
async def save_db(config: DBConfigModel, request: Request):
    uid = get_current_user_id(request)
    save_db_config(uid, config.model_dump())
    return ApiResponse(success=True, data={"saved": True})


@router.post("/save-neo4j")
async def save_neo4j(config: Neo4jConfigModel, request: Request):
    uid = get_current_user_id(request)
    save_neo4j_config(uid, config.model_dump())
    return ApiResponse(success=True, data={"saved": True})


@router.post("/save-embedding")
async def save_embedding(config: EmbeddingConfigModel, request: Request):
    uid = get_current_user_id(request)
    save_embedding_config(uid, config.model_dump())
    return ApiResponse(success=True, data={"saved": True})


@router.get("/llm")
async def get_llm(request: Request):
    uid = get_current_user_id(request)
    cfg = get_user_config(uid)
    return cfg.get("llm", {})


@router.get("/db")
async def get_db(request: Request):
    uid = get_current_user_id(request)
    cfg = get_user_config(uid)
    return cfg.get("db", {})


@router.get("/neo4j")
async def get_neo4j(request: Request):
    uid = get_current_user_id(request)
    cfg = get_user_config(uid)
    return cfg.get("neo4j", {})


@router.get("/embedding")
async def get_embedding(request: Request):
    uid = get_current_user_id(request)
    cfg = get_user_config(uid)
    return cfg.get("embedding", {})


@router.post("/test-llm")
async def test_llm(config: LLMConfigModel):
    try:
        from tools.base import create_lite_llm_model
        create_lite_llm_model.__dict__.pop('_instance', None)
        create_lite_llm_model({
            "model": config.model,
            "base_url": config.baseUrl,
            "api_key": config.apiKey,
        })
        return ApiResponse(success=True, data={"message": "连接成功"})
    except Exception as e:
        return ApiResponse(success=False, error=str(e))


@router.post("/test-db")
async def test_db(config: DBConfigModel):
    try:
        from tools.database_tool import DatabaseConnector
        from config.conf import setting as s
        orig = {k: getattr(s, k) for k in ["host", "port", "username", "password", "database", "charset"]}
        s.host = config.host
        s.port = str(config.port)
        s.username = config.username
        s.password = config.password
        s.database = config.database
        s.charset = config.charset
        try:
            db = DatabaseConnector(config.model_dump())
            db.connect()
            tables = db.get_all_tables()
            db.disconnect()
            return ApiResponse(success=True, data={"tables": len(tables), "message": f"连接成功，发现 {len(tables)} 张表"})
        finally:
            for k, v in orig.items():
                setattr(s, k, v)
    except Exception as e:
        return ApiResponse(success=False, error=str(e))


@router.post("/test-neo4j")
async def test_neo4j(config: Neo4jConfigModel):
    try:
        from tools.neo4j_tool import Neo4jConnector
        neo4j = Neo4jConnector({
            "uri": config.uri,
            "username": config.username,
            "password": config.password,
            "database": config.database,
        })
        neo4j.connect()
        neo4j.disconnect()
        return ApiResponse(success=True, data={"message": "连接成功"})
    except Exception as e:
        return ApiResponse(success=False, error=str(e))
