"""依赖注入"""
import os
import sys
from functools import lru_cache
from fastapi import Request

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tools.database_tool import DatabaseConnector
from tools.neo4j_tool import Neo4jConnector
from tools.embedding_tool import EmbeddingService
from config.conf import setting
from api.auth_utils import verify_token


def get_current_user_id(request: Request) -> str:
    auth = request.headers.get("Authorization", "")
    if auth.startswith("Bearer "):
        token = auth[7:]
        payload = verify_token(token)
        if payload:
            return payload["user_id"]
    return "default"


@lru_cache(maxsize=4)
def get_neo4j_connector(uri: str = None, username: str = None, password: str = None, database: str = None):
    cfg = {
        "uri": uri or setting.DEFAULT_NEO4J_URI,
        "username": username or setting.DEFAULT_NEO4J_USERNAME,
        "password": password or setting.DEFAULT_NEO4J_PASSWORD,
        "database": database or setting.DEFAULT_NEO4J_DATABASE,
    }
    conn = Neo4jConnector(cfg)
    conn.connect()
    return conn


def get_db_connector(config: dict = None):
    from config.conf import setting as s
    if config:
        s.host = config.get("host", s.host)
        s.port = str(config.get("port", s.port))
        s.username = config.get("username", s.username)
        s.password = config.get("password", s.password)
        s.database = config.get("database", s.database)
        s.charset = config.get("charset", s.charset)
    conn = DatabaseConnector()
    conn.connect()
    return conn


def get_embedding_service(config: dict = None):
    cfg = {
        "base_url": setting.DEFAULT_EMBEDDING_BASE_URL,
        "model": setting.DEFAULT_EMBEDDING_MODEL,
        "api_key": setting.DEFAULT_EMBEDDING_KEY,
        "dimension": setting.DEFAULT_EMBEDDING_DIMENSION,
    }
    if config:
        cfg.update({
            "base_url": config.get("base_url") or config.get("baseUrl") or cfg["base_url"],
            "model": config.get("model") or cfg["model"],
            "api_key": config.get("api_key") or config.get("apiKey") or cfg["api_key"],
            "dimension": config.get("dimension") or cfg["dimension"],
        })
    return EmbeddingService(cfg)


def get_llm_config(user_config: dict = None) -> dict:
    if user_config and user_config.get("llm"):
        llm = user_config["llm"]
        return {
            "model": llm.get("model", setting.DEFAULT_MODEL),
            "base_url": llm.get("base_url") or llm.get("baseUrl", setting.LLM_BASE_URL),
            "api_key": llm.get("api_key") or llm.get("apiKey", setting.DEFAULT_LLM_API_KEY),
        }
    return {
        "model": setting.DEFAULT_MODEL,
        "base_url": setting.LLM_BASE_URL,
        "api_key": setting.DEFAULT_LLM_API_KEY,
    }
