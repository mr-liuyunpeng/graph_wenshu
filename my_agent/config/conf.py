# -*- coding: utf-8 -*-
"""
@version: 1.0
@author: liuyunpeng
@Mail: liuyunpeng@richinfo.cn
@Software:PyCharm
@file: conf.py
@time:2026/1/29 16:20
"""

import os
from typing import Optional

from pydantic_settings import BaseSettings

ROOT_PATH = os.path.abspath(os.path.abspath(os.path.dirname(__file__)) + '/../')
logo = """
                
        """


class Settings(BaseSettings):
    LOGO: str = logo
    PORT: int = os.getenv("PORT", 8010)
    HOST: str = "0.0.0.0"
    DOMAIN: str = f'http://localhost:{PORT}'
    DEBUG: bool = False

    PROJECT_NAME: str = "smartdataquery"
    API_V1: str = "/aibox/v1"
    API_V2: str = "/aibox/v2"
    ALGORITHM: str = "HS256"

    SECRET_KEY: str = ""
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 60 * 24 * 8

    ACCESS_TOKEN_RETRIEVAL: str = ""
    ACCESS_TOKEN_AGENT: str = ""
    ACCESS_TOKEN_ABILITY: str = ""
    ACCESS_TOKEN_LLM: str = ""
    ACCESS_TOKEN_EMBEDDING: str = ""

    API_PREFIX: str = "/aibox"

    BACKEND_CORS_ORIGINS: list = ["*"]

    # ==============================================================
    # system config
    LOGGER_FORMAT: str = f"%(asctime)s -> %(levelname)-7s | %(module)-18s|%(lineno)4d | %(message)s"
    DEFAULT_LLM_MODEL: str = "Qwen2-72B-Instruct-GPTQ-Int4"
    MILVUS_COLLECTION_VERSION: str = "v1.2.1"
    ABILITY_SERVER: str = "http://192.168.32.155:6830/aibox/v1/ability"
    EMBEDDING_SERVER: str = "http://192.168.32.117:6810/aibox/v1/embedding"
    MLLM_SERVER: str = "http://192.168.32.155:6825/aibox/v1/llm/chat/completions"

    # ===LLM===
    LLM_BASE_URL: str = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    DEFAULT_MODEL: str = "qwen3-32b"
    DEFAULT_LLM_API_KEY: str = "sk-d4ef04011aea4e4faadf7fa18f258694"
    DEFAULT_LLM_TEMPERATURE: float = 0.7
    DEFAULT_LLM_MAX_TOKENS: int = 1024
    EXTRA_BODY: dict = {}

    # ===neo4j===
    DEFAULT_NEO4J_URI: str = "bolt://192.168.85.138:7687"
    DEFAULT_NEO4J_USERNAME: str = "neo4j"
    DEFAULT_NEO4J_PASSWORD: str = "12345678"
    DEFAULT_NEO4J_DATABASE: str = "neo4j"
    DEFAULT_NEO4J_POOL_SIZE: int = 50
    DEFAULT_VECTOR_DIMENSION: int = 1024
    DEFAULT_SIMILARITY_FUNCTION: str = "cosine"

    # ===embedding===
    DEFAULT_EMBEDDING_BASE_URL: str = "https://api.siliconflow.cn/v1"
    DEFAULT_EMBEDDING_MODEL: str = "Qwen/Qwen3-Embedding-0.6B"
    DEFAULT_EMBEDDING_DIMENSION : int = 1024
    DEFAULT_EMBEDDING_KEY: str = "sk-yzniabgxyibqpjmunttiryrsrurocxizvtcqafabbtxjudug"


    # ===其他===
    LITE_LLM_AVAILABLE: bool = True


    FTLANG_CACHE: str = os.path.join(ROOT_PATH, "resources/fast_langdetect")
    MAX_DOCUMENT_PROCESSING_REQUESTS: int = 10

    USE_QA_SEARCH: bool = False
    USE_HYBRID_SEARCH: bool = False

    # ==============================================================
    # app config
    WORKERS: int = 8
    LOG_LEVEL: str = "debug"
    LOG_NAME: str = "retrieval"
    LOG_PATH: str = "logs"

    # ============数据库（MySQL）================
    type: str = "mysql"
    username: str = "liuyunpeng"
    password: str = "B9PmYldVX0w4v9yV"
    host: str = "mysql6.sqlpub.com"
    port: str = "3311"
    database: str = "mysql_huanglequ"
    charset: str = "utf8mb4"
    pool: dict = {"min_size": 5, "max_size": 20, "timeout": 30}

    # sample_data  value data count
    value_count_limit: int = 100

    class Config:
        env_file = os.path.join(ROOT_PATH, "config/.env")
        env_file_encoding = "utf-8"
        extra = "allow"
        case_sensitive = True

    def update_dependent_settings(self):
        os.environ["FTLANG_CACHE"] = self.FTLANG_CACHE  # noqa
        ...

    def status(self, logger):
        self.update_dependent_settings()
        logger.info("USE: " + self.__class__.__name__)
        for attr in dir(self):
            if not attr.startswith("__") and \
                    not callable(getattr(self, attr)) and \
                    attr not in ["LOGO", "SECRET_KEY", "_abc_impl"] and \
                    not attr.startswith("model_"):
                logger.info(f"{attr}: {getattr(self, attr)}")
        for attr in self.model_extra:
            logger.info(f"{attr}: {getattr(self, attr)}")

    def __str__(self):
        text = "\n".join(
            [
                attr + ": " + str(getattr(self, attr))
                for attr in dir(self)
                if not attr.startswith("__") and
                not callable(getattr(self, attr)) and
                attr not in ["LOGO", "SECRET_KEY"]
            ]
        )
        return "\n" + text

    def __repr__(self):
        return self.__str__()


class Dev(Settings):
    ENV: str = 'DEV'
    PORT: int = 8010
    DEBUG: bool = True
    WORKERS: int = 1


def get_settings():
    env = os.getenv('ENV', "DEV")
    if env == 'DEV':
        return Dev()
    else:
        return Settings()


setting = get_settings()
