"""
SQL 生成智能体
负责根据匹配到的表、字段、字段值生成 SQL 并执行查询
通过大模型 (LLM) 理解语义并生成 SQL
"""

import asyncio
import json
import logging
import os
import re
from typing import Any, Dict, List, Optional
from dataclasses import dataclass, field, asdict
from tools.llm_tool import LLMService, create_llm_service
from config.conf import setting
from tools.database_tool import DatabaseConnector


logger = logging.getLogger(__name__)


# ============================================================
# API 服务
# ============================================================

def create_sql_generation_api():
    """创建 SQL 生成 API 服务"""
    try:
        from fastapi import FastAPI, HTTPException
        from fastapi.middleware.cors import CORSMiddleware
        from pydantic import BaseModel, Field
    except ImportError:
        raise ImportError("请安装 FastAPI: pip install fastapi uvicorn")
    
    app = FastAPI(
        title="SQL 生成智能体 API",
        description="根据语义匹配结果生成 SQL 并执行查询",
        version="1.0.0",
    )
    
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    
    # Pydantic 模型
    class TableInfo(BaseModel):
        name: str
        description: Optional[str] = None
        score: float = 0.0
        related_tables: List[str] = Field(default_factory=list)
    
    class ColumnInfo(BaseModel):
        name: str
        table_name: str
        column_type: Optional[str] = None
        description: Optional[str] = None
        score: float = 0.0
        related_tables: List[str] = Field(default_factory=list)
    
    class ValueInfo(BaseModel):
        value: str
        column_name: str
        table_name: str
        column_type: Optional[str] = None
        score: float = 0.0
        related_tables: List[str] = Field(default_factory=list)
    
    class DBConfig(BaseModel):
        db_type: str
        host: Optional[str] = None
        port: Optional[int] = None
        database: Optional[str] = None
        username: Optional[str] = None
        password: Optional[str] = None
    
    class GenerateSQLRequest(BaseModel):
        query: str = Field(..., description="用户的自然语言查询")
        matched_tables: List[TableInfo] = Field(default_factory=list, description="匹配到的表")
        matched_columns: List[ColumnInfo] = Field(default_factory=list, description="匹配到的字段")
        matched_values: List[ValueInfo] = Field(default_factory=list, description="匹配到的字段值")
        db_config: DBConfig = Field(..., description="数据库配置")
        execute: bool = Field(True, description="是否执行 SQL")
        limit: int = Field(100, description="返回行数限制")
    
    class GenerateSQLResponse(BaseModel):
        success: bool
        sql: Optional[str] = None
        results: Optional[List[Dict[str, Any]]] = None
        row_count: int = 0
        error: Optional[str] = None
        explanation: Optional[str] = None
    
    @app.post("/generate", response_model=GenerateSQLResponse)
    async def generate_sql(request: GenerateSQLRequest):
        """生成并执行 SQL"""
        try:
            # 创建数据库连接
            db_config = DatabaseConfig(
                db_type=request.db_config.db_type,
                host=request.db_config.host,
                port=request.db_config.port,
                database=request.db_config.database,
                username=request.db_config.username,
                password=request.db_config.password,
            )
            
            db_connector = None
            if request.execute:
                db_connector = DatabaseConnector(**db_config.to_connection_params())
            
            # 创建智能体
            agent = SQLGenerationAgent(db_connector=db_connector)
            
            # 构建请求
            gen_request = SQLGenerationRequest(
                query=request.query,
                matched_tables=[MatchedTable(**t.model_dump()) for t in request.matched_tables],
                matched_columns=[MatchedColumn(**c.model_dump()) for c in request.matched_columns],
                matched_values=[MatchedValue(**v.model_dump()) for v in request.matched_values],
                db_config=db_config,
                execute=request.execute,
                limit=request.limit,
            )
            
            # 生成 SQL
            response = await agent.generate_sql(gen_request)
            
            # 关闭连接
            if db_connector:
                db_connector.close()
            
            return GenerateSQLResponse(
                success=response.success,
                sql=response.sql,
                results=response.results,
                row_count=response.row_count,
                error=response.error,
                explanation=response.explanation,
            )
            
        except Exception as e:
            logger.error(f"API 错误: {e}")
            raise HTTPException(status_code=500, detail=str(e))
    
    @app.get("/health")
    async def health():
        """健康检查"""
        return {"status": "healthy", "service": "sql-generation-agent"}
    
    return app


async def run_sql_generation_api(host: str = "0.0.0.0", port: int = 8001):
    """启动 SQL 生成 API 服务"""
    try:
        import uvicorn
    except ImportError:
        raise ImportError("请安装 uvicorn: pip install uvicorn")
    
    app = create_sql_generation_api()
    
    print(f"\n🚀 SQL 生成 API 服务启动: http://{host}:{port}")
    print(f"📚 API 文档: http://{host}:{port}/docs")
    
    config = uvicorn.Config(app, host=host, port=port, log_level="info")
    server = uvicorn.Server(config)
    await server.serve()


# ============================================================
# 主入口
# ============================================================

def main():
    """主入口"""
    import argparse
    
    parser = argparse.ArgumentParser(description="SQL 生成智能体")
    parser.add_argument(
        "--mode",
        choices=["api"],
        default="api",
        help="运行模式:  api (API服务)"
    )
    parser.add_argument("--host", default="0.0.0.0", help="API 服务主机")
    parser.add_argument("--port", type=int, default=8001, help="API 服务端口")
    
    args = parser.parse_args()
    
    asyncio.run(run_sql_generation_api(args.host, args.port))



if __name__ == "__main__":
    main()
