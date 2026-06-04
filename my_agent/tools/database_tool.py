"""
关系型数据库连接工具
支持 MySQL, PostgreSQL, Oracle, SQLServer, SQLite 等多种数据库
"""

import asyncio
from typing import Any, Dict, List, Optional, Union
from dataclasses import dataclass, field
from enum import Enum
import json

from google.adk.tools import BaseTool, ToolContext
from google.genai.types import FunctionDeclaration
from sqlalchemy import create_engine, text, inspect, MetaData
from sqlalchemy.engine import Engine
from sqlalchemy.pool import QueuePool

from .base import Tool, ToolParameter, ToolResult
from config.conf import setting




class DatabaseType(Enum):
    """支持的数据库类型"""
    MYSQL = "mysql"
    POSTGRESQL = "postgresql"
    ORACLE = "oracle"
    SQLSERVER = "sqlserver"
    SQLITE = "sqlite"


@dataclass
class TableInfo:
    """表信息"""
    name: str
    schema: Optional[str]
    comment: Optional[str] = None
    columns: List[Dict[str, Any]] = field(default_factory=list)
    primary_keys: List[str] = field(default_factory=list)
    foreign_keys: List[Dict[str, Any]] = field(default_factory=list)
    indexes: List[Dict[str, Any]] = field(default_factory=list)
    row_count: Optional[int] = None


@dataclass
class ColumnInfo:
    """字段信息"""
    name: str
    type: str
    nullable: bool
    default: Optional[str]
    comment: Optional[str]
    is_primary_key: bool
    is_foreign_key: bool


class DatabaseConnector:
    """关系型数据库连接器"""

    # 数据库连接字符串模板
    CONNECTION_STRINGS = {
        DatabaseType.MYSQL: "mysql+pymysql://{username}:{password}@{host}:{port}/{database}?charset={charset}",
        DatabaseType.POSTGRESQL: "postgresql+psycopg2://{username}:{password}@{host}:{port}/{database}",
        DatabaseType.ORACLE: "oracle+cx_oracle://{username}:{password}@{host}:{port}/{database}",
        DatabaseType.SQLSERVER: "mssql+pyodbc://{username}:{password}@{host}:{port}/{database}?driver=ODBC+Driver+17+for+SQL+Server",
        DatabaseType.SQLITE: "sqlite:///{database}",
    }

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """
        初始化数据库连接器
        
        Args:
            config: 数据库配置字典
        """
        config = config or {}
        configured_type = config.get("dbType") or config.get("db_type") or config.get("type") or setting.type
        try:
            self.db_type = DatabaseType(str(configured_type).lower())
        except ValueError as exc:
            supported = ", ".join(db_type.value for db_type in DatabaseType)
            raise ValueError(f"不支持的数据库类型: {configured_type}。当前支持: {supported}") from exc
        self.config = {
            "username": config.get("username", setting.username),
            "password": config.get("password", setting.password),
            "host": config.get("host", setting.host),
            "port": str(config.get("port", setting.port)),
            "database": config.get("database", setting.database),
            "charset": config.get("charset", setting.charset),
            "pool": {
                "min_size": config.get("poolMin", setting.pool.get("min_size", 5)),
                "max_size": config.get("poolMax", setting.pool.get("max_size", 20)),
                "timeout": setting.pool.get("timeout", 30),
            },
        }
        self.engine: Optional[Engine] = None
        self._metadata: Optional[MetaData] = None

    def _build_connection_string(self) -> str:
        """构建数据库连接字符串"""
        template = self.CONNECTION_STRINGS[self.db_type]
        return template.format(
            username=self.config["username"],
            password=self.config["password"],
            host=self.config["host"],
            port=self.config["port"],
            database=self.config["database"],
            charset=self.config["charset"],
        )

    def connect(self) -> bool:
        """建立数据库连接"""
        try:
            connection_string = self._build_connection_string()
            pool_config = self.config["pool"]

            connect_args = {}
            # MySQL 禁用 SSL（对应 pymysql ssl={"fake_flag_to_enable_tls": False}）
            if self.db_type == DatabaseType.MYSQL:
                connect_args["ssl"] = {"fake_flag_to_enable_tls": False}

            self.engine = create_engine(
                connection_string,
                poolclass=QueuePool,
                pool_size=pool_config.get("min_size", 5),
                max_overflow=pool_config.get("max_size", 20) - pool_config.get("min_size", 5),
                pool_timeout=pool_config.get("timeout", 30),
                connect_args=connect_args if connect_args else None,
                echo=False,
            )
            # 测试连接
            with self.engine.connect() as conn:
                conn.execute(text("SELECT 1"))
            return True
        except Exception as e:
            raise ConnectionError(f"数据库连接失败: {str(e)}")

    def disconnect(self):
        """断开数据库连接"""
        if self.engine:
            self.engine.dispose()
            self.engine = None

    def get_all_tables(self, schema: Optional[str] = None) -> List[str]:
        """获取所有表名"""
        if not self.engine:
            raise ConnectionError("数据库未连接")

        inspector = inspect(self.engine)
        return inspector.get_table_names(schema=schema)

    def get_table_info(self, table_name: str, schema: Optional[str] = None) -> TableInfo:
        """获取表的详细信息"""
        if not self.engine:
            raise ConnectionError("数据库未连接")

        inspector = inspect(self.engine)

        # 获取列信息
        columns = []
        pk_columns = [pk for pk in
                      inspector.get_pk_constraint(table_name, schema=schema).get("constrained_columns", [])]
        fk_info = inspector.get_foreign_keys(table_name, schema=schema)
        fk_columns = set()
        for fk in fk_info:
            fk_columns.update(fk.get("constrained_columns", []))

        for col in inspector.get_columns(table_name, schema=schema):
            columns.append({
                "name": col["name"],
                "type": str(col["type"]),
                "nullable": col.get("nullable", True),
                "default": str(col.get("default")) if col.get("default") else None,
                "comment": col.get("comment"),
                "is_primary_key": col["name"] in pk_columns,
                "is_foreign_key": col["name"] in fk_columns,
            })

        # 获取索引信息
        indexes = []
        for idx in inspector.get_indexes(table_name, schema=schema):
            indexes.append({
                "name": idx["name"],
                "columns": idx["column_names"],
                "unique": idx.get("unique", False),
            })

        # 获取行数
        row_count = None
        try:
            with self.engine.connect() as conn:
                result = conn.execute(text(f"SELECT COUNT(*) FROM {table_name}"))
                row_count = result.scalar()
        except:
            pass

        # 获取表 Comment（MySQL）
        table_comment = None
        try:
            comment_info = inspector.get_table_comment(table_name, schema=schema)
            table_comment = comment_info.get("text") if comment_info else None
        except:
            pass

        return TableInfo(
            name=table_name,
            schema=schema,
            comment=table_comment,
            columns=columns,
            primary_keys=pk_columns,
            foreign_keys=fk_info,
            indexes=indexes,
            row_count=row_count,
        )

    def get_sample_data(
            self,
            table_name: str,
            limit: int = 100,
            columns: Optional[List[str]] = None
    ) -> List[Dict[str, Any]]:
        """获取表的样例数据"""
        if not self.engine:
            raise ConnectionError("数据库未连接")

        col_str = ", ".join(columns) if columns else "*"
        query = f"SELECT {col_str} FROM {table_name} LIMIT {limit}"

        with self.engine.connect() as conn:
            result = conn.execute(text(query))
            rows = result.fetchall()
            column_names = result.keys()

            return [dict(zip(column_names, row)) for row in rows]

    def get_column_distinct_values(
            self,
            table_name: str,
            column_name: str,
            limit: int = setting.value_count_limit
    ) -> List[Any]:
        """获取列的去重值（用于文本型字段）"""
        if not self.engine:
            raise ConnectionError("数据库未连接")

        query = f"SELECT DISTINCT {column_name} FROM {table_name} WHERE {column_name} IS NOT NULL LIMIT {limit}"

        with self.engine.connect() as conn:
            result = conn.execute(text(query))
            return [row[0] for row in result.fetchall()]

    def execute_query(self, query: str) -> List[Dict[str, Any]]:
        """执行查询语句"""
        if not self.engine:
            raise ConnectionError("数据库未连接")

        with self.engine.connect() as conn:
            result = conn.execute(text(query))
            if result.returns_rows:
                rows = result.fetchall()
                column_names = result.keys()
                return [dict(zip(column_names, row)) for row in rows]
            return []

    def get_table_relationships(self) -> List[Dict[str, Any]]:
        """通过外键获取表之间的关系"""
        if not self.engine:
            raise ConnectionError("数据库未连接")

        inspector = inspect(self.engine)
        relationships = []

        for table_name in self.get_all_tables():
            fks = inspector.get_foreign_keys(table_name)
            for fk in fks:
                relationships.append({
                    "from_table": table_name,
                    "from_columns": fk["constrained_columns"],
                    "to_table": fk["referred_table"],
                    "to_columns": fk["referred_columns"],
                    "name": fk.get("name"),
                })

        return relationships


class GetDatabaseSchemasTool(BaseTool):
    """获取数据库所有表结构的工具"""

    def __init__(self):
        super().__init__(
            name="get_database_schemas",
            description="获取关系型数据库中所有表的结构信息，包括表名、字段名、字段类型、主键、外键等",
            )

    async def run_async(
            self,
            args: dict, tool_context: ToolContext
    ):
        """执行获取数据库结构"""
        try:
            db_connector = DatabaseConnector()
            db_connector.connect()
            tables = db_connector.get_all_tables()
            result = {"tables": []}

            for table_name in tables:
                table_info = db_connector.get_table_info(table_name)
                table_data = {
                    "name": table_info.name,
                    "columns": table_info.columns,
                    "primary_keys": table_info.primary_keys,
                    "foreign_keys": table_info.foreign_keys,
                    "indexes": table_info.indexes,
                    "row_count": table_info.row_count,
                }

                if args.get('include_sample_data', False):
                    table_data["sample_data"] = db_connector.get_sample_data(
                        table_name, limit=args.get('sample_size', 10)
                    )

                result["tables"].append(table_data)

            # 获取表关系
            result["relationships"] = db_connector.get_table_relationships()

            return self._create_tool_result(
                success=True,
                data=result,
                display_text=f"成功获取了 {len(tables)} 个表的结构信息"
            )
        except Exception as e:
            return self._create_tool_result(
                success=False,
                error=str(e)
            )

    def _get_declaration(self):
        return FunctionDeclaration(
            name=self.name,
            description=self.description,
            parameters={
                "type": "object",
                "properties": {
                    "include_sample_data": {
                        "type": "boolean",
                        "description": "是否包含样例数据",
                    },
                    "sample_size": {
                        "type": "integer",
                        "description": "样例数据条数",
                    },
                },
                "required": []
            }
        )

    def _create_tool_result(self, success=True, data=None, error=None, display_text=None):
        """创建工具结果，使用 ADK 推荐的方式"""
        return {
            "success": success,
            "data": data or {},
            "error": error,
            "display_text": display_text or ("操作成功" if success else "操作失败")
        }

class ExecuteSQLTool(BaseTool):
    """执行SQL查询的工具"""

    def __init__(self):
        super().__init__(
            name="execute_sql",
            description="在关系型数据库中执行SQL查询语句，返回查询结果",
        )

    async def run_async(
            self,
            args: dict, tool_context: ToolContext
    ):
        """执行SQL查询"""
        try:
            query = args.get("query")
            if not query:
                return self._create_tool_result(
                    success=False,
                    error="缺少查询语句参数"
                )

            # 安全检查：只允许SELECT语句
            normalized_query = query.strip().upper()
            if not normalized_query.startswith("SELECT"):
                return self._create_tool_result(
                    success=False,
                    error="安全限制：只允许执行SELECT查询语句"
                )

            db_connector = DatabaseConnector()
            db_connector.connect()
            results = db_connector.execute_query(query)
            db_connector.disconnect()
            return self._create_tool_result(
                success=True,
                data={"results": results, "count": len(results)},
                display_text=f"成功执行查询，返回 {len(results)} 条记录"
            )
        except Exception as e:
            return self._create_tool_result(
                success=False,
                error=str(e)
            )

    def _get_declaration(self):
        return FunctionDeclaration(
            name=self.name,
            description=self.description,
            parameters={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "要执行的SQL查询语句",
                    },
                },
                "required": ["query"]
            }
        )

    def _create_tool_result(self, success=True, data=None, error=None, display_text=None):
        """创建工具结果，使用 ADK 推荐的方式"""
        return {
            "success": success,
            "data": data or {},
            "error": error,
            "display_text": display_text or ("操作成功" if success else "操作失败")
        }


class GetColumnValuesTool(BaseTool):
    """获取字段唯一值的工具"""

    def __init__(self):
        super().__init__(
            name="get_column_values",
            description="获取指定表字段的去重值列表，用于学习文本型字段的值域",
        )

    async def run_async(
            self,
            args: dict, tool_context: ToolContext
    ):
        """获取字段唯一值"""
        try:
            table_name = args.get("table_name")
            column_name = args.get("column_name")
            limit = args.get("limit", setting.value_count_limit)

            if not table_name or not column_name:
                return self._create_tool_result(
                    success=False,
                    error="缺少表名或字段名参数"
                )

            db_connector = DatabaseConnector()
            db_connector.connect()
            values = db_connector.get_column_distinct_values(
                table_name, column_name, limit
            )
            
            return self._create_tool_result(
                success=True,
                data={
                    "table": table_name,
                    "column": column_name,
                    "values": values,
                    "count": len(values),
                },
                display_text=f"成功获取字段 '{column_name}' 的 {len(values)} 个唯一值"
            )
        except Exception as e:
            return self._create_tool_result(
                success=False,
                error=str(e)
            )

    def _get_declaration(self):
        return FunctionDeclaration(
            name=self.name,
            description=self.description,
            parameters={
                "type": "object",
                "properties": {
                    "table_name": {
                        "type": "string",
                        "description": "表名",
                    },
                    "column_name": {
                        "type": "string",
                        "description": "字段名",
                    },
                    "limit": {
                        "type": "integer",
                        "description": "最大返回数量",
                    },
                },
                "required": ["table_name", "column_name"]
            }
        )

    def _create_tool_result(self, success=True, data=None, error=None, display_text=None):
        """创建工具结果，使用 ADK 推荐的方式"""
        return {
            "success": success,
            "data": data or {},
            "error": error,
            "display_text": display_text or ("操作成功" if success else "操作失败")
        }
