"""
Neo4j 图数据库连接工具
用于存储和查询知识图谱数据
"""

import traceback
from typing import Any, Dict, List, Optional, Union, Callable
from dataclasses import dataclass
import json

from neo4j import GraphDatabase, Driver
from neo4j.exceptions import ServiceUnavailable, AuthError
from config.conf import setting
from utility import logger

from .base import Tool, ToolParameter, ToolResult
from google.adk.tools import BaseTool, ToolContext
from google.genai.types import FunctionDeclaration


DEFAULT_NEO4J_URI = setting.DEFAULT_NEO4J_URI
DEFAULT_NEO4J_USERNAME = setting.DEFAULT_NEO4J_USERNAME
DEFAULT_NEO4J_PASSWORD = setting.DEFAULT_NEO4J_PASSWORD
DEFAULT_NEO4J_DATABASE = setting.DEFAULT_NEO4J_DATABASE
DEFAULT_NEO4J_POOL_SIZE = setting.DEFAULT_NEO4J_POOL_SIZE
DEFAULT_VECTOR_DIMENSION = setting.DEFAULT_VECTOR_DIMENSION
DEFAULT_SIMILARITY_FUNCTION = setting.DEFAULT_SIMILARITY_FUNCTION

@dataclass
class NodeData:
    """节点数据"""
    id: Optional[int]
    labels: List[str]
    properties: Dict[str, Any]


@dataclass  
class RelationshipData:
    """关系数据"""
    id: Optional[int]
    type: str
    start_node: int
    end_node: int
    properties: Dict[str, Any]


class Neo4jConnector:
    """Neo4j 图数据库连接器"""
    
    def __init__(self, config: Dict[str, Any]={}):
        """
        初始化 Neo4j 连接器
        
        Args:
            config: Neo4j 配置字典
        """
        self.config = config
        self.driver: Optional[Driver] = None
        self.database = config.get("database", DEFAULT_NEO4J_DATABASE)
        
    def connect(self) -> bool:
        """建立数据库连接"""
        try:
            self.driver = GraphDatabase.driver(
                self.config.get("uri", DEFAULT_NEO4J_URI),
                auth=(
                    self.config.get("username", DEFAULT_NEO4J_USERNAME),
                    self.config.get("password", DEFAULT_NEO4J_PASSWORD)
                ),
                max_connection_pool_size=self.config.get("max_connection_pool_size", DEFAULT_NEO4J_POOL_SIZE),
                connection_timeout=self.config.get("connection_timeout", 30),
            )
            # 验证连接
            self.driver.verify_connectivity()
            return True
        except (ServiceUnavailable, AuthError) as e:
            raise ConnectionError(f"Neo4j 连接失败: {str(e)}")
    
    def disconnect(self):
        """断开连接"""
        if self.driver:
            self.driver.close()
            self.driver = None
    
    def execute_query(
        self, 
        query: str, 
        parameters: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        """执行 Cypher 查询"""
        if not self.driver:
            raise ConnectionError("Neo4j 未连接")
        
        with self.driver.session(database=self.database) as session:
            result = session.run(query, parameters or {})
            logger.info(f"{result}")
            return [record.data() for record in result]
    
    def execute_write(
        self, 
        query: str, 
        parameters: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """执行写入操作"""
        if not self.driver:
            raise ConnectionError("Neo4j 未连接")
        
        with self.driver.session(database=self.database) as session:
            result = session.run(query, parameters or {})
            summary = result.consume()
            return {
                "nodes_created": summary.counters.nodes_created,
                "nodes_deleted": summary.counters.nodes_deleted,
                "relationships_created": summary.counters.relationships_created,
                "relationships_deleted": summary.counters.relationships_deleted,
                "properties_set": summary.counters.properties_set,
            }
    
    # ============================================================
    # 实体操作方法
    # ============================================================
    
    def create_table_node(
        self, 
        table_name: str, 
        description: Optional[str] = None,
        properties: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """创建表节点"""
        query = """
        MERGE (t:Table {name: $name})
        SET t.description = $description
        SET t += $properties
        RETURN t
        """
        return self.execute_write(query, {
            "name": table_name,
            "description": description or "",
            "properties": properties or {},
        })
    
    def create_column_node(
        self,
        column_name: str,
        table_name: str,
        column_type: str,
        description: Optional[str] = None,
        date_format: Optional[str] = None,
        values: Optional[List[str]] = None,
        properties: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """创建字段节点并关联到表"""
        # 创建字段节点
        query = """
        MERGE (c:Column {name: $name, table: $table})
        SET c.type = $type
        SET c.description = $description
        SET c.date_format = $date_format
        SET c.sample_values = $values
        SET c.sample_value = $sample_value
        SET c += $properties
        WITH c
        MATCH (t:Table {name: $table})
        MERGE (t)-[:HAS_COLUMN]->(c)
        RETURN c
        """
        props = properties or {}
        sample_value = props.pop("sample_value", None)
        return self.execute_write(query, {
            "name": column_name,
            "table": table_name,
            "type": column_type,
            "description": description or "",
            "date_format": date_format,
            "values": values[:100] if values else [],  # 限制存储数量
            "sample_value": sample_value,
            "properties": props,
        })
    
    def create_sql_example_node(
        self,
        question: str,
        sql: str,
        description: Optional[str] = None,
    ) -> Dict[str, Any]:
        """创建SQL示例节点"""
        query = """
        MERGE (s:SQLExample {question: $question})
        SET s.sql = $sql
        SET s.description = $description
        RETURN s
        """
        return self.execute_write(query, {
            "question": question,
            "sql": sql,
            "description": description or "",
        })
    
    def create_indicator_node(
        self,
        name: str,
        description: str,
        formula: Optional[str] = None,
    ) -> Dict[str, Any]:
        """创建业务指标节点"""
        query = """
        MERGE (i:Indicator {name: $name})
        SET i.description = $description
        SET i.formula = $formula
        RETURN i
        """
        return self.execute_write(query, {
            "name": name,
            "description": description,
            "formula": formula or "",
        })
    
    # ============================================================
    # 关系操作方法
    # ============================================================
    
    def create_table_relationship(
        self,
        from_table: str,
        to_table: str,
        relationship_type: str = "RELATES_TO",
        properties: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """创建表与表之间的关系"""
        query = f"""
        MATCH (t1:Table {{name: $from_table}})
        MATCH (t2:Table {{name: $to_table}})
        MERGE (t1)-[r:{relationship_type}]->(t2)
        SET r += $properties
        RETURN r
        """
        return self.execute_write(query, {
            "from_table": from_table,
            "to_table": to_table,
            "properties": properties or {},
        })
    
    def link_sql_to_columns(
        self,
        question: str,
        table_columns: List[Dict[str, str]],
    ) -> Dict[str, Any]:
        """将SQL示例与涉及的字段建立关系"""
        query = """
        MATCH (s:SQLExample {question: $question})
        UNWIND $table_columns as tc
        MATCH (c:Column {name: tc.column, table: tc.table})
        MERGE (s)-[:USES_COLUMN]->(c)
        RETURN count(*) as relationships_created
        """
        return self.execute_write(query, {
            "question": question,
            "table_columns": table_columns,
        })
    
    def link_sql_to_indicator(
        self,
        question: str,
        indicator_name: str,
    ) -> Dict[str, Any]:
        """将SQL示例与业务指标建立关系"""
        query = """
        MATCH (s:SQLExample {question: $question})
        MATCH (i:Indicator {name: $indicator_name})
        MERGE (s)-[:COMPUTES]->(i)
        RETURN s, i
        """
        return self.execute_write(query, {
            "question": question,
            "indicator_name": indicator_name,
        })
    
    def link_indicator_to_columns(
        self,
        indicator_name: str,
        table_columns: List[Dict[str, str]],
    ) -> Dict[str, Any]:
        """将业务指标与涉及的字段建立关系"""
        query = """
        MATCH (i:Indicator {name: $indicator_name})
        UNWIND $table_columns as tc
        MATCH (c:Column {name: tc.column, table: tc.table})
        MERGE (i)-[:USES_COLUMN]->(c)
        RETURN count(*) as relationships_created
        """
        return self.execute_write(query, {
            "indicator_name": indicator_name,
            "table_columns": table_columns,
        })
    
    def link_indicators(
        self,
        from_indicator: str,
        to_indicator: str,
        relationship_type: str = "DEPENDS_ON",
    ) -> Dict[str, Any]:
        """建立指标与指标之间的关系"""
        query = f"""
        MATCH (i1:Indicator {{name: $from_indicator}})
        MATCH (i2:Indicator {{name: $to_indicator}})
        MERGE (i1)-[r:{relationship_type}]->(i2)
        RETURN r
        """
        return self.execute_write(query, {
            "from_indicator": from_indicator,
            "to_indicator": to_indicator,
        })
    
    def create_text_value_node(
        self,
        value: str,
        column_name: str,
        table_name: str,
        embedding: Optional[List[float]] = None,
    ) -> Dict[str, Any]:
        """
        创建文本型字段值节点并与字段建立关系
        
        实体类型: TextValue
        关系: (Column)-[:HAS_TEXT_VALUE]->(TextValue)
        """
        query = """
        MERGE (v:TextValue {value: $value, column: $column, table: $table})
        SET v.embedding = $embedding
        WITH v
        MATCH (c:Column {name: $column, table: $table})
        MERGE (c)-[:HAS_TEXT_VALUE]->(v)
        RETURN v
        """
        return self.execute_write(query, {
            "value": value,
            "column": column_name,
            "table": table_name,
            "embedding": embedding,
        })
    
    def create_date_value_node(
        self,
        value: str,
        date_format: str,
        column_name: str,
        table_name: str,
        year: Optional[int] = None,
        month: Optional[int] = None,
        day: Optional[int] = None,
        embedding: Optional[List[float]] = None,
    ) -> Dict[str, Any]:
        """
        创建日期型字段值节点并与字段建立关系
        
        实体类型: DateValue
        关系: (Column)-[:HAS_DATE_VALUE]->(DateValue)
        """
        query = """
        MERGE (v:DateValue {value: $value, column: $column, table: $table})
        SET v.format = $format
        SET v.year = $year
        SET v.month = $month
        SET v.day = $day
        SET v.embedding = $embedding
        WITH v
        MATCH (c:Column {name: $column, table: $table})
        MERGE (c)-[:HAS_DATE_VALUE]->(v)
        RETURN v
        """
        return self.execute_write(query, {
            "value": value,
            "format": date_format,
            "column": column_name,
            "table": table_name,
            "year": year,
            "month": month,
            "day": day,
            "embedding": embedding,
        })
    
    def batch_create_text_values(
        self,
        column_name: str,
        table_name: str,
        values: List[str],
    ) -> Dict[str, Any]:
        """批量创建文本型字段值节点"""
        query = """
        UNWIND $values AS val
        MERGE (v:TextValue {value: val, column: $column, table: $table})
        WITH v
        MATCH (c:Column {name: $column, table: $table})
        MERGE (c)-[:HAS_TEXT_VALUE]->(v)
        RETURN count(v) as created_count
        """
        result = self.execute_query(query, {
            "values": values,
            "column": column_name,
            "table": table_name,
        })
        return {"created_count": result[0]["created_count"] if result else 0}
    
    def batch_create_date_values(
        self,
        column_name: str,
        table_name: str,
        date_values: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """
        批量创建日期型字段值节点
        
        Args:
            date_values: [{value: str, format: str, year: int, month: int, day: int}]
        """
        query = """
        UNWIND $date_values AS dv
        MERGE (v:DateValue {value: dv.value, column: $column, table: $table})
        SET v.format = dv.format
        SET v.year = dv.year
        SET v.month = dv.month
        SET v.day = dv.day
        WITH v
        MATCH (c:Column {name: $column, table: $table})
        MERGE (c)-[:HAS_DATE_VALUE]->(v)
        RETURN count(v) as created_count
        """
        result = self.execute_query(query, {
            "date_values": date_values,
            "column": column_name,
            "table": table_name,
        })
        return {"created_count": result[0]["created_count"] if result else 0}
    
    # 保留旧方法名以兼容
    def create_column_value_node(
        self,
        value: str,
        column_name: str,
        table_name: str,
    ) -> Dict[str, Any]:
        """创建列值节点（兼容旧代码，实际创建 TextValue）"""
        return self.create_text_value_node(value, column_name, table_name)
    
    # ============================================================
    # 向量索引操作
    # ============================================================
    
    def create_vector_index(
        self,
        index_name: str,
        label: str,
        property_name: str,
        dimension: int = DEFAULT_VECTOR_DIMENSION,
        similarity_function: str = DEFAULT_SIMILARITY_FUNCTION,
    ) -> Dict[str, Any]:
        """创建向量索引"""
        query = f"""
        CREATE VECTOR INDEX {index_name} IF NOT EXISTS
        FOR (n:{label})
        ON (n.{property_name})
        OPTIONS {{
            indexConfig: {{
                `vector.dimensions`: {dimension},
                `vector.similarity_function`: '{similarity_function}'
            }}
        }}
        """
        return self.execute_write(query)
    
    def set_node_embedding(
        self,
        label: str,
        match_property: str,
        match_value: str,
        embedding: List[float],
        embedding_property: str = "embedding",
    ) -> Dict[str, Any]:
        """设置节点的向量嵌入"""
        query = f"""
        MATCH (n:{label} {{{match_property}: $match_value}})
        SET n.{embedding_property} = $embedding
        RETURN n
        """
        return self.execute_write(query, {
            "match_value": match_value,
            "embedding": embedding,
        })
    
    def vector_search(
        self,
        index_name: str,
        query_vector: List[float],
        top_k: int = 10,
    ) -> List[Dict[str, Any]]:
        """向量相似度搜索"""
        query = f"""
        CALL db.index.vector.queryNodes('{index_name}', {top_k}, $query_vector)
        YIELD node, score
        RETURN node, score
        ORDER BY score DESC
        """
        return self.execute_query(query, {"query_vector": query_vector})
    
    # ============================================================
    # 语义搜索方法（带关联信息）
    # ============================================================
    
    def semantic_search_tables_with_related(
        self,
        query_vector: List[float],
        top_k: int = 5,
    ) -> List[Dict[str, Any]]:
        """
        语义搜索表，并返回一跳关联的表
        
        Args:
            query_vector: 查询向量
            top_k: 返回数量
            
        Returns:
            匹配的表及其关联表信息
        """
        query = """
        CALL db.index.vector.queryNodes('table_embedding', $top_k, $query_vector)
        YIELD node as t, score
        OPTIONAL MATCH (t)-[r]-(related:Table)
        WITH t, score, collect(DISTINCT {
            name: related.name, 
            description: related.description,
            relationship: type(r)
        }) as related_tables
        RETURN t.name as table_name, 
               t.description as description,
               score,
               related_tables
        ORDER BY score DESC
        """
        # logger.info(f"Executing semantic search for tables with related info. Query: {query}")
        # logger.info(f"Parameters: query_vector length={query_vector}, top_k={top_k}")
        return self.execute_query(query, {
            "query_vector": query_vector,
            "top_k": top_k,
        })
    
    def semantic_search_columns_with_related(
        self,
        query_vector: List[float],
        top_k: int = 5,
    ) -> List[Dict[str, Any]]:
        """
        语义搜索字段，并返回所属表及一跳关联的表
        
        Args:
            query_vector: 查询向量
            top_k: 返回数量
            
        Returns:
            匹配的字段、所属表及关联表信息（包含 date_format 和 sample_value）
        """
        query = """
        CALL db.index.vector.queryNodes('column_embedding', $top_k, $query_vector)
        YIELD node as c, score
        MATCH (t:Table)-[:HAS_COLUMN]->(c)
        OPTIONAL MATCH (t)-[r]-(related:Table)
        WITH c, t, score, collect(DISTINCT {
            name: related.name,
            description: related.description,
            relationship: type(r)
        }) as related_tables
        RETURN c.name as column_name,
               c.type as column_type,
               c.description as column_description,
               c.date_format as date_format,
               c.sample_value as sample_value,
               t.name as table_name,
               t.description as table_description,
               score,
               related_tables
        ORDER BY score DESC
        """
        return self.execute_query(query, {
            "query_vector": query_vector,
            "top_k": top_k,
        })
    
    def semantic_search_text_values_with_related(
        self,
        query_vector: List[float],
        top_k: int = 10,
    ) -> List[Dict[str, Any]]:
        """
        语义搜索文本值，并返回关联的字段、表及一跳关联的表
        
        Args:
            query_vector: 查询向量
            top_k: 返回数量
            
        Returns:
            匹配的文本值及其关联信息
        """
        query = """
        CALL db.index.vector.queryNodes('text_value_embedding', $top_k, $query_vector)
        YIELD node as v, score
        MATCH (c:Column)-[:HAS_TEXT_VALUE]->(v)
        MATCH (t:Table)-[:HAS_COLUMN]->(c)
        OPTIONAL MATCH (t)-[r]-(related:Table)
        WITH v, c, t, score, collect(DISTINCT {
            name: related.name,
            description: related.description,
            relationship: type(r)
        }) as related_tables
        RETURN v.value as value,
               c.name as column_name,
               c.type as column_type,
               t.name as table_name,
               t.description as table_description,
               score,
               related_tables
        ORDER BY score DESC
        """
        return self.execute_query(query, {
            "query_vector": query_vector,
            "top_k": top_k,
        })

    def semantic_search_indicators_with_related(
        self,
        query_vector: List[float],
        top_k: int = 5,
    ) -> List[Dict[str, Any]]:
        """语义搜索业务指标，并返回关联字段。"""
        query = """
        CALL db.index.vector.queryNodes('indicator_embedding', $top_k, $query_vector)
        YIELD node as i, score
        OPTIONAL MATCH (i)-[:USES_COLUMN]->(c:Column)
        WITH i, score, collect(DISTINCT {
            tableName: c.table,
            columnName: c.name,
            type: c.type,
            description: c.description
        }) as related_columns
        RETURN i.name as name,
               i.description as description,
               i.formula as formula,
               score,
               related_columns
        ORDER BY score DESC
        """
        return self.execute_query(query, {
            "query_vector": query_vector,
            "top_k": top_k,
        })

    def semantic_search_sql_examples_with_related(
        self,
        query_vector: List[float],
        top_k: int = 5,
    ) -> List[Dict[str, Any]]:
        """语义搜索 Query+SQL 示例，并返回关联字段。"""
        query = """
        CALL db.index.vector.queryNodes('sql_embedding', $top_k, $query_vector)
        YIELD node as s, score
        OPTIONAL MATCH (s)-[:USES_COLUMN]->(c:Column)
        WITH s, score, collect(DISTINCT {
            tableName: c.table,
            columnName: c.name,
            type: c.type,
            description: c.description
        }) as related_columns
        RETURN s.question as question,
               s.sql as sql,
               s.description as description,
               score,
               related_columns
        ORDER BY score DESC
        """
        return self.execute_query(query, {
            "query_vector": query_vector,
            "top_k": top_k,
        })

    # ============================================================
    # 全文搜索方法（与向量搜索配合构成混合检索）
    # ============================================================

    def fulltext_search_tables_with_related(
        self,
        query_text: str,
        top_k: int = 5,
    ) -> List[Dict[str, Any]]:
        """
        全文搜索表，并返回一跳关联的表
        """
        query = """
        CALL db.index.fulltext.queryNodes('table_fts', $query_text)
        YIELD node as t, score
        OPTIONAL MATCH (t)-[r]-(related:Table)
        WITH t, score, collect(DISTINCT {
            name: related.name,
            description: related.description,
            relationship: type(r)
        }) as related_tables
        RETURN t.name as table_name,
               t.description as description,
               score,
               related_tables
        ORDER BY score DESC
        LIMIT $top_k
        """
        return self.execute_query(query, {
            "query_text": query_text,
            "top_k": top_k,
        })

    def fulltext_search_columns_with_related(
        self,
        query_text: str,
        top_k: int = 5,
    ) -> List[Dict[str, Any]]:
        """
        全文搜索字段，并返回所属表及一跳关联的表
        """
        query = """
        CALL db.index.fulltext.queryNodes('column_fts', $query_text)
        YIELD node as c, score
        MATCH (t:Table)-[:HAS_COLUMN]->(c)
        OPTIONAL MATCH (t)-[r]-(related:Table)
        WITH c, t, score, collect(DISTINCT {
            name: related.name,
            description: related.description,
            relationship: type(r)
        }) as related_tables
        RETURN c.name as column_name,
               c.type as column_type,
               c.description as column_description,
               c.date_format as date_format,
               c.sample_value as sample_value,
               t.name as table_name,
               t.description as table_description,
               score,
               related_tables
        ORDER BY score DESC
        LIMIT $top_k
        """
        return self.execute_query(query, {
            "query_text": query_text,
            "top_k": top_k,
        })

    def fulltext_search_text_values_with_related(
        self,
        query_text: str,
        top_k: int = 10,
    ) -> List[Dict[str, Any]]:
        """
        全文搜索文本值，并返回关联的字段、表及一跳关联的表
        """
        query = """
        CALL db.index.fulltext.queryNodes('text_value_fts', $query_text)
        YIELD node as v, score
        MATCH (c:Column)-[:HAS_TEXT_VALUE]->(v)
        MATCH (t:Table)-[:HAS_COLUMN]->(c)
        OPTIONAL MATCH (t)-[r]-(related:Table)
        WITH v, c, t, score, collect(DISTINCT {
            name: related.name,
            description: related.description,
            relationship: type(r)
        }) as related_tables
        RETURN v.value as value,
               c.name as column_name,
               c.type as column_type,
               t.name as table_name,
               t.description as table_description,
               score,
               related_tables
        ORDER BY score DESC
        LIMIT $top_k
        """
        return self.execute_query(query, {
            "query_text": query_text,
            "top_k": top_k,
        })

    def fulltext_search_indicators_with_related(
        self,
        query_text: str,
        top_k: int = 5,
    ) -> List[Dict[str, Any]]:
        """全文搜索业务指标，并返回关联字段。"""
        query = """
        CALL db.index.fulltext.queryNodes('indicator_fts', $query_text)
        YIELD node as i, score
        OPTIONAL MATCH (i)-[:USES_COLUMN]->(c:Column)
        WITH i, score, collect(DISTINCT {
            tableName: c.table,
            columnName: c.name,
            type: c.type,
            description: c.description
        }) as related_columns
        RETURN i.name as name,
               i.description as description,
               i.formula as formula,
               score,
               related_columns
        ORDER BY score DESC
        LIMIT $top_k
        """
        return self.execute_query(query, {
            "query_text": query_text,
            "top_k": top_k,
        })

    def fulltext_search_sql_examples_with_related(
        self,
        query_text: str,
        top_k: int = 5,
    ) -> List[Dict[str, Any]]:
        """全文搜索 Query+SQL 示例，并返回关联字段。"""
        query = """
        CALL db.index.fulltext.queryNodes('sql_example_fts', $query_text)
        YIELD node as s, score
        OPTIONAL MATCH (s)-[:USES_COLUMN]->(c:Column)
        WITH s, score, collect(DISTINCT {
            tableName: c.table,
            columnName: c.name,
            type: c.type,
            description: c.description
        }) as related_columns
        RETURN s.question as question,
               s.sql as sql,
               s.description as description,
               score,
               related_columns
        ORDER BY score DESC
        LIMIT $top_k
        """
        return self.execute_query(query, {
            "query_text": query_text,
            "top_k": top_k,
        })

    def semantic_search_date_values_with_related(
        self,
        query_vector: List[float],
        top_k: int = 10,
    ) -> List[Dict[str, Any]]:
        """
        语义搜索日期值，并返回关联的字段、表及一跳关联的表
        
        Args:
            query_vector: 查询向量
            top_k: 返回数量
            
        Returns:
            匹配的日期值及其关联信息
        """
        query = """
        CALL db.index.vector.queryNodes('date_value_embedding', $top_k, $query_vector)
        YIELD node as v, score
        MATCH (c:Column)-[:HAS_DATE_VALUE]->(v)
        MATCH (t:Table)-[:HAS_COLUMN]->(c)
        OPTIONAL MATCH (t)-[r]-(related:Table)
        WITH v, c, t, score, collect(DISTINCT {
            name: related.name,
            description: related.description,
            relationship: type(r)
        }) as related_tables
        RETURN v.value as date_value,
               v.year as year,
               v.month as month,
               v.day as day,
               c.name as column_name,
               t.name as table_name,
               t.description as table_description,
               score,
               related_tables
        ORDER BY score DESC
        """
        return self.execute_query(query, {
            "query_vector": query_vector,
            "top_k": top_k,
        })
    
    def semantic_search_all_with_related(
        self,
        query_vector: List[float],
        search_type: str = "all",
        top_k: int = 5,
    ) -> Dict[str, List[Dict[str, Any]]]:
        """
        综合语义搜索，搜索表、字段、文本值
        
        Args:
            query_vector: 查询向量
            search_type: 搜索类型 (all, table, column, value, indicator, sql)
            top_k: 每种类型返回数量
            
        Returns:
            各类型的搜索结果
        """
        results = {}
        
        if search_type in ["all", "table"]:
            try:
                results["tables"] = self.semantic_search_tables_with_related(query_vector, top_k)
            except:
                traceback.print_exc()
        
        if search_type in ["all", "column"]:
            try:
                results["columns"] = self.semantic_search_columns_with_related(query_vector, top_k)
            except:
                traceback.print_exc()
        
        if search_type in ["all", "value"]:
            try:
                results["text_values"] = self.semantic_search_text_values_with_related(query_vector, top_k)
            except:
                traceback.print_exc()
        
        return results

    def _get_result_key(self, item: Dict[str, Any]) -> str:
        """根据结果类型生成唯一键，用于 RRF 去重"""
        if "column_name" in item and "value" in item:
            return f"{item.get('table_name', '')}|{item.get('column_name', '')}|{item.get('value', '')}"
        elif "column_name" in item:
            return f"{item.get('table_name', '')}|{item.get('column_name', '')}"
        else:
            return item.get("table_name", "")

    def _rrf_fusion(
        self,
        vector_results: List[Dict[str, Any]],
        fulltext_results: List[Dict[str, Any]],
        top_k: int,
        k: int = 60,
    ) -> List[Dict[str, Any]]:
        """
        RRF (Reciprocal Rank Fusion) 融合向量检索和全文检索结果

        RRF_score(d) = sum(1 / (k + rank_i(d)))
        """
        scores: Dict[str, float] = {}
        details: Dict[str, Dict[str, Any]] = {}

        for rank, item in enumerate(vector_results, 1):
            key = self._get_result_key(item)
            scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank)
            details[key] = item

        for rank, item in enumerate(fulltext_results, 1):
            key = self._get_result_key(item)
            scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank)
            if key not in details:
                details[key] = item

        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return [details[key] for key, _ in ranked[:top_k]]

    def hybrid_semantic_search_all_with_related(
        self,
        query_text: str,
        query_vector: List[float],
        search_type: str = "all",
        top_k: int = 5,
    ) -> Dict[str, List[Dict[str, Any]]]:
        """
        混合语义搜索：向量检索 + 全文检索，使用 RRF 融合结果

        Args:
            query_text: 查询文本（用于全文检索）
            query_vector: 查询向量（用于向量检索）
            search_type: 搜索类型 (all, table, column, value)
            top_k: 每种类型最终返回数量

        Returns:
            各类型的融合搜索结果
        """
        self._try_init_fulltext_indexes()

        results: Dict[str, List[Dict[str, Any]]] = {}
        fetch_k = top_k * 2  # 扩大召回量供 RRF 融合

        if search_type in ["all", "table"]:
            try:
                vector_tables = self.semantic_search_tables_with_related(query_vector, fetch_k)
                try:
                    fts_tables = self.fulltext_search_tables_with_related(query_text, fetch_k)
                    results["tables"] = self._rrf_fusion(vector_tables, fts_tables, top_k)
                except Exception:
                    results["tables"] = vector_tables[:top_k]
            except Exception:
                pass

        if search_type in ["all", "column"]:
            try:
                vector_columns = self.semantic_search_columns_with_related(query_vector, fetch_k)
                try:
                    fts_columns = self.fulltext_search_columns_with_related(query_text, fetch_k)
                    results["columns"] = self._rrf_fusion(vector_columns, fts_columns, top_k)
                except Exception:
                    results["columns"] = vector_columns[:top_k]
            except Exception:
                pass

        if search_type in ["all", "value"]:
            try:
                vector_values = self.semantic_search_text_values_with_related(query_vector, fetch_k)
                try:
                    fts_values = self.fulltext_search_text_values_with_related(query_text, fetch_k)
                    results["text_values"] = self._rrf_fusion(vector_values, fts_values, top_k)
                except Exception:
                    results["text_values"] = vector_values[:top_k]
            except Exception:
                pass

        if search_type in ["all", "indicator"]:
            try:
                vector_indicators = self.semantic_search_indicators_with_related(query_vector, fetch_k)
                try:
                    fts_indicators = self.fulltext_search_indicators_with_related(query_text, fetch_k)
                    results["indicators"] = self._rrf_fusion(vector_indicators, fts_indicators, top_k)
                except Exception:
                    results["indicators"] = vector_indicators[:top_k]
            except Exception:
                pass

        if search_type in ["all", "sql", "fewshot"]:
            try:
                vector_sql_examples = self.semantic_search_sql_examples_with_related(query_vector, fetch_k)
                try:
                    fts_sql_examples = self.fulltext_search_sql_examples_with_related(query_text, fetch_k)
                    results["sql_examples"] = self._rrf_fusion(vector_sql_examples, fts_sql_examples, top_k)
                except Exception:
                    results["sql_examples"] = vector_sql_examples[:top_k]
            except Exception:
                pass

        return results

    # ============================================================
    # 增强的向量操作方法
    # ============================================================
    
    def create_table_node_with_embedding(
        self,
        table_name: str,
        description: Optional[str] = None,
        embedding: Optional[List[float]] = None,
        properties: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """创建表节点并设置向量嵌入"""
        query = """
        MERGE (t:Table {name: $name})
        SET t.description = $description
        SET t.embedding = $embedding
        SET t += $properties
        RETURN t
        """
        return self.execute_write(query, {
            "name": table_name,
            "description": description or "",
            "embedding": embedding,
            "properties": properties or {},
        })
    
    def create_column_node_with_embedding(
        self,
        column_name: str,
        table_name: str,
        column_type: str,
        description: Optional[str] = None,
        embedding: Optional[List[float]] = None,
        date_format: Optional[str] = None,
        values: Optional[List[str]] = None,
        properties: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """创建字段节点并设置向量嵌入"""
        query = """
        MERGE (c:Column {name: $name, table: $table})
        SET c.type = $type
        SET c.description = $description
        SET c.embedding = $embedding
        SET c.date_format = $date_format
        SET c.sample_values = $values
        SET c.sample_value = $sample_value
        SET c += $properties
        WITH c
        MATCH (t:Table {name: $table})
        MERGE (t)-[:HAS_COLUMN]->(c)
        RETURN c
        """
        props = properties.copy() if properties else {}
        sample_value = props.pop("sample_value", None)
        return self.execute_write(query, {
            "name": column_name,
            "table": table_name,
            "type": column_type,
            "description": description or "",
            "embedding": embedding,
            "date_format": date_format,
            "values": values[:100] if values else [],
            "sample_value": sample_value,
            "properties": props,
        })
    
    def create_sql_example_node_with_embedding(
        self,
        question: str,
        sql: str,
        embedding: Optional[List[float]] = None,
        description: Optional[str] = None,
    ) -> Dict[str, Any]:
        """创建SQL示例节点并设置向量嵌入"""
        query = """
        MERGE (s:SQLExample {question: $question})
        SET s.sql = $sql
        SET s.description = $description
        SET s.embedding = $embedding
        RETURN s
        """
        return self.execute_write(query, {
            "question": question,
            "sql": sql,
            "description": description or "",
            "embedding": embedding,
        })
    
    def create_indicator_node_with_embedding(
        self,
        name: str,
        description: str,
        embedding: Optional[List[float]] = None,
        formula: Optional[str] = None,
    ) -> Dict[str, Any]:
        """创建业务指标节点并设置向量嵌入"""
        query = """
        MERGE (i:Indicator {name: $name})
        SET i.description = $description
        SET i.formula = $formula
        SET i.embedding = $embedding
        RETURN i
        """
        return self.execute_write(query, {
            "name": name,
            "description": description,
            "formula": formula or "",
            "embedding": embedding,
        })
    
    def batch_set_embeddings(
        self,
        label: str,
        match_property: str,
        embeddings_data: List[Dict[str, Any]],
        embedding_property: str = "embedding",
    ) -> Dict[str, Any]:
        """
        批量设置节点的向量嵌入
        
        Args:
            label: 节点标签
            match_property: 匹配属性名
            embeddings_data: 列表，每项包含 {match_value: str, embedding: List[float]}
            embedding_property: 存储向量的属性名
            
        Returns:
            执行统计信息
        """
        query = f"""
        UNWIND $data AS item
        MATCH (n:{label} {{{match_property}: item.match_value}})
        SET n.{embedding_property} = item.embedding
        RETURN count(n) as updated_count
        """
        result = self.execute_query(query, {"data": embeddings_data})
        return {"updated_count": result[0]["updated_count"] if result else 0}
    
    def init_all_vector_indexes(self, dimension: int = DEFAULT_VECTOR_DIMENSION) -> Dict[str, Any]:
        """
        初始化所有实体类型的向量索引
        
        Args:
            dimension: 向量维度
            
        Returns:
            创建的索引信息
        """
        indexes = [
            ("table_embedding", "Table", "embedding"),
            ("column_embedding", "Column", "embedding"),
            ("sql_embedding", "SQLExample", "embedding"),
            ("indicator_embedding", "Indicator", "embedding"),
            ("text_value_embedding", "TextValue", "embedding"),
            ("date_value_embedding", "DateValue", "embedding"),
        ]
        
        results = {}
        for index_name, label, property_name in indexes:
            try:
                self.create_vector_index(index_name, label, property_name, dimension)
                results[index_name] = "created"
            except Exception as e:
                results[index_name] = f"error: {str(e)}"
        
        return results

    def init_all_fulltext_indexes(self) -> Dict[str, Any]:
        """
        初始化所有实体类型的全文索引
        
        索引字段：
        - table_fts: 表名 + 表描述
        - column_fts: 字段名 + 字段描述
        - text_value_fts: 字段值
        """
        indexes = [
            ("table_fts", "Table", ["name", "description"]),
            ("column_fts", "Column", ["name", "description"]),
            ("text_value_fts", "TextValue", ["value"]),
            ("indicator_fts", "Indicator", ["name", "description", "formula"]),
            ("sql_example_fts", "SQLExample", ["question", "description", "sql"]),
        ]
        results = {}
        for index_name, label, properties in indexes:
            try:
                prop_list = ", ".join(f"n.{p}" for p in properties)
                query = f"""
                CREATE FULLTEXT INDEX {index_name} IF NOT EXISTS
                FOR (n:{label})
                ON EACH [{prop_list}]
                """
                self.execute_write(query)
                results[index_name] = "created"
            except Exception as e:
                results[index_name] = f"error: {str(e)}"
        return results

    _fts_indexes_initialized = False

    def _try_init_fulltext_indexes(self):
        """首次调用时自动创建全文索引（失败则静默降级为纯向量检索）"""
        if Neo4jConnector._fts_indexes_initialized:
            return
        try:
            self.init_all_fulltext_indexes()
            logger.info("[NEO4J] 全文索引创建成功")
        except Exception as e:
            logger.warning(f"[NEO4J] 全文索引创建失败（将降级为纯向量检索）: {e}")
        Neo4jConnector._fts_indexes_initialized = True

    # ============================================================
    # 查询方法
    # ============================================================
    
    def get_all_tables(self) -> List[Dict[str, Any]]:
        """获取所有表节点"""
        query = """
        MATCH (t:Table)
        OPTIONAL MATCH (t)-[:HAS_COLUMN]->(c:Column)
        RETURN t.name as table_name, t.description as description,
               collect({name: c.name, type: c.type}) as columns
        """
        return self.execute_query(query)
    
    def get_table_columns(self, table_name: str) -> List[Dict[str, Any]]:
        """获取表的所有字段"""
        query = """
        MATCH (t:Table {name: $table_name})-[:HAS_COLUMN]->(c:Column)
        RETURN c.name as name, c.type as type, c.description as description,
               c.date_format as date_format, c.sample_values as sample_values
        """
        return self.execute_query(query, {"table_name": table_name})
    
    def find_related_tables(self, table_name: str) -> List[Dict[str, Any]]:
        """查找与指定表相关的表"""
        query = """
        MATCH (t:Table {name: $table_name})-[r]-(related:Table)
        RETURN related.name as table_name, type(r) as relationship_type
        """
        return self.execute_query(query, {"table_name": table_name})
    
    def search_by_column_value(self, value: str) -> List[Dict[str, Any]]:
        """通过列值搜索相关字段和表（兼容旧代码）"""
        return self.search_by_text_value(value)
    
    def get_sql_examples_for_indicator(self, indicator_name: str) -> List[Dict[str, Any]]:
        """获取计算指定指标的SQL示例"""
        query = """
        MATCH (s:SQLExample)-[:COMPUTES]->(i:Indicator {name: $indicator_name})
        RETURN s.question as question, s.sql as sql
        """
        return self.execute_query(query, {"indicator_name": indicator_name})
    
    # ============================================================
    # TextValue 和 DateValue 查询方法
    # ============================================================
    
    def search_by_text_value(self, value: str) -> List[Dict[str, Any]]:
        """通过文本值搜索相关字段和表"""
        query = """
        MATCH (v:TextValue {value: $value})<-[:HAS_TEXT_VALUE]-(c:Column)<-[:HAS_COLUMN]-(t:Table)
        RETURN t.name as table_name, c.name as column_name, c.type as column_type, v.value as value
        """
        return self.execute_query(query, {"value": value})
    
    def search_text_values_like(self, pattern: str) -> List[Dict[str, Any]]:
        """模糊搜索文本值"""
        query = """
        MATCH (v:TextValue)<-[:HAS_TEXT_VALUE]-(c:Column)<-[:HAS_COLUMN]-(t:Table)
        WHERE v.value CONTAINS $pattern
        RETURN t.name as table_name, c.name as column_name, v.value as value
        LIMIT 50
        """
        return self.execute_query(query, {"pattern": pattern})
    
    def get_all_text_values(self, table_name: str = None, column_name: str = None) -> List[Dict[str, Any]]:
        """获取所有文本值"""
        if table_name and column_name:
            query = """
            MATCH (v:TextValue {table: $table, column: $column})
            RETURN v.value as value, v.table as table_name, v.column as column_name
            """
            return self.execute_query(query, {"table": table_name, "column": column_name})
        elif table_name:
            query = """
            MATCH (v:TextValue {table: $table})
            RETURN v.value as value, v.table as table_name, v.column as column_name
            """
            return self.execute_query(query, {"table": table_name})
        else:
            query = """
            MATCH (v:TextValue)
            RETURN v.value as value, v.table as table_name, v.column as column_name
            LIMIT 100
            """
            return self.execute_query(query)
    
    def search_by_date_value(
        self,
        year: Optional[int] = None,
        month: Optional[int] = None,
        day: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """通过日期搜索相关字段和表"""
        conditions = []
        params = {}
        
        if year is not None:
            conditions.append("v.year = $year")
            params["year"] = year
        if month is not None:
            conditions.append("v.month = $month")
            params["month"] = month
        if day is not None:
            conditions.append("v.day = $day")
            params["day"] = day
        
        where_clause = " AND ".join(conditions) if conditions else "true"
        
        query = f"""
        MATCH (v:DateValue)<-[:HAS_DATE_VALUE]-(c:Column)<-[:HAS_COLUMN]-(t:Table)
        WHERE {where_clause}
        RETURN t.name as table_name, c.name as column_name, 
               v.value as date_value, v.format as date_format,
               v.year as year, v.month as month, v.day as day
        LIMIT 100
        """
        return self.execute_query(query, params)
    
    def get_date_values_in_range(
        self,
        table_name: str,
        column_name: str,
        start_year: int,
        end_year: int,
    ) -> List[Dict[str, Any]]:
        """获取指定年份范围内的日期值"""
        query = """
        MATCH (v:DateValue {table: $table, column: $column})
        WHERE v.year >= $start_year AND v.year <= $end_year
        RETURN v.value as date_value, v.year as year, v.month as month, v.day as day
        ORDER BY v.year, v.month, v.day
        """
        return self.execute_query(query, {
            "table": table_name,
            "column": column_name,
            "start_year": start_year,
            "end_year": end_year,
        })
    
    def get_all_date_values(self, table_name: str = None, column_name: str = None) -> List[Dict[str, Any]]:
        """获取所有日期值"""
        if table_name and column_name:
            query = """
            MATCH (v:DateValue {table: $table, column: $column})
            RETURN v.value as date_value, v.format as date_format,
                   v.year as year, v.month as month, v.day as day,
                   v.table as table_name, v.column as column_name
            ORDER BY v.year, v.month, v.day
            """
            return self.execute_query(query, {"table": table_name, "column": column_name})
        elif table_name:
            query = """
            MATCH (v:DateValue {table: $table})
            RETURN v.value as date_value, v.format as date_format,
                   v.year as year, v.month as month, v.day as day,
                   v.table as table_name, v.column as column_name
            ORDER BY v.year, v.month, v.day
            """
            return self.execute_query(query, {"table": table_name})
        else:
            query = """
            MATCH (v:DateValue)
            RETURN v.value as date_value, v.format as date_format,
                   v.year as year, v.month as month, v.day as day,
                   v.table as table_name, v.column as column_name
            LIMIT 100
            """
            return self.execute_query(query)
    
    def get_columns_by_text_value(self, value: str) -> List[Dict[str, Any]]:
        """根据文本值找到对应的字段"""
        query = """
        MATCH (v:TextValue {value: $value})<-[:HAS_TEXT_VALUE]-(c:Column)<-[:HAS_COLUMN]-(t:Table)
        RETURN t.name as table_name, c.name as column_name, c.type as column_type, c.description as description
        """
        return self.execute_query(query, {"value": value})
    
    def get_columns_by_date_year(self, year: int) -> List[Dict[str, Any]]:
        """根据年份找到对应的日期字段"""
        query = """
        MATCH (v:DateValue {year: $year})<-[:HAS_DATE_VALUE]-(c:Column)<-[:HAS_COLUMN]-(t:Table)
        RETURN DISTINCT t.name as table_name, c.name as column_name, c.type as column_type
        """
        return self.execute_query(query, {"year": year})


# ============================================================
# Google ADK Tool 定义
# ============================================================

class SaveSchemaToGraphTool(BaseTool):
    """将数据库结构保存到图数据库的工具"""
    
    def __init__(self, neo4j_connector: Neo4jConnector):
        super().__init__(
            name="save_schema_to_graph",
            description="将关系型数据库的表结构信息保存到Neo4j图数据库中，建立表、字段之间的关系",
        )
        self.neo4j = neo4j_connector
    
    async def run_async(
        self,
        args: dict,
        tool_context: ToolContext
    ):
        """保存结构到图数据库"""
        try:
            tables = args.get("tables", [])
            relationships = args.get("relationships", [])
            
            stats = {
                "tables_created": 0,
                "columns_created": 0,
                "relationships_created": 0,
            }
            
            # 创建表和字段节点
            for table in tables:
                self.neo4j.create_table_node(
                    table["name"],
                    table.get("description"),
                )
                stats["tables_created"] += 1
                
                for column in table.get("columns", []):
                    self.neo4j.create_column_node(
                        column["name"],
                        table["name"],
                        column.get("type", "unknown"),
                        column.get("description"),
                        column.get("date_format"),
                        column.get("sample_values"),
                    )
                    stats["columns_created"] += 1
            
            # 创建表关系
            if relationships:
                for rel in relationships:
                    self.neo4j.create_table_relationship(
                        rel["from_table"],
                        rel["to_table"],
                        rel.get("type", "FOREIGN_KEY"),
                        {
                            "from_columns": rel.get("from_columns"),
                            "to_columns": rel.get("to_columns"),
                        }
                    )
                    stats["relationships_created"] += 1
            
            return self._create_tool_result(
                success=True,
                data=stats,
                display_text=f"成功保存了 {len(tables)} 个表的结构信息到图数据库"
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
                    "tables": {
                        "type": "array",
                        "description": "表结构信息数组，包含表名、字段等信息",
                    },
                    "relationships": {
                        "type": "array",
                        "description": "表之间的关系数组",
                    },
                },
                "required": ["tables"]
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


class SaveSQLExampleTool(BaseTool):
    """保存SQL示例到图数据库的工具"""
    
    def __init__(self, neo4j_connector: Neo4jConnector):
        super().__init__(
            name="save_sql_example",
            description="将问答SQL示例保存到Neo4j图数据库，并建立与字段、指标的关系",
        )
        self.neo4j = neo4j_connector
    
    async def run_async(
        self,
        args: dict,
        tool_context: ToolContext
    ):
        """保存SQL示例"""
        try:
            question = args.get("question")
            sql = args.get("sql")
            related_columns = args.get("related_columns", [])
            related_indicators = args.get("related_indicators", [])
            
            if not question or not sql:
                return self._create_tool_result(
                    success=False,
                    error="缺少问题描述或SQL语句参数"
                )
            
            # 创建SQL示例节点
            self.neo4j.create_sql_example_node(question, sql)
            
            # 关联字段
            if related_columns:
                self.neo4j.link_sql_to_columns(question, related_columns)
            
            # 关联指标
            if related_indicators:
                for indicator in related_indicators:
                    self.neo4j.link_sql_to_indicator(question, indicator)
            
            return self._create_tool_result(
                success=True,
                data={"question": question, "saved": True},
                display_text=f"成功保存SQL示例: {question}"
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
                    "question": {
                        "type": "string",
                        "description": "问题描述/问法",
                    },
                    "sql": {
                        "type": "string",
                        "description": "对应的SQL语句",
                    },
                    "related_columns": {
                        "type": "array",
                        "description": "涉及的字段列表，格式: [{table: '', column: ''}]",
                    },
                    "related_indicators": {
                        "type": "array",
                        "description": "涉及的业务指标名称列表",
                    },
                },
                "required": ["question", "sql"]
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


class SaveIndicatorTool(BaseTool):
    """保存业务指标到图数据库的工具"""
    
    def __init__(self, neo4j_connector: Neo4jConnector):
        super().__init__(
            name="save_indicator",
            description="将业务指标保存到Neo4j图数据库，包括指标描述、计算公式，并建立与字段的关系",
        )
        self.neo4j = neo4j_connector
    
    async def run_async(
        self,
        args: dict,
        tool_context: ToolContext
    ):
        """保存业务指标"""
        try:
            name = args.get("name")
            description = args.get("description")
            formula = args.get("formula")
            related_columns = args.get("related_columns", [])
            depends_on = args.get("depends_on", [])
            
            if not name or not description:
                return self._create_tool_result(
                    success=False,
                    error="缺少指标名称或描述参数"
                )
            
            # 创建指标节点
            self.neo4j.create_indicator_node(name, description, formula)
            
            # 关联字段
            if related_columns:
                self.neo4j.link_indicator_to_columns(name, related_columns)
            
            # 关联依赖指标
            if depends_on:
                for dep_indicator in depends_on:
                    self.neo4j.link_indicators(name, dep_indicator, "DEPENDS_ON")
            
            return self._create_tool_result(
                success=True,
                data={"indicator": name, "saved": True},
                display_text=f"成功保存业务指标: {name}"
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
                    "name": {
                        "type": "string",
                        "description": "指标名称",
                    },
                    "description": {
                        "type": "string",
                        "description": "指标描述",
                    },
                    "formula": {
                        "type": "string",
                        "description": "计算公式",
                    },
                    "related_columns": {
                        "type": "array",
                        "description": "涉及的字段列表，格式: [{table: '', column: ''}]",
                    },
                    "depends_on": {
                        "type": "array",
                        "description": "依赖的其他指标名称列表",
                    },
                },
                "required": ["name", "description"]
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


class QueryGraphTool(BaseTool):
    """查询图数据库的工具"""
    
    def __init__(self, neo4j_connector: Neo4jConnector):
        super().__init__(
            name="query_graph",
            description="执行Cypher查询语句查询Neo4j图数据库",
        )
        self.neo4j = neo4j_connector
    
    async def run_async(
        self,
        args: dict,
        tool_context: ToolContext
    ):
        """执行图查询"""
        try:
            query = args.get("query")
            parameters = args.get("parameters", {})
            
            if not query:
                return self._create_tool_result(
                    success=False,
                    error="缺少查询语句参数"
                )
            
            results = self.neo4j.execute_query(query, parameters)
            
            return self._create_tool_result(
                success=True,
                data={"results": results, "count": len(results)},
                display_text=f"成功执行查询，返回 {len(results)} 条结果"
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
                        "description": "Cypher查询语句",
                    },
                    "parameters": {
                        "type": "object",
                        "description": "查询参数",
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


class SemanticSearchTool(BaseTool):
    """语义向量搜索工具（支持按类型定向搜索）"""
    
    def __init__(self):
        super().__init__(
            name="semantic_search",
            description="""
在知识图谱中语义搜索相关的表、字段和值。
- 输入查询文本，自动向量化后在 Neo4j 向量索引中搜索匹配的实体。
- 每种匹配结果会包含一跳关联信息（关联表、所属表等）。
- 支持定向搜索特定类型的实体，以便在初次搜索结果不足时进行补充检索。

参数说明：
- query: 搜索查询文本（必填）
- search_type: 搜索类型，可选 'all'(默认), 'table', 'column', 'value', 'indicator', 'sql'
  - 'table': 仅搜索表和一跳关联表
  - 'column': 搜索字段及其所属表和一跳关联表
  - 'value': 搜索文本值和关联字段、表及一跳关联表
  - 'indicator': 搜索已配置的业务指标
  - 'sql': 搜索已配置的 Query+SQL 示例
  - 'all': 同时搜索以上所有类型
- top_k: 每种类型返回的最大数量（默认3，可调整范围1-10）
            """.strip(),
        )
        
    
    async def run_async(
        self,
        args: dict,
        tool_context: ToolContext
    ):
        """执行语义搜索"""
        try:
            import asyncio
            import sys
            import os
            import traceback

            # 添加项目路径以导入必要的模块
            sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

            query = args.get("query")
            top_k = args.get("top_k", 3)
            search_type = args.get("search_type", "all")
            # 验证 search_type 参数
            if search_type not in ("all", "table", "column", "value", "indicator", "sql", "fewshot"):
                search_type = "all"
            try:
                self.neo4j = Neo4jConnector()
                self.neo4j.connect()
            except Exception:
                traceback.print_exc()
                return self._create_tool_result(
                    success=False,
                    error=f"Neo4j 连接失败: {traceback.format_exc()}"
                )
            if not query:
                return self._create_tool_result(
                    success=False,
                    error="缺少查询问题参数"
                )

            # 导入必要的模块
            try:
                from api.db import get_user_config
                from api.deps import get_embedding_service
            except Exception:
                traceback.print_exc()
                return self._create_tool_result(
                    success=False,
                    error=f"导入模块失败: {traceback.format_exc()}"
                )

            user_id = "default"
            try:
                if tool_context and getattr(tool_context, "session", None):
                    user_id = (tool_context.session.state or {}).get("user_id") or user_id
            except Exception:
                traceback.print_exc()
                user_id = "default"

            # 创建 embedding 服务
            try:
                user_config = get_user_config(user_id)
                embedding_service = get_embedding_service(user_config.get("embedding"))
            except Exception:
                traceback.print_exc()
                return self._create_tool_result(
                    success=False,
                    error=f"创建 embedding 服务失败: {traceback.format_exc()}"
                )

            # 将用户问题向量化
            try:
                # 尝试直接运行异步函数
                embedding = await embedding_service.embed_text(query)
                logger.info(f"[DEBUG] 获取到的向量长度: {len(embedding)}")
            except RuntimeError:
                # 如果事件循环已经在运行，使用线程池
                try:
                    import concurrent.futures
                    with concurrent.futures.ThreadPoolExecutor() as executor:
                        future = executor.submit(asyncio.run, embedding_service.embed_text(query))
                        embedding = future.result()
                except Exception:
                    traceback.print_exc()
                    return self._create_tool_result(
                        success=False,
                        error=f"向量化查询失败: {traceback.format_exc()}"
                    )
            except Exception:
                traceback.print_exc()
                return self._create_tool_result(
                    success=False,
                    error=f"向量化查询失败: {traceback.format_exc()}"
                )

            # 混合检索：向量检索 + 全文检索，使用 RRF 融合结果
            try:
                results = self.neo4j.hybrid_semantic_search_all_with_related(
                    query_text=query, query_vector=embedding, search_type=search_type, top_k=top_k
                )
            except Exception:
                traceback.print_exc()
                return self._create_tool_result(
                    success=False,
                    error=f"混合检索失败: {traceback.format_exc()}"
                )
            self.neo4j.disconnect()
            tables = results.get("tables", [])
            columns = results.get("columns", [])
            text_values = results.get("text_values", [])
            indicators = results.get("indicators", [])
            sql_examples = results.get("sql_examples", [])

            # 如果没有任何匹配结果，返回警告而不是错误
            if not tables and not columns and not text_values and not indicators and not sql_examples:
                return self._create_tool_result(
                    success=False,
                    error="未在知识图谱中找到匹配的表、字段、值、指标或示例。请先同步数据库结构或维护知识库。",
                    data={
                        "tables": [],
                        "columns": [],
                        "text_values": [],
                        "indicators": [],
                        "sql_examples": [],
                    }
                )


            print(f"[DEBUG] semantic_search 结果:")
            print(f"  ========== 表匹配结果 ({len(tables)} 个) ==========")
            for i, t in enumerate(tables, 1):
                table_name = t.get('table_name', 'unknown')
                score = t.get('score', 0)
                description = t.get('description', '无描述')
                related_tables = t.get('related_tables', [])
                logger.info(f"    {i}. [TABLE] 表名: {table_name} (相似度: {score:.4f})")
                logger.info(f"       描述: {description[:80] if description else '无描述'}")
                if related_tables:
                    logger.info(f"       [LINK] 一跳关联表 ({len(related_tables)} 个):")
                    for rel in related_tables:
                        rel_name = rel.get('name', 'unknown')
                        rel_type = rel.get('relationship', 'RELATED')
                        logger.info(f"          - {rel_name} (关系: {rel_type})")
                else:
                    logger.info(f"       [LINK] 一跳关联表: 无")

            print(f"\n  ========== 字段匹配结果 ({len(columns)} 个) ==========")
            for i, c in enumerate(columns, 1):
                table_name = c.get('table_name', 'unknown')
                column_name = c.get('column_name', 'unknown')
                column_type = c.get('column_type', 'unknown')
                score = c.get('score', 0)
                column_desc = c.get('column_description', '无描述')
                table_desc = c.get('table_description', '无描述')
                logger.info(f"    {i}. [COLUMN] 字段: {table_name}.{column_name} [{column_type}] (相似度: {score:.4f})")
                logger.info(f"       字段描述: {column_desc[:60] if column_desc else '无描述'}")
                logger.info(f"       所属表: {table_name}")
                logger.info(f"       表描述: {table_desc[:60] if table_desc else '无描述'}")

            print(f"\n  ========== 值匹配结果 ({len(text_values)} 个) ==========")
            for i, v in enumerate(text_values, 1):
                value = v.get('value', 'unknown')
                table_name = v.get('table_name', 'unknown')
                column_name = v.get('column_name', 'unknown')
                column_type = v.get('column_type', 'unknown')
                score = v.get('score', 0)
                table_desc = v.get('table_description', '无描述')
                logger.info(f"    {i}. [VALUE] 值: \"{value}\" (相似度: {score:.4f})")
                logger.info(f"       关联字段: {table_name}.{column_name} [{column_type}]")
                logger.info(f"       所属表: {table_name}")
                logger.info(f"       表描述: {table_desc[:60] if table_desc else '无描述'}")

            data = {
                "tables": tables,
                "columns": columns,
                "text_values": text_values,
                "indicators": indicators,
                "sql_examples": sql_examples,
            }
            # 构建包含字段类型的 display_text，帮助 LLM 理解结果
            display_parts = []
            if tables:
                table_names = [t.get("table_name", "?") for t in tables]
                display_parts.append(f"表({len(tables)}): {', '.join(table_names)}")
            if columns:
                col_details = []
                for c in columns:
                    cn = c.get("column_name", "?")
                    ct = c.get("column_type", "unknown")
                    tn = c.get("table_name", "?")
                    cd = c.get("column_description", "")
                    type_str = f"({ct})" if ct != "unknown" else ""
                    desc_str = f" - {cd[:40]}" if cd else ""
                    col_details.append(f"{tn}.{cn} {type_str}{desc_str}")
                display_parts.append(f"字段({len(columns)}): {'; '.join(col_details)}")
            if text_values:
                val_details = []
                for v in text_values:
                    tv = v.get("value", "?")
                    cn = v.get("column_name", "?")
                    tn = v.get("table_name", "?")
                    val_details.append(f"{tn}.{cn}='{tv}'")
                display_parts.append(f"值({len(text_values)}): {'; '.join(val_details)}")
            if indicators:
                indicator_details = []
                for i in indicators:
                    name = i.get("name", "?")
                    formula = i.get("formula", "")
                    indicator_details.append(f"{name}: {formula[:80]}")
                display_parts.append(f"指标({len(indicators)}): {'; '.join(indicator_details)}")
            if sql_examples:
                sql_details = []
                for s in sql_examples:
                    question = s.get("question", "?")
                    sql = s.get("sql", "")
                    sql_details.append(f"{question} -> {sql[:120]}")
                display_parts.append(f"示例({len(sql_examples)}): {'; '.join(sql_details)}")
            display_text = "语义搜索完成。\n" + "\n".join(display_parts) if display_parts else (
                f"语义搜索完成，找到 {len(tables)} 个表、{len(columns)} 个字段、"
                f"{len(text_values)} 个值、{len(indicators)} 个指标、{len(sql_examples)} 个示例"
            )

            return self._create_tool_result(
                success=True,
                data=data,
                display_text=display_text
            )
        except ImportError as e:
            logger.error(f"导入模块失败: {traceback.format_exc()}")
            return self._create_tool_result(
                success=False,
                error=f"导入模块失败: {str(e)}。请确保已安装必要的依赖。"
            )
        except Exception as e:
            logger.error(f"导入模块失败: {traceback.format_exc()}")
            return self._create_tool_result(
                success=False,
                error=f"语义搜索失败: {str(e)}"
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
                        "description": "搜索查询文本，应包含与用户问题相关的关键词和语义描述",
                    },
                    "search_type": {
                        "type": "string",
                        "description": "搜索类型：'all'(默认综合搜索), 'table'(仅搜索表), 'column'(仅搜索字段), 'value'(仅搜索文本值), 'indicator'(指标), 'sql'(Query+SQL示例)。当需要定向补充特定类型的信息时使用。",
                        "enum": ["all", "table", "column", "value", "indicator", "sql"],
                    },
                    "top_k": {
                        "type": "integer",
                        "description": "每种类型返回的最大数量（默认3，建议范围1-10）",
                    },
                },
                "required": ["query"]
            }
        )
    @classmethod
    def _create_tool_result(self, success=True, data=None, error=None, display_text=None):
        """创建工具结果，使用 ADK 推荐的方式"""
        return {
            "success": success,
            "data": data or {},
            "error": error,
            "display_text": display_text or ("操作成功" if success else "操作失败")
        }
