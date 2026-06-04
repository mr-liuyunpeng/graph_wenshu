# -*- coding: utf-8 -*-
"""
同步 MySQL 数据库 Schema 到 Neo4j 知识图谱 + 生成向量嵌入

用法:
    python scripts/sync_db_to_neo4j.py
"""

import asyncio
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from my_agent.tools.database_tool import DatabaseConnector
from my_agent.tools.neo4j_tool import Neo4jConnector
from my_agent.tools.embedding_tool import EmbeddingService
from my_agent.config.conf import setting

# MySQL 文本类型：这些类型的字段需要提取唯一值存入图谱
MYSQL_TEXT_TYPES = {
    "VARCHAR", "CHAR", "TEXT", "TINYTEXT", "MEDIUMTEXT", "LONGTEXT",
    "NVARCHAR", "NCHAR", "NTEXT", "ENUM", "SET",
    "STRING",  # SQLAlchemy 通用类型
}


async def sync_database_to_neo4j(db_config=None):
    db_config = db_config or {}
    # ============================================================
    # 1. 连接 MySQL 数据库
    # ============================================================
    print("[1/5] 连接 MySQL 数据库...")
    print(f"  -> 类型: {db_config.get('dbType', setting.type)}")
    print(f"  -> 地址: {db_config.get('host', setting.host)}:{db_config.get('port', setting.port)}")
    print(f"  -> 库名: {db_config.get('database', setting.database)}")
    db = DatabaseConnector(db_config)
    db.connect()

    tables = db.get_all_tables()
    print(f"  -> 发现 {len(tables)} 个表: {tables}")

    # 获取所有表结构
    all_table_info = []
    for table_name in tables:
        info = db.get_table_info(table_name)
        all_table_info.append(info)
        print(f"  -> 表 [{table_name}] comment='{info.comment or '(无)'}', "
              f"{len(info.columns)} 个字段, "
              f"PK={info.primary_keys}, 约 {info.row_count} 行")
        for col in info.columns:
            if col.get("comment"):
                print(f"      字段 {col['name']} [{col['type']}]: {col['comment']}")

    all_relationships = db.get_table_relationships()
    print(f"  -> 外键关系: {len(all_relationships)} 个")
    for rel in all_relationships:
        print(f"     {rel['from_table']}.{rel['from_columns']} -> "
              f"{rel['to_table']}.{rel['to_columns']}")

    # 获取文本型字段的唯一值
    text_value_records = []
    for table_info in all_table_info:
        for col in table_info.columns:
            col_type_upper = col["type"].upper()
            # 匹配 MySQL 文本类型（支持带长度的类型如 VARCHAR(255)）
            base_type = col_type_upper.split("(")[0].strip()
            if base_type in MYSQL_TEXT_TYPES:
                try:
                    values = db.get_column_distinct_values(table_info.name, col["name"])
                    for v in values:
                        if v is not None:
                            text_value_records.append({
                                "table": table_info.name,
                                "column": col["name"],
                                "value": str(v),
                            })
                    if values:
                        print(f"  -> 文本值 [{table_info.name}.{col['name']}]: "
                              f"{len(values)} 个唯一值")
                except Exception as e:
                    print(f"  -> 跳过 [{table_info.name}.{col['name']}]: {e}")
    print(f"  -> 文本值记录总计: {len(text_value_records)} 条")

    db.disconnect()

    # ============================================================
    # 2. 连接 Neo4j
    # ============================================================
    print("\n[2/5] 连接 Neo4j...")
    neo4j = Neo4jConnector({
        "uri": setting.DEFAULT_NEO4J_URI,
        "username": setting.DEFAULT_NEO4J_USERNAME,
        "password": setting.DEFAULT_NEO4J_PASSWORD,
        "database": setting.DEFAULT_NEO4J_DATABASE,
    })
    neo4j.connect()
    print("  -> Neo4j 连接成功")

    # ============================================================
    # 3. 清空旧数据
    # ============================================================
    print("\n[3/5] 清空旧图谱数据...")
    try:
        neo4j.execute_write("MATCH (n) DETACH DELETE n")
        print("  -> 旧数据已清空")
    except Exception as e:
        print(f"  -> 清空失败（可忽略）: {e}")

    # ============================================================
    # 4. 写入表、字段、值节点
    # ============================================================
    print("\n[4/5] 写入表/字段/值节点...")
    for table_info in all_table_info:
        neo4j.create_table_node(
            table_info.name,
            description=table_info.comment,  # 使用 MySQL 表 Comment
        )
        print(f"  -> 表节点: {table_info.name} (comment='{table_info.comment or ''}')")

        for col in table_info.columns:
            neo4j.create_column_node(
                column_name=col["name"],
                table_name=table_info.name,
                column_type=col["type"],
                description=col.get("comment"),
            )
        print(f"     -> {len(table_info.columns)} 个字段")

    # 写入外键关系
    for rel in all_relationships:
        neo4j.create_table_relationship(
            from_table=rel["from_table"],
            to_table=rel["to_table"],
            relationship_type="FOREIGN_KEY",
            properties={
                "from_columns": rel.get("from_columns"),
                "to_columns": rel.get("to_columns"),
                "constraint_name": rel.get("name"),
            },
        )
    print(f"  -> {len(all_relationships)} 个外键关系")

    # 批量写入文本值（分批，避免一次写入过多）
    batch_size = 200
    for i in range(0, len(text_value_records), batch_size):
        batch = text_value_records[i:i+batch_size]
        for rec in batch:
            try:
                neo4j.create_text_value_node(
                    value=rec["value"],
                    column_name=rec["column"],
                    table_name=rec["table"],
                )
            except Exception:
                pass
        print(f"  -> 文本值进度: {min(i+batch_size, len(text_value_records))}/{len(text_value_records)}")
    print(f"  -> {len(text_value_records)} 个文本值节点写入完成")

    # ============================================================
    # 5. 生成向量嵌入
    # ============================================================
    print("\n[5/5] 生成向量嵌入...")
    embedding_service = EmbeddingService({
        "base_url": setting.DEFAULT_EMBEDDING_BASE_URL,
        "model": setting.DEFAULT_EMBEDDING_MODEL,
        "api_key": setting.DEFAULT_EMBEDDING_KEY,
        "dimension": setting.DEFAULT_EMBEDDING_DIMENSION,
    })

    # 初始化向量索引
    print("  -> 初始化向量索引...")
    try:
        neo4j.init_all_vector_indexes(dimension=setting.DEFAULT_EMBEDDING_DIMENSION)
        print("  -> 向量索引创建完成")
    except Exception as e:
        print(f"  -> 向量索引可能已存在: {e}")

    # 初始化全文索引
    print("  -> 初始化全文索引...")
    try:
        neo4j.init_all_fulltext_indexes()
        print("  -> 全文索引创建完成")
    except Exception as e:
        print(f"  -> 全文索引可能已存在: {e}")

    # 为表生成 embedding（优先用 Comment，无 Comment 则降级到表名+字段名）
    print("  -> 生成表 embedding（基于 Comment）...")
    for table_info in all_table_info:
        if table_info.comment:
            # 主要向量化 Comment
            text = table_info.comment
        else:
            # 无 Comment 时降级
            text = f"表名: {table_info.name}. 包含字段: {', '.join(c['name'] for c in table_info.columns)}"
        try:
            embedding = await embedding_service.embed_text(text)
            neo4j.set_node_embedding("Table", "name", table_info.name, embedding)
            print(f"     -> {table_info.name}: '{text[:60]}...'")
        except Exception as e:
            print(f"     -> {table_info.name} 失败: {e}")
    print(f"  -> 表 embedding 完成")

    # 为字段生成 embedding（优先用 Comment，无 Comment 则降级到字段名+类型）
    print("  -> 生成字段 embedding（基于 Comment）...")
    col_embeddings = []
    for table_info in all_table_info:
        for col in table_info.columns:
            if col.get("comment"):
                text = col["comment"]
            else:
                text = f"{table_info.name}.{col['name']}, 类型: {col['type']}"
            col_embeddings.append({
                "match_value": col["name"],
                "text": text,
            })
    if col_embeddings:
        try:
            texts = [r["text"] for r in col_embeddings]
            embeddings = await embedding_service.embed_texts(texts)
            for i, rec in enumerate(col_embeddings):
                neo4j.set_node_embedding("Column", "name", rec["match_value"], embeddings[i])
        except Exception as e:
            print(f"     -> 字段 embedding 失败: {e}")
    print(f"  -> 字段 embedding 完成")

    # 为文本值生成 embedding
    print("  -> 生成文本值 embedding...")
    if text_value_records:
        try:
            embeddings_data = []
            texts_to_embed = []
            for rec in text_value_records:
                text = f"值: {rec['value']}, 字段: {rec['table']}.{rec['column']}"
                texts_to_embed.append(text)
                embeddings_data.append({
                    "match_value": rec["value"],
                    "embedding": None,
                })
            embeddings = await embedding_service.embed_texts(texts_to_embed)
            for i, rec in enumerate(embeddings_data):
                rec["embedding"] = embeddings[i]
            # 分批设置 embedding
            for i in range(0, len(embeddings_data), batch_size):
                batch = embeddings_data[i:i+batch_size]
                neo4j.batch_set_embeddings("TextValue", "value", batch)
                print(f"  -> 文本值 embedding 进度: "
                      f"{min(i+batch_size, len(embeddings_data))}/{len(embeddings_data)}")
        except Exception as e:
            print(f"     -> 文本值 embedding 失败: {e}")
    print(f"  -> 文本值 embedding 完成")

    neo4j.disconnect()
    print("\n✅ MySQL -> Neo4j 同步完成！")


if __name__ == "__main__":
    asyncio.run(sync_database_to_neo4j())
