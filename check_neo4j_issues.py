import sys
import os
sys.path.append('./my_agent')

print("=== 检查 Neo4j 语义搜索问题 ===")

try:
    from my_agent.tools.neo4j_tool import Neo4jConnector
    from my_agent.config.conf import setting
    
    # 创建 Neo4j 连接器
    config = {
        "uri": setting.DEFAULT_NEO4J_URI,
        "username": setting.DEFAULT_NEO4J_USERNAME,
        "password": setting.DEFAULT_NEO4J_PASSWORD,
        "database": setting.DEFAULT_NEO4J_DATABASE,
    }
    
    neo4j = Neo4jConnector(config)
    
    # 1. 检查连接
    print("\n1. 检查 Neo4j 连接...")
    try:
        neo4j.connect()
        print("   ✅ Neo4j 连接成功")
    except Exception as e:
        print(f"   ❌ Neo4j 连接失败: {e}")
        sys.exit(1)
    
    # 2. 检查向量索引
    print("\n2. 检查向量索引...")
    try:
        # 尝试查询现有索引
        query = "SHOW INDEXES"
        indexes = neo4j.execute_query(query)
        vector_indexes = [idx for idx in indexes if idx.get('type') == 'VECTOR']
        
        if vector_indexes:
            print(f"   ✅ 找到 {len(vector_indexes)} 个向量索引:")
            for idx in vector_indexes:
                print(f"      - {idx.get('name')} (类型: {idx.get('type')}, 实体: {idx.get('labelsOrTypes')})")
        else:
            print("   ⚠️ 没有找到向量索引")
            print("      需要调用 init_all_vector_indexes() 创建索引")
    except Exception as e:
        print(f"   ❌ 检查索引失败: {e}")
    
    # 3. 检查数据库中的数据
    print("\n3. 检查数据库中的数据...")
    
    # 检查表节点
    tables_query = "MATCH (t:Table) RETURN count(t) as table_count"
    try:
        tables_result = neo4j.execute_query(tables_query)
        table_count = tables_result[0]['table_count'] if tables_result else 0
        print(f"   📊 表节点数量: {table_count}")
    except Exception as e:
        print(f"   ❌ 查询表节点失败: {e}")
        table_count = 0
    
    # 检查字段节点
    columns_query = "MATCH (c:Column) RETURN count(c) as column_count"
    try:
        columns_result = neo4j.execute_query(columns_query)
        column_count = columns_result[0]['column_count'] if columns_result else 0
        print(f"   📊 字段节点数量: {column_count}")
    except Exception as e:
        print(f"   ❌ 查询字段节点失败: {e}")
        column_count = 0
    
    # 检查文本值节点
    text_values_query = "MATCH (v:TextValue) RETURN count(v) as text_value_count"
    try:
        text_values_result = neo4j.execute_query(text_values_query)
        text_value_count = text_values_result[0]['text_value_count'] if text_values_result else 0
        print(f"   📊 文本值节点数量: {text_value_count}")
    except Exception as e:
        print(f"   ❌ 查询文本值节点失败: {e}")
        text_value_count = 0
    
    # 检查日期值节点
    date_values_query = "MATCH (v:DateValue) RETURN count(v) as date_value_count"
    try:
        date_values_result = neo4j.execute_query(date_values_query)
        date_value_count = date_values_result[0]['date_value_count'] if date_values_result else 0
        print(f"   📊 日期值节点数量: {date_value_count}")
    except Exception as e:
        print(f"   ❌ 查询日期值节点失败: {e}")
        date_value_count = 0
    
    # 4. 检查节点是否有 embedding 属性
    print("\n4. 检查节点是否有 embedding 属性...")
    
    if table_count > 0:
        embedding_query = """
        MATCH (t:Table) 
        WHERE t.embedding IS NOT NULL 
        RETURN count(t) as tables_with_embedding
        """
        try:
            embedding_result = neo4j.execute_query(embedding_query)
            tables_with_embedding = embedding_result[0]['tables_with_embedding'] if embedding_result else 0
            print(f"   📊 有 embedding 的表节点: {tables_with_embedding}/{table_count}")
        except Exception as e:
            print(f"   ❌ 查询 embedding 失败: {e}")
    
    # 5. 测试向量搜索（如果索引存在）
    print("\n5. 测试向量搜索...")
    if vector_indexes:
        # 创建一个测试向量（全零向量，维度1536）
        test_vector = [0.0] * 1536  # 假设维度是1536
        
        try:
            # 测试表向量搜索
            table_search_query = """
            CALL db.index.vector.queryNodes('table_embedding', 5, $vector)
            YIELD node, score
            RETURN node.name as name, score
            """
            table_results = neo4j.execute_query(table_search_query, {"vector": test_vector})
            print(f"   🔍 表向量搜索结果: {len(table_results)} 条")
        except Exception as e:
            print(f"   ❌ 表向量搜索失败: {e}")
    else:
        print("   ⚠️ 没有向量索引，跳过向量搜索测试")
    
    # 6. 检查配置
    print("\n6. 检查配置...")
    print(f"   📋 默认向量维度: {setting.DEFAULT_VECTOR_DIMENSION}")
    print(f"   📋 默认相似度函数: {setting.DEFAULT_SIMILARITY_FUNCTION}")
    
    print("\n=== 问题分析 ===")
    
    if not vector_indexes:
        print("❌ 问题1: 向量索引不存在")
        print("   解决方案: 需要调用 neo4j.init_all_vector_indexes() 创建向量索引")
    
    if table_count == 0 and column_count == 0:
        print("❌ 问题2: 数据库中没有数据")
        print("   解决方案: 需要先执行 'learn' 命令学习数据库结构")
    
    if table_count > 0:
        embedding_query = "MATCH (t:Table) WHERE t.embedding IS NOT NULL RETURN count(t) as count"
        try:
            result = neo4j.execute_query(embedding_query)
            tables_with_embedding = result[0]['count'] if result else 0
            if tables_with_embedding == 0:
                print("❌ 问题3: 节点没有 embedding 属性")
                print("   解决方案: 需要为节点设置 embedding 属性")
        except:
            pass
    
    print("\n=== 建议的修复步骤 ===")
    print("1. 确保 Neo4j 数据库中有数据（表、字段、值节点）")
    print("2. 调用 init_all_vector_indexes() 创建向量索引")
    print("3. 为节点设置 embedding 属性（如果使用向量搜索）")
    print("4. 确保 embedding 维度与索引维度匹配")
    
    # 断开连接
    neo4j.disconnect()
    
except Exception as e:
    print(f"❌ 检查过程中发生错误: {e}")
    import traceback
    traceback.print_exc()
