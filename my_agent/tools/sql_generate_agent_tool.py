# GenerateSQL 工具（通过 EnhancedSQLGenerationAgent）
        # 在服务启动时创建智能体工具实例（单例模式）
import sys
import asyncio
import traceback
from utility import logger

import re
from typing import Any, Dict, List, Optional
from prompt.sql_generate_prompt import SQL_GENERATION_SYSTEM_PROMPT
from schema.data_model import DatabaseConfig, MatchedColumn, MatchedTable, MatchedValue, QueryPlan, QueryPlanExecutionResult, QueryStep, SQLGenerationRequest, SQLGenerationResponse, StepExecutionResult
from tools.database_tool import DatabaseConnector
from tools.llm_tool import create_llm_service
from config.conf import setting




# ADK 工具导入
try:
    from google.adk.tools import BaseTool, ToolContext
    from google.genai.types import FunctionDeclaration
    ADK_AVAILABLE = True
except ImportError:
    ADK_AVAILABLE = False
    # 回退到本地实现
    class BaseTool:
        def __init__(self, name, description):
            self.name = name
            self.description = description
    
    class ToolContext:
        pass
    
    class FunctionDeclaration:
        def __init__(self, name, description, parameters):
            self.name = name
            self.description = description
            self.parameters = parameters



# ============================================================
# SQL 生成智能体
# ============================================================

class SQLGenerationAgent:
    """SQL 生成智能体 - 通过大模型生成 SQL"""
    
    def __init__(
        self,
        model: str = setting.DEFAULT_MODEL,
        db_connector: Optional[DatabaseConnector] = None,
        llm_config: Optional[Dict[str, Any]] = None,
    ):
        self.model = model
        self.db_connector = db_connector
        self.name = "sql_generation_agent"
        
        # 初始化 LLM 服务
        llm_config = llm_config or {}
        if "model" not in llm_config:
            llm_config["model"] = model
        self.llm_service = create_llm_service(llm_config)
        
        logger.info(f"SQLGenerationAgent 初始化完成，使用模型: {model}")
    
    def set_db_connector(self, db_connector: DatabaseConnector):
        """设置数据库连接器"""
        self.db_connector = db_connector
    
    def set_llm_config(self, llm_config: Dict[str, Any]):
        """设置 LLM 配置"""
        self.llm_service = create_llm_service(llm_config)
    
    def _build_prompt(self, request: SQLGenerationRequest) -> str:
        """构建 LLM 提示"""
        prompt_parts = []
        
        # 用户查询
        prompt_parts.append(f"## 用户查询\n{request.query}")
        
        # 匹配的表
        if request.matched_tables:
            prompt_parts.append("\n## 匹配的表")
            for t in request.matched_tables:
                desc = t.description or "无描述"
                related = ", ".join(t.related_tables) if t.related_tables else "无"
                prompt_parts.append(f"- **{t.name}** (相似度: {t.score:.4f})")
                prompt_parts.append(f"  描述: {desc}")
                prompt_parts.append(f"  关联表: {related}")
        
        # 匹配的字段
        if request.matched_columns:
            prompt_parts.append("\n## 匹配的字段")
            for c in request.matched_columns:
                desc = c.description or "无描述"
                col_type = c.column_type or "unknown"
                prompt_parts.append(f"- **{c.table_name}.{c.name}** ({col_type}, 相似度: {c.score:.4f})")
                prompt_parts.append(f"  描述: {desc}")
                # 添加日期格式或示例值信息
                if c.date_format:
                    prompt_parts.append(f"  日期格式: {c.date_format}")
                if c.sample_value:
                    prompt_parts.append(f"  示例值: {c.sample_value}")
        
        # 匹配的字段值
        if request.matched_values:
            prompt_parts.append("\n## 匹配的字段值（可用于 WHERE 条件）")
            for v in request.matched_values:
                col_type = v.column_type or "unknown"
                prompt_parts.append(f"- 值: \"{v.value}\" 来自 {v.table_name}.{v.column_name} ({col_type}, 相似度: {v.score:.4f})")
        
        # 数据库类型 - 明确指出生成哪种 SQL
        db_type = request.db_config.db_type if request.db_config else "unknown"
        db_type_str = db_type.value if hasattr(db_type, 'value') else str(db_type)
        db_type_upper = db_type_str.upper()
        
        prompt_parts.append(f"\n## ⚠️ 目标数据库类型: {db_type_upper}")
        prompt_parts.append(f"请严格按照 **{db_type_upper}** 的 SQL 语法生成查询语句！")
        
        # 根据数据库类型添加特定语法提示
        if db_type_str.lower() in ["mysql", "mariadb"]:
            prompt_parts.append("""
**MySQL 语法要点:**
- 使用 LIMIT n 限制结果
- 字符串使用单引号或双引号
- 日期格式: 'YYYY-MM-DD' 或 'YYYY-MM-DD HH:MM:SS'
- 使用 IFNULL() 处理空值
- 支持 GROUP_CONCAT() 聚合""")
        elif db_type_str.lower() in ["postgresql", "postgres"]:
            prompt_parts.append("""
**PostgreSQL 语法要点:**
- 使用 LIMIT n 限制结果
- 字符串必须使用单引号
- 日期格式: 'YYYY-MM-DD' 或 TIMESTAMP 'YYYY-MM-DD HH:MM:SS'
- 使用 COALESCE() 处理空值
- 支持 STRING_AGG() 聚合""")
        elif db_type_str.lower() == "sqlite":
            prompt_parts.append("""
**SQLite 语法要点:**
- 使用 LIMIT n 限制结果
- 字符串必须使用单引号
- 日期存储为文本，格式: 'YYYY-MM-DD'
- 使用 IFNULL() 或 COALESCE() 处理空值
- 使用 GROUP_CONCAT() 聚合""")
        elif db_type_str.lower() == "oracle":
            prompt_parts.append("""
**Oracle 语法要点:**
- 使用 FETCH FIRST n ROWS ONLY 或 WHERE ROWNUM <= n 限制结果
- 字符串必须使用单引号
- 日期格式: TO_DATE('YYYY-MM-DD', 'YYYY-MM-DD')
- 使用 NVL() 处理空值
- 使用 LISTAGG() 聚合""")
        elif db_type_str.lower() in ["sqlserver", "mssql"]:
            prompt_parts.append("""
**SQL Server 语法要点:**
- 使用 TOP n 或 OFFSET FETCH 限制结果
- 字符串使用单引号，Unicode 字符串前加 N
- 日期格式: 'YYYY-MM-DD' 或 CAST('YYYY-MM-DD' AS DATE)
- 使用 ISNULL() 处理空值
- 使用 STRING_AGG() 聚合 (2017+)""")
        
        # 限制条数
        prompt_parts.append(f"\n## 结果限制\n最多返回 {request.limit} 条记录")
        
        return "\n".join(prompt_parts)
    
    
    async def generate_sql(self, request: SQLGenerationRequest) -> SQLGenerationResponse:
        """通过大模型生成 SQL"""
        try:
            # 构建提示词
            user_prompt = self._build_prompt(request)
            
            # 打印 LLM 配置信息
            logger.info(f"      🔧 LLM 配置:")
            logger.info(f"         - base_url: {self.llm_service.base_url}")
            logger.info(f"         - model: {self.llm_service.model}")
            logger.info(f"         - api_key: {self.llm_service.api_key[:10]}..." if self.llm_service.api_key else "         - api_key: 未配置")
            logger.info(f"正在调用 LLM 生成 SQL...")
            logger.info(f"      🤖 正在调用 LLM API...")
            
            # 调用 LLM 生成 SQL
            try:
                llm_response = await self.llm_service.generate_json(
                    system_prompt=SQL_GENERATION_SYSTEM_PROMPT,
                    user_message=user_prompt,
                    temperature=self.llm_service.temperature,  # 使用配置中的温度参数
                )
                
                # 解析 LLM 响应
                if "raw_response" in llm_response:
                    # JSON 解析失败，尝试从原始响应提取 SQL
                    raw = llm_response.get("raw_response", "")
                    sql = self._extract_sql_from_response(raw)
                    explanation = "LLM 生成的查询"
                    logger.info(f"      ✅ LLM 调用成功 (从原始响应提取 SQL)")
                else:
                    sql = llm_response.get("sql", "")
                    explanation = llm_response.get("explanation", "LLM 生成的查询")
                    logger.info(f"      ✅ LLM 调用成功")
                
                logger.info(f"LLM 生成的 SQL: {sql}...")
                
            except:
                logger.error(f"LLM 调用失败: {traceback.format_exc()}")
            
            if not sql:
                return SQLGenerationResponse(
                    success=False,
                    error="无法生成 SQL：LLM 未返回有效 SQL"
                )
            
            # 清理 SQL（移除多余的引号和换行）
            sql = sql.strip().strip('"').strip("'")
            
            response = SQLGenerationResponse(
                success=True,
                sql=sql,
                explanation=explanation
            )
            
            # 如果需要执行
            if request.execute and self.db_connector:
                try:
                    results = self.db_connector.execute_query(sql)
                    response.results = results
                    response.row_count = len(results)
                except Exception as e:
                    response.error = f"SQL 执行失败: {e}"
                    response.success = False
            
            return response
            
        except Exception as e:
            logger.error(f"SQL 生成失败: {e}")
            return SQLGenerationResponse(
                success=False,
                error=str(e)
            )
    
    def _extract_sql_from_response(self, response: str) -> str:
        """从 LLM 响应中提取 SQL"""
        # 尝试匹配 ```sql ... ``` 代码块
        sql_block_pattern = r'```sql\s*\n?([\s\S]*?)\n?```'
        match = re.search(sql_block_pattern, response, re.IGNORECASE)
        if match:
            return match.group(1).strip()
        
        # 尝试匹配 SELECT/INSERT/UPDATE/DELETE 语句
        sql_pattern = r'(SELECT|INSERT|UPDATE|DELETE|WITH)\s+[\s\S]+?(?:;|$)'
        match = re.search(sql_pattern, response, re.IGNORECASE)
        if match:
            return match.group(0).strip().rstrip(';')
        
        # 返回原始响应
        return response.strip()
    
    def _generate_explanation(self, request: SQLGenerationRequest, sql: str) -> str:
        """生成 SQL 解释"""
        parts = []
        
        if request.matched_tables:
            table_names = [t.name for t in request.matched_tables]
            parts.append(f"查询表: {', '.join(table_names)}")
        
        if request.matched_columns:
            col_names = [f"{c.table_name}.{c.name}" for c in request.matched_columns]
            parts.append(f"选择字段: {', '.join(col_names)}")
        
        if request.matched_values:
            conditions = [f"{v.column_name}='{v.value}'" for v in request.matched_values]
            parts.append(f"过滤条件: {', '.join(conditions)}")
        
        return "; ".join(parts) if parts else "基于匹配信息生成的查询"
    
    async def run(self, request: SQLGenerationRequest) -> SQLGenerationResponse:
        """运行智能体"""
        return await self.generate_sql(request)


class EnhancedSQLGenerationAgent(SQLGenerationAgent):
    """
    增强的 SQL 生成智能体
    
    新增功能：
    1. 通过大模型生成 SQL
    2. 自动检测是否需要分步查询
    3. 生成查询计划
    4. 执行多步查询
    5. 错误重试和自动修正
    """
    
    def __init__(
        self,
        model: str = setting.DEFAULT_MODEL,
        db_connector: Optional[DatabaseConnector] = None,
        db_type: str = "mysql",
        llm_config: Optional[Dict[str, Any]] = None,
    ):
        super().__init__(model, db_connector, llm_config)
        self.db_type = db_type
        self.plan_executor = QueryPlanExecutor(db_connector, db_type)

    def set_db_connector(self, db_connector: DatabaseConnector):
        """设置数据库连接器"""
        super().set_db_connector(db_connector)
        self.plan_executor = QueryPlanExecutor(db_connector, self.db_type)
    
    async def generate_and_execute_plan(
        self,
        request: SQLGenerationRequest,
    ) -> QueryPlanExecutionResult:
        """
        生成并执行查询计划
        
        流程：
        1. 生成 SQL
        2. 分析是否需要分步
        3. 生成查询计划
        4. 执行查询计划（带重试）
        5. 返回最终结果
        """
        # 先生成基础 SQL
        base_response = await self.generate_sql(
            SQLGenerationRequest(
                query=request.query,
                matched_tables=request.matched_tables,
                matched_columns=request.matched_columns,
                matched_values=request.matched_values,
                db_config=request.db_config,
                execute=False,  # 先不执行
                limit=request.limit,
            )
        )
        
        if not base_response.success or not base_response.sql:
            return QueryPlanExecutionResult(
                success=False,
                plan=QueryPlan(plan_id="error", description="SQL 生成失败", steps=[], execution_order=[]),
                error=base_response.error or "无法生成 SQL",
            )
        
        if not self.plan_executor:
            return QueryPlanExecutionResult(
                success=False,
                plan=QueryPlan(plan_id="error", description="未初始化执行器", steps=[], execution_order=[]),
                error="QueryPlanExecutor 未初始化，请先设置数据库连接",
            )
        
        # 生成查询计划
        plan = self.plan_executor.decompose_query(
            base_response.sql,
            base_response.explanation or request.query
        )
        
        # 执行查询计划
        result = await self.plan_executor.execute_plan(plan)
        
        return result



# ============================================================
# 多步查询计划执行器
# ============================================================

class QueryPlanExecutor:
    """
    查询计划执行器

    功能：
    1. 分步执行复杂查询
    2. 支持步骤间并行/串行执行
    3. 错误重试机制（每步最多重试2次）
    4. 中间结果缓存
    """

    MAX_RETRY = 2  # 每步最大重试次数

    def __init__(
        self,
        db_connector: DatabaseConnector,
        db_type: str = "mysql",
    ):
        self.db_connector = db_connector
        try:
            self.db_type = db_type.value.lower()
        except AttributeError:
            self.db_type = db_type.lower()
        self.intermediate_results: Dict[str, List[Dict[str, Any]]] = {}  # 中间结果缓存
        self.temp_table_counter = 0
        logger.info(f"QueryPlanExecutor 初始化完成，数据库类型: {db_type}")

    def _generate_temp_table_name(self) -> str:
        """生成临时表名"""
        self.temp_table_counter += 1
        return f"_temp_step_{self.temp_table_counter}"

    def _create_temp_table_sql(self, table_name: str, select_sql: str) -> str:
        """根据数据库类型生成创建临时表的 SQL"""
        if self.db_type in ["mysql", "mariadb"]:
            return f"CREATE TEMPORARY TABLE {table_name} AS {select_sql}"
        elif self.db_type in ["postgresql", "postgres"]:
            return f"CREATE TEMP TABLE {table_name} AS {select_sql}"
        elif self.db_type == "sqlite":
            return f"CREATE TEMP TABLE {table_name} AS {select_sql}"
        elif self.db_type == "oracle":
            # Oracle 需要先定义结构，这里简化处理
            return f"CREATE GLOBAL TEMPORARY TABLE {table_name} AS {select_sql}"
        elif self.db_type in ["sqlserver", "mssql"]:
            return f"SELECT * INTO #{table_name} FROM ({select_sql}) AS t"
        else:
            return f"CREATE TEMPORARY TABLE {table_name} AS {select_sql}"

    def _analyze_sql_complexity(self, sql: str) -> Dict[str, Any]:
        """分析 SQL 复杂度，判断是否需要分步"""
        sql_upper = sql.upper()

        # 检测特征
        has_subquery = "SELECT" in sql_upper[sql_upper.find("FROM"):] if "FROM" in sql_upper else False
        has_multiple_joins = sql_upper.count(" JOIN ") > 1
        has_union = " UNION " in sql_upper
        has_cte = sql_upper.strip().startswith("WITH ")
        has_aggregation = any(func in sql_upper for func in ["GROUP BY", "HAVING", "SUM(", "COUNT(", "AVG(", "MAX(", "MIN("])

        return {
            "has_subquery": has_subquery,
            "has_multiple_joins": has_multiple_joins,
            "has_union": has_union,
            "has_cte": has_cte,
            "has_aggregation": has_aggregation,
            "needs_decomposition": has_subquery or has_union or has_cte,
        }

    def decompose_query(self, sql: str, description: str = "") -> QueryPlan:
        """
        将复杂查询分解为多个步骤

        策略：
        1. 识别子查询，将其提取为独立步骤
        2. UNION 查询拆分为多个步骤
        3. CTE (WITH 子句) 提取为独立步骤
        4. 分析依赖关系，规划执行顺序
        """
        import uuid
        plan_id = str(uuid.uuid4())[:8]

        # 打印大模型请求地址以及模型名称（来自 config.yaml -> llm 配置）
        logger.info(f"      🔧 大模型配置信息 (来自 config.yaml -> llm):")
        logger.info(f"         - 请求地址 (base_url): 从 LLM 服务配置获取")
        logger.info(f"         - 模型名称 (model): 从 LLM 服务配置获取")
        logger.info(f"         - 注意: QueryPlanExecutor 不直接访问 LLM 服务，LLM 配置在 SQLGenerationAgent 中管理")

        complexity = self._analyze_sql_complexity(sql)

        # 如果不需要分解，直接返回单步计划
        if not complexity["needs_decomposition"]:
            step = QueryStep(
                step_id="step_1",
                sql=sql,
                description=description or "单步查询",
                depends_on=[],
                result_table_name="",
                is_final=True,
            )
            return QueryPlan(
                plan_id=plan_id,
                description=description or "单步查询计划",
                steps=[step],
                execution_order=[["step_1"]],
            )

        steps = []
        execution_order = []

        sql_upper = sql.upper()

        # 处理 CTE (WITH 子句)
        if complexity["has_cte"]:
            steps, execution_order = self._decompose_cte(sql, plan_id)

        # 处理 UNION 查询
        elif complexity["has_union"]:
            steps, execution_order = self._decompose_union(sql, plan_id)

        # 处理子查询
        elif complexity["has_subquery"]:
            steps, execution_order = self._decompose_subquery(sql, plan_id)

        # 如果分解失败，回退到单步
        if not steps:
            step = QueryStep(
                step_id="step_1",
                sql=sql,
                description=description or "单步查询",
                depends_on=[],
                result_table_name="",
                is_final=True,
            )
            return QueryPlan(
                plan_id=plan_id,
                description=description or "单步查询计划",
                steps=[step],
                execution_order=[["step_1"]],
            )

        return QueryPlan(
            plan_id=plan_id,
            description=description or f"多步查询计划 ({len(steps)} 步)",
            steps=steps,
            execution_order=execution_order,
        )

    def _decompose_cte(self, sql: str, plan_id: str) -> tuple:
        """分解 CTE 查询"""
        import re

        steps = []
        execution_order = []

        # 简化的 CTE 解析（实际应该用 SQL parser）
        # 匹配 WITH name AS (...)
        cte_pattern = r'WITH\s+(\w+)\s+AS\s*\((.*?)\)'
        matches = list(re.finditer(cte_pattern, sql, re.IGNORECASE | re.DOTALL))

        parallel_steps = []
        step_count = 0

        for match in matches:
            step_count += 1
            cte_name = match.group(1)
            cte_sql = match.group(2).strip()
            temp_table = self._generate_temp_table_name()

            step = QueryStep(
                step_id=f"step_{step_count}",
                sql=cte_sql,
                description=f"CTE: {cte_name}",
                depends_on=[],
                result_table_name=temp_table,
                is_final=False,
            )
            steps.append(step)
            parallel_steps.append(f"step_{step_count}")

        if parallel_steps:
            execution_order.append(parallel_steps)

        # 最终查询（移除 CTE 部分，替换为临时表引用）
        # 简化处理：提取主查询
        main_query_match = re.search(r'\)\s*SELECT', sql, re.IGNORECASE)
        if main_query_match:
            main_sql = sql[main_query_match.end()-6:].strip()
            step_count += 1
            final_step = QueryStep(
                step_id=f"step_{step_count}",
                sql=main_sql,
                description="最终查询",
                depends_on=[s.step_id for s in steps],
                result_table_name="",
                is_final=True,
            )
            steps.append(final_step)
            execution_order.append([f"step_{step_count}"])

        return steps, execution_order

    def _decompose_union(self, sql: str, plan_id: str) -> tuple:
        """分解 UNION 查询"""
        import re

        steps = []
        execution_order = []

        # 按 UNION 分割（保留 UNION ALL）
        parts = re.split(r'\s+UNION\s+(?:ALL\s+)?', sql, flags=re.IGNORECASE)

        parallel_steps = []
        for i, part in enumerate(parts, 1):
            part = part.strip()
            if not part:
                continue

            temp_table = self._generate_temp_table_name()
            step = QueryStep(
                step_id=f"step_{i}",
                sql=part,
                description=f"UNION 子查询 {i}",
                depends_on=[],
                result_table_name=temp_table,
                is_final=False,
            )
            steps.append(step)
            parallel_steps.append(f"step_{i}")

        if parallel_steps:
            execution_order.append(parallel_steps)  # 这些可以并行执行

        # 最终合并步骤
        if len(steps) > 1:
            union_parts = []
            for step in steps:
                union_parts.append(f"SELECT * FROM {step.result_table_name}")

            final_sql = " UNION ALL ".join(union_parts)
            final_step = QueryStep(
                step_id=f"step_{len(steps) + 1}",
                sql=final_sql,
                description="合并 UNION 结果",
                depends_on=[s.step_id for s in steps],
                result_table_name="",
                is_final=True,
            )
            steps.append(final_step)
            execution_order.append([final_step.step_id])
        elif steps:
            steps[-1].is_final = True

        return steps, execution_order

    def _decompose_subquery(self, sql: str, plan_id: str) -> tuple:
        """分解子查询"""
        import re

        steps = []
        execution_order = []
        modified_sql = sql

        # 简化的子查询提取（从最内层开始）
        # 匹配 (SELECT ... FROM ...)
        subquery_pattern = r'\(\s*(SELECT[^()]*FROM[^()]*)\s*\)'

        step_count = 0
        serial_steps = []

        while True:
            match = re.search(subquery_pattern, modified_sql, re.IGNORECASE)
            if not match:
                break

            step_count += 1
            subquery = match.group(1).strip()
            temp_table = self._generate_temp_table_name()

            step = QueryStep(
                step_id=f"step_{step_count}",
                sql=subquery,
                description=f"子查询 {step_count}",
                depends_on=serial_steps.copy(),  # 依赖之前的步骤
                result_table_name=temp_table,
                is_final=False,
            )
            steps.append(step)

            # 子查询需要串行执行（内层先执行）
            execution_order.append([f"step_{step_count}"])
            serial_steps.append(f"step_{step_count}")

            # 替换子查询为临时表引用
            modified_sql = modified_sql[:match.start()] + temp_table + modified_sql[match.end():]

        # 最终查询
        if steps:
            step_count += 1
            final_step = QueryStep(
                step_id=f"step_{step_count}",
                sql=modified_sql,
                description="最终查询",
                depends_on=[s.step_id for s in steps],
                result_table_name="",
                is_final=True,
            )
            steps.append(final_step)
            execution_order.append([f"step_{step_count}"])

        return steps, execution_order

    def _fix_sql_on_error(self, step: QueryStep, error: str, retry_count: int) -> str:
        """根据错误信息修正 SQL"""
        sql = step.sql
        error_lower = error.lower()

        logger.info(f"尝试修正 SQL (重试 {retry_count})，错误: {error[:100]}")

        # 常见错误修正策略

        # 1. 表不存在 - 检查是否是临时表引用问题
        if "table" in error_lower and ("not exist" in error_lower or "doesn't exist" in error_lower):
            # 可能是临时表名错误，尝试添加数据库前缀或修正表名
            logger.warning(f"表不存在错误，SQL: {sql[:100]}")

        # 2. 列不存在 - 尝试移除有问题的列
        if "column" in error_lower and ("not found" in error_lower or "unknown" in error_lower):
            # 简化：移除 SELECT 中的所有列，改为 SELECT *
            if sql.upper().startswith("SELECT") and "*" not in sql.split("FROM")[0]:
                parts = sql.split("FROM", 1)
                if len(parts) == 2:
                    sql = f"SELECT * FROM{parts[1]}"
                    logger.info(f"修正为 SELECT *: {sql[:100]}")

        # 3. 语法错误 - 尝试简化查询
        if "syntax" in error_lower:
            # 移除可能有问题的子句
            for clause in ["ORDER BY", "GROUP BY", "HAVING"]:
                if clause in sql.upper():
                    idx = sql.upper().find(clause)
                    # 找到下一个主要关键字或结尾
                    end_idx = len(sql)
                    for next_clause in ["LIMIT", "OFFSET", "FETCH", ";"]:
                        next_idx = sql.upper().find(next_clause, idx + len(clause))
                        if next_idx != -1 and next_idx < end_idx:
                            end_idx = next_idx
                    sql = sql[:idx] + sql[end_idx:]
                    logger.info(f"移除 {clause} 子句: {sql[:100]}")
                    break

        # 4. 数据类型错误 - 尝试添加类型转换
        if "type" in error_lower or "cast" in error_lower:
            logger.warning(f"类型错误，可能需要手动修正: {error}")

        return sql.strip()

    async def execute_step(
        self,
        step: QueryStep,
        create_temp_table: bool = True,
    ) -> StepExecutionResult:
        """
        执行单个步骤，支持重试

        Args:
            step: 查询步骤
            create_temp_table: 是否创建临时表存储结果

        Returns:
            步骤执行结果
        """
        result = StepExecutionResult(
            step_id=step.step_id,
            success=False,
            sql=step.sql,
        )

        current_sql = step.sql

        for retry in range(self.MAX_RETRY + 1):
            try:
                result.retry_count = retry

                if create_temp_table and step.result_table_name and not step.is_final:
                    # 创建临时表存储中间结果
                    temp_sql = self._create_temp_table_sql(step.result_table_name, current_sql)
                    self.db_connector.execute_query(temp_sql)

                    # 查询临时表获取结果
                    select_sql = f"SELECT * FROM {step.result_table_name}"
                    results = self.db_connector.execute_query(select_sql)
                else:
                    # 直接执行查询
                    results = self.db_connector.execute_query(current_sql)

                # 缓存结果
                self.intermediate_results[step.step_id] = results

                result.success = True
                result.sql = current_sql
                result.results = results
                result.row_count = len(results)

                logger.info(f"步骤 {step.step_id} 执行成功，返回 {result.row_count} 行")
                return result

            except Exception as e:
                error_msg = str(e)
                result.error_history.append(f"重试 {retry}: {error_msg}")
                logger.warning(f"步骤 {step.step_id} 执行失败 (重试 {retry}/{self.MAX_RETRY}): {error_msg}")

                if retry < self.MAX_RETRY:
                    # 尝试修正 SQL
                    current_sql = self._fix_sql_on_error(step, error_msg, retry + 1)
                    result.sql = current_sql
                else:
                    result.error = f"执行失败，已重试 {self.MAX_RETRY} 次: {error_msg}"

        return result

    async def execute_plan(self, plan: QueryPlan) -> QueryPlanExecutionResult:
        """
        执行查询计划

        按 execution_order 执行步骤：
        - 同一层的步骤可以并行执行
        - 不同层之间串行执行
        """
        result = QueryPlanExecutionResult(
            success=False,
            plan=plan,
            execution_log=[],
        )

        result.execution_log.append(f"开始执行查询计划: {plan.plan_id}")
        result.execution_log.append(f"计划包含 {len(plan.steps)} 个步骤")

        # 清空中间结果缓存
        self.intermediate_results.clear()

        # 按执行顺序执行
        for layer_idx, layer_step_ids in enumerate(plan.execution_order):
            result.execution_log.append(f"\n=== 执行层 {layer_idx + 1}: {layer_step_ids} ===")

            # 获取本层的步骤
            layer_steps = [plan.get_step(sid) for sid in layer_step_ids if plan.get_step(sid)]

            if len(layer_steps) > 1:
                # 并行执行
                result.execution_log.append(f"并行执行 {len(layer_steps)} 个步骤")
                tasks = [self.execute_step(step) for step in layer_steps]
                step_results = await asyncio.gather(*tasks)
            else:
                # 串行执行
                result.execution_log.append(f"串行执行步骤")
                step_results = [await self.execute_step(step) for step in layer_steps]

            # 检查执行结果
            for step_result in step_results:
                result.step_results[step_result.step_id] = step_result

                if step_result.success:
                    result.execution_log.append(
                        f"  ✅ 步骤 {step_result.step_id} 成功，{step_result.row_count} 行"
                    )
                else:
                    result.execution_log.append(
                        f"  ❌ 步骤 {step_result.step_id} 失败: {step_result.error}"
                    )
                    result.error = f"步骤 {step_result.step_id} 执行失败: {step_result.error}"
                    result.execution_log.append(f"\n查询计划执行失败!")
                    return result

        # 获取最终结果
        final_step = plan.get_final_step()
        if final_step and final_step.step_id in result.step_results:
            final_result = result.step_results[final_step.step_id]
            result.final_results = final_result.results
            result.final_row_count = final_result.row_count

        result.success = True
        result.execution_log.append(f"\n查询计划执行成功! 最终结果: {result.final_row_count} 行")

        return result

    def get_intermediate_result(self, step_id: str) -> Optional[List[Dict[str, Any]]]:
        """获取中间结果"""
        return self.intermediate_results.get(step_id)

    def clear_cache(self):
        """清空缓存"""
        self.intermediate_results.clear()
        self.temp_table_counter = 0




class GenerateSQLTool(BaseTool):
    """生成 SQL 查询的工具"""
    
    def __init__(self):
        super().__init__(
            name="generate_sql",
            description="根据自然语言查询生成 SQL 语句，支持复杂查询的分解和查询计划生成",
        )
        self.llm_config = {}
        self.sql_agent = None
    
    def _init_sql_agent(self):
        if self.sql_agent is None:
            db_connector = DatabaseConnector()
            db_type = db_connector.db_type if hasattr(db_connector, 'db_type') else "mysql"
            logger.info(f"======== 初始化 SQL 生成智能体（单例模式），数据库类型: {db_type}")
            self.sql_agent = EnhancedSQLGenerationAgent(
                db_connector=db_connector,
                db_type=db_type,
                llm_config=self.llm_config,
            )
    
    async def run_async(
        self,
        args: dict,
        tool_context: ToolContext
    ):
        """
        异步生成 SQL 查询并分析复杂度
        
        如果 SQL 有嵌套且复杂，会创建查询计划，列出需要的多个 SQL 查询步骤，
        支持并行或串行关系。
        
        Args:
            args: 包含 query 和 context 参数的字典
            tool_context: 工具上下文
            
        Returns:
            dict: 执行结果，包含 SQL、查询计划等信息
        """
        try:
            query = args.get("query")
            context = args.get("context", {})
            
            if not query:
                return self._create_tool_result(
                    success=False,
                    error="缺少查询语句参数"
                )             
            
            # 初始化 SQL 生成智能体
            self._init_sql_agent()
            
            # 构建匹配信息
            tables_info = context.get("tables", [])
            columns_info = context.get("columns", [])
            values_info = context.get("text_values", [])
            
            matched_tables = [
                MatchedTable(
                    name=t.get("table_name", ""),
                    description=t.get("description", ""),
                    score=t.get("score", 0.0)
                )
                for t in tables_info[:5]
            ]
            
            matched_columns = [
                MatchedColumn(
                    name=c.get("column_name", ""),
                    table_name=c.get("table_name", ""),
                    description=c.get("column_description", ""),
                    score=c.get("score", 0.0)
                )
                for c in columns_info[:10]
            ]
            
            matched_values = [
                MatchedValue(
                    value=v.get("value", ""),
                    column_name=v.get("column_name", ""),
                    table_name=v.get("table_name", ""),
                    score=v.get("score", 0.0)
                )
                for v in values_info[:10]
            ]
            
            # 创建 SQL 生成请求
            db_type = self.sql_agent.db_type
            db_config = DatabaseConfig(db_type=db_type)
            
            request = SQLGenerationRequest(
                query=query,
                matched_tables=matched_tables,
                matched_columns=matched_columns,
                matched_values=matched_values,
                db_config=db_config,
                execute=False,
                limit=100
            )
            
            # 先生成基础 SQL
            base_response = await self.sql_agent.generate_sql(request)
            
            if not base_response.success or not base_response.sql:
                return self._create_tool_result(
                    success=False,
                    error=base_response.error or "无法生成 SQL"
                )
            
            sql = base_response.sql
            
            # 分析 SQL 复杂度并生成查询计划
            if not self.sql_agent.plan_executor:
                # 如果没有执行器，直接返回简单结果
                return self._create_tool_result(
                    success=True,
                    data={
                        "sql": sql,
                        "needs_decomposition": False,
                        "plan": None,
                        "steps": [],
                        "execution_order": []
                    },
                    display_text="成功生成 SQL 查询（简单查询）"
                )
            
            # 分析 SQL 复杂度
            complexity = self.sql_agent.plan_executor._analyze_sql_complexity(sql)
            
            if not complexity.get("needs_decomposition"):
                # 简单查询，不需要分步
                return self._create_tool_result(
                    success=True,
                    data={
                        "sql": sql,
                        "needs_decomposition": False,
                        "plan": None,
                        "steps": [],
                        "execution_order": []
                    },
                    display_text="成功生成 SQL 查询（简单查询）"
                )
            
            # 复杂查询，生成查询计划
            plan = self.sql_agent.plan_executor.decompose_query(sql, query)
            
            # 构建计划信息
            steps_info = []
            for step in plan.steps:
                steps_info.append({
                    "step_id": step.step_id,
                    "description": step.description,
                    "sql": step.sql[:200] + "..." if len(step.sql) > 200 else step.sql,
                    "depends_on": step.depends_on,
                    "is_final": step.is_final,
                    "execution_type": "并行" if not step.depends_on else "串行"
                })
            
            # 构建执行顺序信息
            execution_info = []
            for layer_idx, layer_step_ids in enumerate(plan.execution_order):
                layer_steps = [plan.get_step(sid) for sid in layer_step_ids if plan.get_step(sid)]
                execution_type = "并行" if len(layer_steps) > 1 else "串行"
                execution_info.append({
                    "layer": layer_idx + 1,
                    "step_ids": layer_step_ids,
                    "execution_type": execution_type,
                    "description": f"第 {layer_idx + 1} 层: {execution_type}执行 {len(layer_steps)} 个步骤"
                })
            
            return self._create_tool_result(
                success=True,
                data={
                    "sql": sql,
                    "needs_decomposition": True,
                    "plan": {
                        "plan_id": plan.plan_id,
                        "description": plan.description,
                        "step_count": len(plan.steps),
                        "execution_layers": len(plan.execution_order)
                    },
                    "steps": steps_info,
                    "execution_order": execution_info
                },
                display_text="成功生成 SQL 查询（复杂查询，已生成查询计划）"
            )
            
        except Exception as e:
            import traceback
            error_msg = str(e)
            logger.info(f"[WARN] generate_sql 错误: {error_msg}")
            try:
                traceback.print_exc()
            except:
                pass
            return self._create_tool_result(
                success=False,
                error=error_msg
            )
    
    def _get_declaration(self):
        """获取函数声明"""
        return FunctionDeclaration(
            name=self.name,
            description=self.description,
            parameters={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "自然语言查询语句",
                    },
                    "context": {
                        "type": "object",
                        "description": "查询上下文，包含表、字段、值等匹配信息",
                        "properties": {
                            "tables": {
                                "type": "array",
                                "description": "匹配的表信息"
                            },
                            "columns": {
                                "type": "array",
                                "description": "匹配的字段信息"
                            },
                            "text_values": {
                                "type": "array",
                                "description": "匹配的文本值信息"
                            }
                        }
                    }
                },
                "required": ["query", "context"]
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


# ============================================================
# ExecutePlan 工具（执行查询计划）
# ============================================================

class ExecutePlanTool(BaseTool):
    """执行查询计划的工具"""
    
    def __init__(self):
        super().__init__(
            name="execute_plan",
            description="执行查询计划，分步执行并输出每步状态。支持复杂查询的分解执行、错误修复和重试机制。",
        )
    
    async def run_async(
        self,
        args: dict,
        tool_context: ToolContext
    ):
        """
        执行查询计划
        
        如果提供了 plan_info 且 needs_decomposition 为 True，则分步执行，输出每步的状态。
        如果某步骤有错误，会根据数据库反馈的报错修复 SQL。
        每一步有一次修复的机会。
        
        Args:
            args: 包含 sql 和 plan_info 参数的字典
            tool_context: 工具上下文
            
        Returns:
            dict: 执行结果，包含每步的状态和最终结果
        """
        try:
            sql = args.get("sql")
            plan_info = args.get("plan_info")
            
            if not sql:
                return self._create_tool_result(
                    success=False,
                    error="缺少 SQL 语句参数"
                )
            
            # 创建数据库连接器
            from my_agent.tools.database_tool import DatabaseConnector
            db_connector = DatabaseConnector()
            db_connector.connect()
            
            # 创建 SQL 生成智能体
            db_type = db_connector.db_type if hasattr(db_connector, 'db_type') else "mysql"
            from my_agent.schema.data_model import DatabaseConfig
            db_config = DatabaseConfig(db_type=db_type)
            
            sql_agent = EnhancedSQLGenerationAgent(
                db_connector=db_connector,
                db_type=db_type,
            )
            
            if plan_info and plan_info.get("needs_decomposition"):
                # 分步执行查询计划
                plan = plan_info.get("plan", {})
                execution_order = plan_info.get("execution_order", [])
                
                logger.info(f"\n开始执行查询计划: {plan.get('plan_id', 'unknown')}")
                logger.info(f"   计划描述: {plan.get('description', '')}")
                logger.info(f"   步骤数: {plan.get('step_count', 0)}")
                logger.info(f"   执行层数: {plan.get('execution_layers', 0)}")
                logger.info(f"\n   执行顺序:")
                for exec_info in execution_order:
                    logger.info(f"     {exec_info.get('description', '')}")
                logger.info()
                
                # 重新生成查询计划并执行 - 使用简化的异步处理
                async def execute():
                    if not sql_agent.plan_executor:
                        return None
                    
                    # 重新分解查询生成计划（确保使用最新的 SQL）
                    query_plan = sql_agent.plan_executor.decompose_query(sql, plan.get("description", ""))
                    
                    # 执行查询计划
                    result = await sql_agent.plan_executor.execute_plan(query_plan)
                    return result
                
                # 简化的异步执行逻辑
                try:
                    result = asyncio.run(execute())
                except RuntimeError:
                    # 如果事件循环已经在运行，使用线程池
                    import concurrent.futures
                    with concurrent.futures.ThreadPoolExecutor() as executor:
                        future = executor.submit(asyncio.run, execute())
                        result = future.result()
                
                if not result:
                    return self._create_tool_result(
                        success=False,
                        error="无法创建查询计划执行器"
                    )
                
                # 构建详细的执行结果
                step_results = []
                for step_id, step_result in result.step_results.items():
                    status_text = "成功" if step_result.success else f"失败 (重试 {step_result.retry_count} 次): {step_result.error}"
                    
                    step_results.append({
                        "step_id": step_id,
                        "success": step_result.success,
                        "sql": step_result.sql[:200] + "..." if len(step_result.sql) > 200 else step_result.sql,
                        "row_count": step_result.row_count,
                        "retry_count": step_result.retry_count,
                        "error": step_result.error,
                        "status": status_text,
                        "error_history": step_result.error_history if hasattr(step_result, 'error_history') else []
                    })
                
                # 打印执行日志（使用安全打印避免编码问题）
                execution_log = []
                if result.execution_log:
                    try:
                        logger.info("\n执行日志:")
                        for log_entry in result.execution_log:
                            logger.info(f"   {log_entry}")
                            execution_log.append(log_entry)
                    except:
                        # 如果打印失败，静默忽略
                        pass
                
                return self._create_tool_result(
                    success=result.success,
                    data={
                        "plan_id": result.plan.plan_id,
                        "step_results": step_results,
                        "execution_log": execution_log,
                        "final_row_count": result.final_row_count,
                        "final_results": result.final_results[:10] if result.final_results else [],
                        "error": result.error
                    },
                    display_text=f"查询计划执行{'成功' if result.success else '失败'}"
                )
            else:
                # 简单查询，直接执行
                logger.info("\n[INFO] 执行简单查询（无需分步）\n")
                logger.info(f"   SQL: {sql[:100]}...\n")
                
                try:
                    # 直接执行 SQL
                    results = db_connector.execute_query(sql)
                    
                    return self._create_tool_result(
                        success=True,
                        data={
                            "step_results": [{
                                "step_id": "step_1",
                                "success": True,
                                "sql": sql,
                                "row_count": len(results) if results else 0,
                                "retry_count": 0,
                                "status": "成功"
                            }],
                            "execution_log": [f"执行简单查询: {sql[:100]}...", f"返回 {len(results) if results else 0} 行结果"],
                            "final_row_count": len(results) if results else 0,
                            "final_results": results[:10] if results else []
                        },
                        display_text=f"简单查询执行成功，返回 {len(results) if results else 0} 行结果"
                    )
                except Exception as e:
                    error_msg = str(e)
                    logger.info(f"[ERROR] 执行失败: {error_msg}\n")
                    
                    # 尝试修复并重试一次
                    try:
                        from my_agent.schema.data_model import QueryStep
                        temp_step = QueryStep(
                            step_id="step_1",
                            sql=sql,
                            description="简单查询",
                            depends_on=[],
                            result_table_name="",
                            is_final=True
                        )
                        fixed_sql = sql_agent.plan_executor._fix_sql_on_error(temp_step, error_msg, 1)
                        logger.info(f"[FIX] 尝试修复 SQL...\n   修复后: {fixed_sql[:100]}...\n")
                        
                        results = db_connector.execute_query(fixed_sql)
                        
                        return self._create_tool_result(
                            success=True,
                            data={
                                "step_results": [{
                                    "step_id": "step_1",
                                    "success": True,
                                    "sql": fixed_sql,
                                    "row_count": len(results) if results else 0,
                                    "retry_count": 1,
                                    "status": "成功 (修复后)"
                                }],
                                "execution_log": [
                                    f"首次执行失败: {error_msg}",
                                    f"修复 SQL 后重新执行",
                                    f"返回 {len(results) if results else 0} 行结果"
                                ],
                                "final_row_count": len(results) if results else 0,
                                "final_results": results[:10] if results else []
                            },
                            display_text=f"查询修复后执行成功，返回 {len(results) if results else 0} 行结果"
                        )
                    except Exception as retry_error:
                        return self._create_tool_result(
                            success=False,
                            data={
                                "step_results": [{
                                    "step_id": "step_1",
                                    "success": False,
                                    "sql": sql,
                                    "error": f"原始错误: {error_msg}，修复后错误: {str(retry_error)}",
                                    "retry_count": 1,
                                    "status": f"失败: {error_msg}"
                                }],
                                "execution_log": [
                                    f"首次执行失败: {error_msg}",
                                    f"修复后执行仍失败: {str(retry_error)}"
                                ],
                                "error": f"执行失败: {error_msg}，修复后仍失败: {str(retry_error)}"
                            },
                            display_text=f"查询执行失败: {error_msg}"
                        )
            
        except Exception as e:
            import traceback
            error_msg = str(e)
            logger.info(f"[WARN] execute_plan 错误: {error_msg}")
            try:
                traceback.print_exc()
            except:
                pass
            return self._create_tool_result(
                success=False,
                error=error_msg
            )
    
    def _get_declaration(self):
        """获取函数声明"""
        from google.genai.types import FunctionDeclaration
        return FunctionDeclaration(
            name=self.name,
            description=self.description,
            parameters={
                "type": "object",
                "properties": {
                    "sql": {
                        "type": "string",
                        "description": "要执行的 SQL 语句",
                    },
                    "plan_info": {
                        "type": "object",
                        "description": "查询计划信息（来自 generate_sql 的返回，包含 plan、steps、execution_order 等）",
                        "properties": {
                            "needs_decomposition": {
                                "type": "boolean",
                                "description": "是否需要分步执行"
                            },
                            "plan": {
                                "type": "object",
                                "description": "查询计划详情"
                            },
                            "execution_order": {
                                "type": "array",
                                "description": "执行顺序"
                            }
                        }
                    }
                },
                "required": ["sql"]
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
