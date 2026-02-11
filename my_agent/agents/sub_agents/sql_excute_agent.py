# -*- coding: utf-8 -*-
import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from typing_extensions import override
from tools.sql_excute import create_sql_executor_tool
from typing import Any, Dict, Optional, AsyncGenerator

from prompt.sql_generate_prompt import sql_generate_prompt
from utility import logger
from tools.base import create_adk_agent
from tools.database_tool import DatabaseConnector
from tools.neo4j_tool import Neo4jConnector
from config.conf import setting
from google.adk.agents import LlmAgent, BaseAgent
from google.adk.agents.invocation_context import InvocationContext
from google.adk.events import Event
# ============================================================
# 自定义 SQL 执行智能体
# ============================================================

class SQLExecutorAgent(BaseAgent):
    """
    自定义 SQL 执行智能体

    根据 SQL 方案生成器的输出，生成并执行 SQL 查询。
    如果出错，尝试修复并重新执行。如果成功，返回结果。

    关键点：不使用内部的 LlmAgent 来避免覆盖 session state
    """
    
    # Pydantic 字段声明
    db_connector: Optional[DatabaseConnector] = None
    neo4j_connector: Optional[Neo4jConnector] = None
    model: str = setting.DEFAULT_MODEL
    llm_config: Optional[Dict[str, Any]] = None
    llm_agent: Optional[LlmAgent] = None
    
    model_config = {"arbitrary_types_allowed": True}
    
    def __init__(
        self,
        name: str,
        db_connector: DatabaseConnector,
        neo4j_connector: Neo4jConnector,
        model: str = setting.DEFAULT_MODEL,
        llm_config: Optional[Dict[str, Any]] = None
    ):
        """
        初始化 SQL 执行智能体
        
        Args:
            name: 智能体名称
            db_connector: 数据库连接器
            neo4j_connector: Neo4j 连接器
            model: 使用的模型
            llm_config: LLM 配置
        """
        # 创建 SQL 执行工具
        execute_sql_tool = create_sql_executor_tool(db_connector)
        llm_agent = create_adk_agent(
            name="SQLExecutorLLM",
            llm_config=llm_config,
            instruction=sql_generate_prompt,
            tools=[execute_sql_tool],  # 无需工具，仅生成方案
            output_key="query_result"  # 将输出保存到 sql_plan 状态键
        )
        # 调用 BaseAgent 初始化（必须先调用 super().__init__）
        super().__init__(
            name=name,
            sub_agents=[]  # 不使用 sub_agents，在 _run_async_impl 中直接调用
        )
        
        # 然后设置字段（使用 Pydantic 的 model_set）
        self.model_fields_set.update({
            'db_connector', 'neo4j_connector', 'model', 'llm_config', 'llm_agent'
        })
        self.db_connector = db_connector
        self.neo4j_connector = neo4j_connector
        self.model = model
        self.llm_config = llm_config
        self.llm_agent = llm_agent
    
    @override
    async def _run_async_impl(
        self, ctx: InvocationContext
    ) -> AsyncGenerator[Event, None]:
        """执行 SQL 查询"""
        logger.info(f"[SQL_EXECUTOR_START] {self.name} 智能体开始执行")
        
        # 从会话状态获取信息，并保留原始 sql_plan
        sql_plan = ctx.session.state.get("sql_plan", "")
        user_question = ctx.session.state.get("user_question", "")
        graph_info = ctx.session.state.get("graph_info", "")
        
        logger.info(f"[SQL_EXECUTOR_INPUT] 读取会话状态信息:")
        logger.info(f"[SQL_EXECUTOR_INPUT] - user_question: {user_question}")
        logger.info(f"[SQL_EXECUTOR_INPUT] - graph_info: {str(graph_info)[:200]}")
        logger.info(f"[SQL_EXECUTOR_INPUT] - sql_plan: {sql_plan}")
        
        logger.info(f"[SQL_EXECUTOR_LLM_CALL] 调用 LLM 生成 SQL 并执行")
        event_count = 0
        async for event in self.llm_agent.run_async(ctx):
            event_count += 1
            logger.info(f"[SQL_EXECUTOR_EVENT] 接收事件 #{event_count}: {type(event).__name__}")
            
            # 记录重要的事件内容
            if hasattr(event, 'content') and event.content:
                for part in event.content.parts:
                    logger.info(f"[SQL_EXECUTOR_LLM_RESPONSE] LLM 响应文本: {part}")
            
            if hasattr(event, 'function_response') and event.function_response:
                logger.info(f"[SQL_EXECUTOR_TOOL_RESULT] 工具调用结果: {event.function_response.name}")
            
            yield event
        
        # 执行完成后，验证 sql 字段是否被正确保存
        logger.info(f"[SQL_EXECUTOR_VERIFY] 验证 SQL 字段是否已保存到会话状态")
        final_sql = ctx.session.state.get("sql", "")
        if final_sql:
            logger.info(f"[SQL_EXECUTOR_VERIFY_OK] SQL 字段已成功保存: {final_sql[:100]}")
        else:
            logger.warning(f"[SQL_EXECUTOR_VERIFY_FAIL] SQL 字段为空，可能未被成功保存")
        
        query_result = ctx.session.state.get("query_result", "")
        logger.info(f"[SQL_EXECUTOR_OUTPUT] 最终查询结果: {str(query_result)[:200]}")
        
        logger.info(f"[SQL_EXECUTOR_END] {self.name} 智能体执行完成，共处理 {event_count} 个事件")