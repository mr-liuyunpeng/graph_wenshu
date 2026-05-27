# -*- coding: utf-8 -*-
import os
import sys
from typing import Any, AsyncGenerator, Dict, Optional

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from typing_extensions import override

from google.adk.agents import BaseAgent, LlmAgent
from google.adk.agents.invocation_context import InvocationContext
from google.adk.events import Event
from google.adk.planners import PlanReActPlanner
from config.conf import setting
from prompt.sql_generate_prompt import sql_generate_prompt
from tools.base import create_adk_agent
from tools.database_tool import DatabaseConnector
from tools.neo4j_tool import Neo4jConnector
from tools.sql_excute_tool import create_sql_executor_tool
from utility import logger
from utility.utility import sanitize_for_state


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
    name: str = ""
    db_connector: Optional[DatabaseConnector] = None
    neo4j_connector: Optional[Neo4jConnector] = None
    llm_config: Optional[Dict[str, Any]] = None
    llm_agent: Optional[LlmAgent] = None

    def __init__(
            self,
            name: str,
            db_connector: DatabaseConnector,
            neo4j_connector: Neo4jConnector,
            llm_config: Optional[Dict[str, Any]] = None
    ):
        """
        初始化 SQL 执行智能体
        Args:
            name: 智能体名称
            db_connector: 数据库连接器
            neo4j_connector: Neo4j 连接器
            llm_config: LLM 配置
        """
        # 创建 SQL 执行工具
        execute_sql_tool = create_sql_executor_tool(db_connector)
        llm_agent = create_adk_agent(
            name=name,
            llm_config=llm_config,
            instruction=sql_generate_prompt,
            planner=PlanReActPlanner(),
            tools=[execute_sql_tool],  # 无需工具，仅生成方案
            output_key="query_result"  # 将输出保存到 query_result 状态键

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
        graph_info = ctx.session.state.get("graph_info", "")

        # 从 ADK event history 提取当前用户问题（state 已瘦身，不再存 user_question）
        user_question = ""
        for ev in reversed(ctx.session.events):
            if getattr(ev, 'author', '') == 'user' and ev.content and ev.content.parts:
                user_question = next(
                    (getattr(p, 'text', '') for p in ev.content.parts if getattr(p, 'text', None)),
                    ""
                )
                if user_question:
                    break

        logger.info(f"[SQL_EXECUTOR_INPUT] 读取会话状态信息:")
        logger.info(f"[SQL_EXECUTOR_INPUT] - user_question: {user_question}")
        logger.info(f"[SQL_EXECUTOR_INPUT] - graph_info: {str(graph_info)}")
        logger.info(f"[SQL_EXECUTOR_INPUT] - sql_plan: {sql_plan}")
        logger.info(f"[SQL_EXECUTOR_LLM_CALL] 调用 LLM 生成 SQL 并执行")
        event_count = 0
        async for event in self.llm_agent.run_async(ctx):
            event_count += 1
            logger.info(f"[SQL_EXECUTOR_EVENT] 接收事件 #{event_count}: {type(event).__name__}")
            logger.info(f"[SQL_EXECUTOR_EVENT] 输出内容: {event}")
            for part in event.content.parts:
                if part.function_call:
                    event.actions.state_delta = sanitize_for_state(part.function_call.args)
                    logger.info(f"[SQL_EXECUTOR_LLM_RESPONSE] LLM 响应文本: {part}")
                if part.function_response and part.function_response.name == "execute_sql_query":
                    if not part.function_response.response.get("error"):
                        event.actions.escalate = True
                        event.actions.state_delta = sanitize_for_state({"database_data": part.function_response.response.get("data")})
                    else:
                        event.actions.state_delta = sanitize_for_state({"error": part.function_response.response.get("error")})
            yield event

        logger.info(f"[SQL_EXECUTOR_END] {self.name} 智能体执行完成，共处理 {event_count} 个事件")
