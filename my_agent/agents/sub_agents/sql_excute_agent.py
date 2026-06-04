# -*- coding: utf-8 -*-
import ast
import json
import os
import re
import sys
from typing import Any, AsyncGenerator, Dict, Optional

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from typing_extensions import override

from google.adk.agents import BaseAgent, LlmAgent
from google.adk.agents.invocation_context import InvocationContext
from google.adk.events import Event
from google.adk.planners import PlanReActPlanner
from config.conf import setting
from prompt.sql_dialect import build_sql_generate_prompt
from prompt.sql_generate_prompt import sql_generate_prompt
from tools.base import create_adk_agent
from tools.database_tool import DatabaseConnector
from tools.neo4j_tool import Neo4jConnector
from tools.sql_excute_tool import create_sql_executor_tool
from utility import logger
from utility.utility import sanitize_for_state


def _event_text(event: Event) -> str:
    if not event.content or not event.content.parts:
        return ""
    return "".join(
        part.text
        for part in event.content.parts
        if getattr(part, "text", None) and not getattr(part, "thought", False)
    )


def _extract_first_json_object(text: str) -> str:
    start = text.find("{")
    if start < 0:
        raise ValueError("No JSON object found")
    depth = 0
    in_string = False
    escape = False
    for pos in range(start, len(text)):
        char = text[pos]
        if in_string:
            if escape:
                escape = False
            elif char == "\\":
                escape = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return text[start:pos + 1]
    raise ValueError("Unclosed JSON object")


def _extract_sql_from_kimi_protocol(text: str) -> Optional[str]:
    pattern = re.compile(
        r"functions\.execute_sql_query\s*:\s*\d+\s*<\|tool_call_argument_begin\|>",
        re.MULTILINE,
    )
    match = pattern.search(text)
    if not match:
        return None
    segment = text[match.end():]
    if "<|tool_call_argument_end|>" in segment:
        segment = segment.split("<|tool_call_argument_end|>", 1)[0]
    try:
        payload = json.loads(_extract_first_json_object(segment))
    except Exception:
        try:
            payload = ast.literal_eval(_extract_first_json_object(segment))
        except Exception as e:
            logger.warning(f"[KIMI_TOOL_COMPAT] SQL 参数解析失败: {e}")
            return None
    if isinstance(payload, dict):
        sql = payload.get("sql")
        return str(sql).strip() if sql else None
    return None


def _extract_sql_from_python_style(text: str) -> Optional[str]:
    pattern = re.compile(
        r"execute_sql_query(?:\.execute_sql_query)?\s*\(\s*sql\s*=\s*([\"'])(.*?)\1\s*\)",
        re.DOTALL,
    )
    match = pattern.search(text)
    if match:
        return match.group(2).strip()
    return None


def _row_count(data: Any) -> Optional[int]:
    if isinstance(data, list):
        return len(data)
    if isinstance(data, dict):
        for key in ("rows", "data"):
            value = data.get(key)
            if isinstance(value, list):
                return len(value)
    return None


def _success_summary(data: Any) -> str:
    count = _row_count(data)
    if count is None:
        return "查询已成功完成，结果已返回。"
    return f"查询已成功完成，共返回 {count} 条记录。"


def _failure_summary(error: Any) -> str:
    detail = str(error or "").strip()
    if detail:
        return (
            "查询暂未成功。请补充更明确的查询条件，例如时间范围、指标口径、"
            f"统计维度或筛选对象后再试。失败原因：{detail}"
        )
    return "查询暂未成功。请补充更明确的查询条件，例如时间范围、指标口径、统计维度或筛选对象后再试。"


def _merge_state_delta(event: Event, values: Dict[str, Any]):
    event.actions.state_delta = event.actions.state_delta or {}
    event.actions.state_delta.update(sanitize_for_state(values))


def _merge_session_state(ctx: InvocationContext, values: Dict[str, Any]):
    if ctx and ctx.session and ctx.session.state is not None:
        ctx.session.state.update(sanitize_for_state(values))


async def _handle_text_tool_protocol(agent, event: Event, ctx: InvocationContext) -> bool:
    if event.author != agent.name or not event.is_final_response():
        return False
    text = _event_text(event)
    if not text:
        return False

    sql = _extract_sql_from_kimi_protocol(text) or _extract_sql_from_python_style(text)
    if not sql:
        return False

    try:
        logger.info(f"[KIMI_TOOL_COMPAT] 手动执行 SQL 工具: {sql}")
        result = agent.execute_sql_tool(sql=sql, tool_context=ctx)
        event.actions.state_delta = event.actions.state_delta or {}
        event.actions.state_delta["sql"] = sql
        if result.get("error"):
            error = result.get("error")
            _merge_state_delta(event, {
                "error": error,
                "sql_query_success": False,
                "query_summary": _failure_summary(error),
            })
            _merge_session_state(ctx, {
                "sql": sql,
                "error": error,
                "sql_query_success": False,
                "query_summary": _failure_summary(error),
            })
        else:
            data = sanitize_for_state(result.get("data"))
            event.actions.escalate = True
            _merge_state_delta(event, {
                "database_data": data,
                "error": "",
                "sql_query_success": True,
                "query_summary": _success_summary(result.get("data")),
            })
            _merge_session_state(ctx, {
                "sql": sql,
                "database_data": data,
                "error": "",
                "sql_query_success": True,
                "query_summary": _success_summary(result.get("data")),
            })
        event.actions.state_delta["kimi_tool_compat"] = {
            "tool": "execute_sql_query",
            "success": not bool(result.get("error")),
        }
        return True
    except Exception as e:
        logger.exception(f"[KIMI_TOOL_COMPAT] SQL 工具执行失败: {e}")
        _merge_state_delta(event, {
            "error": str(e),
            "sql_query_success": False,
            "query_summary": _failure_summary(e),
        })
        _merge_session_state(ctx, {
            "error": str(e),
            "sql_query_success": False,
            "query_summary": _failure_summary(e),
        })
        return False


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
    execute_sql_tool: Optional[Any] = None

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
        dialect_prompt = build_sql_generate_prompt(sql_generate_prompt, db_connector.db_type.value)
        llm_agent = create_adk_agent(
            name=name,
            llm_config=llm_config,
            instruction=dialect_prompt,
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
            'db_connector', 'neo4j_connector', 'model', 'llm_config', 'llm_agent', 'execute_sql_tool'
        })
        self.db_connector = db_connector
        self.neo4j_connector = neo4j_connector
        self.llm_config = llm_config
        self.llm_agent = llm_agent
        self.execute_sql_tool = execute_sql_tool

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
            # logger.info(f"[SQL_EXECUTOR_EVENT] 接收事件 #{event_count}: {type(event).__name__}")
            # logger.info(f"[SQL_EXECUTOR_EVENT] 输出内容: {event}")
            parts = getattr(getattr(event, "content", None), "parts", None) or []
            for part in parts:
                if part.function_call:
                    event.actions.state_delta = sanitize_for_state(part.function_call.args)
                    logger.info(f"[SQL_EXECUTOR_LLM_RESPONSE] LLM 响应文本: {part}")
                if part.function_response and part.function_response.name == "execute_sql_query":
                    response = part.function_response.response or {}
                    if not response.get("error"):
                        data = response.get("data")
                        summary = _success_summary(data)
                        event.actions.escalate = True
                        _merge_state_delta(event, {
                            "database_data": data,
                            "error": "",
                            "sql_query_success": True,
                            "query_summary": summary,
                        })
                        _merge_session_state(ctx, {
                            "database_data": sanitize_for_state(data),
                            "error": "",
                            "sql_query_success": True,
                            "query_summary": summary,
                        })
                    else:
                        error = response.get("error")
                        summary = _failure_summary(error)
                        _merge_state_delta(event, {
                            "error": error,
                            "sql_query_success": False,
                            "query_summary": summary,
                        })
                        _merge_session_state(ctx, {
                            "error": error,
                            "sql_query_success": False,
                            "query_summary": summary,
                        })
            await _handle_text_tool_protocol(self, event, ctx)
            yield event

        logger.info(f"[SQL_EXECUTOR_END] {self.name} 智能体执行完成，共处理 {event_count} 个事件")
