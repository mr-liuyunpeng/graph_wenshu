# -*- coding: utf-8 -*-
"""Router + deterministic workflow runtime for BI query execution."""

import json
import os
import re
import sys
from typing import Any, AsyncGenerator, Dict, List, Optional, Tuple

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from google.adk.agents import BaseAgent
from google.adk.agents.invocation_context import InvocationContext
from google.adk.events import Event
from google.adk.planners import PlanReActPlanner
from typing_extensions import override

from agents.sub_agents.plot_agent import getPlotAgent
from agents.sub_agents.sql_excute_agent import SQLExecutorAgent
from agents.sub_agents.sql_plan_agent import getSqlPlanAgent
from prompt.router_prompt import route_decision_prompt
from tools.base import create_adk_agent
from tools.database_tool import DatabaseConnector
from tools.neo4j_tool import Neo4jConnector, SemanticSearchTool
from utility import logger
from utility.utility import sanitize_for_state


ROUTE_FULL_QUERY = "FULL_QUERY"
ROUTE_SQL_REWRITE = "SQL_REWRITE"
ROUTE_PLOT_ONLY = "PLOT_ONLY"
VALID_ROUTES = {ROUTE_FULL_QUERY, ROUTE_SQL_REWRITE, ROUTE_PLOT_ONLY}

STATE_KEYS = {
    "graph_info": "",
    "sql_plan": "",
    "query_result": "",
    "sql": "",
    "error": "",
    "plot_metadata": "",
    "database_data": "",
    "plot_data": "",
    "query_summary": "",
    "sql_query_success": "",
    "sql_plan_retry_count": 0,
    "sql_executor_retry_reason": "",
    "route_task": "",
    "route_reason": "",
    "route_decision": {},
    "previous_sql": "",
    "previous_sql_plan": "",
    "previous_query_result": "",
    "previous_database_data": "",
    "previous_plot_metadata": "",
    "previous_graph_info": "",
    "user_memory": "",
    "user_id": "",
}


class BIQueryWorkflowAgent(BaseAgent):
    """
    First-level BI Router Agent with deterministic execution.

    The Router only classifies the user's request. This runtime owns the order:
    - FULL_QUERY: SQLPlanGenerator -> SQLExecutor -> PlotGenerator
    - SQL_REWRITE: SQLExecutor -> PlotGenerator
    - PLOT_ONLY: PlotGenerator
    """

    name: str = "BIQueryWorkflow"
    router_agent: Optional[Any] = None
    sql_plan_agent: Optional[Any] = None
    sql_executor_agent: Optional[Any] = None
    plot_agent: Optional[Any] = None

    def __init__(
            self,
            name: str,
            router_agent: Optional[Any],
            sql_plan_agent: Any,
            sql_executor_agent: Any,
            plot_agent: Any,
    ):
        sub_agents = [
            agent for agent in [
                router_agent,
                sql_plan_agent,
                sql_executor_agent,
                plot_agent,
            ] if agent is not None
        ]
        super().__init__(name=name, sub_agents=sub_agents)
        self.model_fields_set.update({
            "router_agent",
            "sql_plan_agent",
            "sql_executor_agent",
            "plot_agent",
        })
        self.router_agent = router_agent
        self.sql_plan_agent = sql_plan_agent
        self.sql_executor_agent = sql_executor_agent
        self.plot_agent = plot_agent

    @override
    async def _run_async_impl(
            self, ctx: InvocationContext
    ) -> AsyncGenerator[Event, None]:
        self._ensure_state(ctx)
        previous_context = self._snapshot_previous_context(ctx)

        route_text = ""
        router_final_event = None
        router_state_decision = None

        if self.router_agent:
            logger.info("[BI_ROUTER_START] 开始执行 Router Agent")
            async for event in self.router_agent.run_async(ctx):
                route_text += self._event_text(event)
                router_state_decision = self._decision_from_state_delta(event) or router_state_decision
                if event.is_final_response():
                    router_final_event = event
            logger.info(f"[BI_ROUTER_RAW] Router 原始输出: {route_text}")
        else:
            logger.warning("[BI_ROUTER_MISSING] Router Agent 不可用，将使用规则兜底")

        decision = self._normalize_decision(
            router_state_decision or route_text,
            ctx,
            previous_context,
        )
        workflow_state_delta = self._apply_route_state(ctx, decision, previous_context)

        if router_final_event is not None:
            actions = getattr(router_final_event, "actions", None)
            if actions and getattr(actions, "state_delta", None) is not None:
                actions.state_delta.update(sanitize_for_state(workflow_state_delta))
            yield router_final_event

        route = decision["route"]
        steps = self._steps_for_route(route)
        logger.info(f"[BI_WORKFLOW_ROUTE] route={route}, steps={[name for name, _ in steps]}")

        for index, (step_name, agent) in enumerate(steps):
            if not agent:
                logger.error(f"[BI_WORKFLOW_STEP_MISSING] {step_name} Agent 不存在")
                ctx.session.state["error"] = f"{step_name} Agent 不存在"
                return

            if step_name == "PlotGenerator" and self._sql_executor_failed(ctx):
                logger.warning("[BI_WORKFLOW_CUTOFF] SQLExecutor failed; skip PlotGenerator")
                self._mark_sql_failure_cutoff(ctx)
                return

            async for event in self._run_step(step_name, agent, ctx):
                yield event

            if step_name == "SQLExecutor" and self._sql_executor_failed(ctx):
                has_plot_after = any(name == "PlotGenerator" for name, _ in steps[index + 1:])
                if not has_plot_after:
                    continue

                retry_count = self._int_state(ctx, "sql_plan_retry_count")
                if retry_count >= 1 or not self.sql_plan_agent:
                    logger.warning("[BI_WORKFLOW_CUTOFF] SQLExecutor retry exhausted; stop workflow")
                    self._mark_sql_failure_cutoff(ctx)
                    return

                logger.info("[BI_WORKFLOW_REPLAN] SQLExecutor failed; retry SQLPlanGenerator once")
                self._prepare_sql_plan_retry(ctx)
                async for event in self._run_step("SQLPlanGenerator", self.sql_plan_agent, ctx):
                    yield event

                self._prepare_sql_executor_retry(ctx)
                async for event in self._run_step("SQLExecutor", self.sql_executor_agent, ctx):
                    yield event

                if self._sql_executor_failed(ctx):
                    logger.warning("[BI_WORKFLOW_CUTOFF] SQLExecutor failed after replan; skip PlotGenerator")
                    self._mark_sql_failure_cutoff(ctx)
                    return

    def _ensure_state(self, ctx: InvocationContext):
        if not ctx.session.state:
            ctx.session.state.update(STATE_KEYS)
            ctx.session.state.pop("embedding_config", None)
            return
        ctx.session.state.pop("embedding_config", None)
        for key, default_value in STATE_KEYS.items():
            ctx.session.state.setdefault(key, default_value)

    def _snapshot_previous_context(self, ctx: InvocationContext) -> Dict[str, Any]:
        state = ctx.session.state or {}
        return {
            "previous_sql": state.get("sql", ""),
            "previous_sql_plan": state.get("sql_plan", ""),
            "previous_query_result": state.get("query_result", ""),
            "previous_database_data": state.get("database_data", ""),
            "previous_plot_metadata": state.get("plot_metadata", ""),
            "previous_graph_info": state.get("graph_info", ""),
        }

    def _apply_route_state(
            self,
            ctx: InvocationContext,
            decision: Dict[str, Any],
            previous_context: Dict[str, Any],
    ) -> Dict[str, Any]:
        state = ctx.session.state
        delta = {}
        state.update(previous_context)
        delta.update(previous_context)
        state["route_task"] = decision["route"]
        state["route_reason"] = decision["reason"]
        state["route_decision"] = sanitize_for_state(decision)
        delta["route_task"] = decision["route"]
        delta["route_reason"] = decision["reason"]
        delta["route_decision"] = sanitize_for_state(decision)

        route = decision["route"]
        if route == ROUTE_FULL_QUERY:
            self._clear_state(
                state,
                delta,
                [
                    "graph_info",
                    "sql_plan",
                    "query_result",
                    "sql",
                    "error",
                    "plot_metadata",
                    "database_data",
                    "plot_data",
                    "query_summary",
                    "sql_query_success",
                    "sql_plan_retry_count",
                    "sql_executor_retry_reason",
                ],
            )
        elif route == ROUTE_SQL_REWRITE:
            self._clear_state(
                state,
                delta,
                [
                    "query_result",
                    "sql",
                    "error",
                    "plot_metadata",
                    "database_data",
                    "plot_data",
                    "query_summary",
                    "sql_query_success",
                    "sql_plan_retry_count",
                    "sql_executor_retry_reason",
                ],
            )
            state["sql_plan"] = previous_context.get("previous_sql_plan", "")
            state["graph_info"] = previous_context.get("previous_graph_info", "")
            delta["sql_plan"] = state["sql_plan"]
            delta["graph_info"] = state["graph_info"]
        elif route == ROUTE_PLOT_ONLY:
            self._clear_state(
                state,
                delta,
                [
                    "error",
                    "plot_metadata",
                    "plot_data",
                    "query_summary",
                    "sql_query_success",
                    "sql_plan_retry_count",
                    "sql_executor_retry_reason",
                ],
            )
            state["sql"] = previous_context.get("previous_sql", "")
            state["database_data"] = previous_context.get("previous_database_data", "")
            state["query_result"] = previous_context.get("previous_query_result", "")
            delta["sql"] = state["sql"]
            delta["database_data"] = state["database_data"]
            delta["query_result"] = state["query_result"]
        return delta

    def _clear_state(self, state: Dict[str, Any], delta: Dict[str, Any], keys: List[str]):
        for key in keys:
            state[key] = 0 if key == "sql_plan_retry_count" else ("" if key != "route_decision" else {})
            delta[key] = state[key]

    async def _run_step(
            self,
            step_name: str,
            agent: Any,
            ctx: InvocationContext,
    ) -> AsyncGenerator[Event, None]:
        logger.info(f"[BI_WORKFLOW_STEP_START] {step_name}")
        async for event in agent.run_async(ctx):
            yield event
        logger.info(f"[BI_WORKFLOW_STEP_END] {step_name}")

    def _sql_executor_failed(self, ctx: InvocationContext) -> bool:
        state = ctx.session.state or {}
        success = state.get("sql_query_success", "")
        if success is True or str(success).lower() == "true":
            return False
        if success is False or str(success).lower() == "false":
            return True
        return bool(state.get("error")) and not bool(state.get("database_data"))

    def _int_state(self, ctx: InvocationContext, key: str) -> int:
        try:
            return int((ctx.session.state or {}).get(key) or 0)
        except Exception:
            return 0

    def _prepare_sql_plan_retry(self, ctx: InvocationContext):
        state = ctx.session.state
        state["sql_plan_retry_count"] = self._int_state(ctx, "sql_plan_retry_count") + 1
        state["sql_executor_retry_reason"] = state.get("error", "")
        state["previous_sql"] = state.get("sql", "")
        state["previous_sql_plan"] = state.get("sql_plan", "")
        state["previous_query_result"] = state.get("query_result", "")

    def _prepare_sql_executor_retry(self, ctx: InvocationContext):
        state = ctx.session.state
        state["query_result"] = ""
        state["database_data"] = ""
        state["plot_metadata"] = ""
        state["plot_data"] = ""
        state["query_summary"] = ""
        state["sql_query_success"] = ""
        state["error"] = ""

    def _mark_sql_failure_cutoff(self, ctx: InvocationContext):
        state = ctx.session.state
        reason = state.get("error") or state.get("sql_executor_retry_reason") or "SQL query failed"
        state["error"] = reason
        state["sql_query_success"] = False
        state["plot_metadata"] = ""
        state["plot_data"] = ""
        if not state.get("query_summary"):
            state["query_summary"] = (
                "查询暂未成功。请补充更明确的查询条件，例如时间范围、指标口径、"
                "统计维度或筛选对象后再试。"
            )

    def _steps_for_route(self, route: str) -> List[Tuple[str, Any]]:
        if route == ROUTE_SQL_REWRITE:
            return [
                ("SQLExecutor", self.sql_executor_agent),
                ("PlotGenerator", self.plot_agent),
            ]
        if route == ROUTE_PLOT_ONLY:
            return [("PlotGenerator", self.plot_agent)]
        return [
            ("SQLPlanGenerator", self.sql_plan_agent),
            ("SQLExecutor", self.sql_executor_agent),
            ("PlotGenerator", self.plot_agent),
        ]

    def _normalize_decision(
            self,
            raw_decision: Any,
            ctx: InvocationContext,
            previous_context: Dict[str, Any],
    ) -> Dict[str, Any]:
        parsed = self._parse_decision(raw_decision)
        route = str(parsed.get("route") or "").strip().upper()
        reason = str(parsed.get("reason") or "").strip()
        confidence = parsed.get("confidence", 0.0)

        if route not in VALID_ROUTES:
            fallback = self._rule_based_route(ctx, previous_context)
            route = fallback["route"]
            reason = reason or fallback["reason"]
            confidence = fallback["confidence"]

        has_previous_sql = bool(previous_context.get("previous_sql"))
        has_previous_data = bool(previous_context.get("previous_database_data") or previous_context.get("previous_query_result"))

        if route == ROUTE_PLOT_ONLY and not has_previous_data:
            route = ROUTE_SQL_REWRITE if has_previous_sql else ROUTE_FULL_QUERY
            reason = "没有可复用的上一轮查询数据，已切换到需要重新查询的路径"
            confidence = min(float(confidence or 0.0), 0.6)
        elif route == ROUTE_SQL_REWRITE and not has_previous_sql:
            route = ROUTE_FULL_QUERY
            reason = "没有可复用的上一轮 SQL，已切换到完整查询路径"
            confidence = min(float(confidence or 0.0), 0.6)

        try:
            confidence = float(confidence)
        except Exception:
            confidence = 0.0

        return {
            "route": route,
            "reason": reason or "Router 未提供原因，使用默认路径",
            "confidence": max(0.0, min(1.0, confidence)),
        }

    def _parse_decision(self, raw_decision: Any) -> Dict[str, Any]:
        if isinstance(raw_decision, dict):
            return raw_decision
        if raw_decision is None:
            return {}

        text = str(raw_decision).strip()
        if not text:
            return {}

        if "```" in text:
            for part in text.split("```"):
                candidate = part.strip()
                if candidate.startswith("json"):
                    candidate = candidate[4:].strip()
                parsed = self._loads_json(candidate)
                if parsed:
                    return parsed

        start = text.find("{")
        end = text.rfind("}")
        if start >= 0 and end > start:
            parsed = self._loads_json(text[start:end + 1])
            if parsed:
                return parsed

        return {}

    def _loads_json(self, text: str) -> Dict[str, Any]:
        try:
            value = json.loads(text)
            return value if isinstance(value, dict) else {}
        except Exception:
            return {}

    def _rule_based_route(
            self,
            ctx: InvocationContext,
            previous_context: Dict[str, Any],
    ) -> Dict[str, Any]:
        query = self._latest_user_text(ctx).lower()
        has_previous_sql = bool(previous_context.get("previous_sql"))
        has_previous_data = bool(previous_context.get("previous_database_data") or previous_context.get("previous_query_result"))

        if not has_previous_sql and not has_previous_data:
            return {
                "route": ROUTE_FULL_QUERY,
                "reason": "没有上一轮 SQL 或结果，按全新问题处理",
                "confidence": 0.8,
            }

        plot_keywords = [
            "图", "图表", "绘图", "可视化", "柱状", "折线", "饼图", "面积图",
            "散点", "堆叠", "横向", "颜色", "x轴", "y轴", "图例", "chart",
            "plot", "bar", "line", "pie",
        ]
        sql_modifier_keywords = [
            "时间", "日期", "筛选", "过滤", "条件", "limit", "限制", "前",
            "top", "排序", "升序", "降序", "order", "维度", "指标", "分组",
            "group", "where", "增加", "新增", "删掉", "删除", "去掉",
            "只看", "不要", "排除", "包含", "统计口径",
        ]
        generic_change_keywords = ["改成", "换成", "改为", "换为"]

        has_plot_intent = any(keyword in query for keyword in plot_keywords)
        has_sql_modifier = any(keyword in query for keyword in sql_modifier_keywords)
        has_generic_change = any(keyword in query for keyword in generic_change_keywords)

        if has_plot_intent and not has_sql_modifier and has_previous_data:
            return {
                "route": ROUTE_PLOT_ONLY,
                "reason": "用户只修改图表展示，查询数据可复用",
                "confidence": 0.75,
            }
        if (has_sql_modifier or (has_generic_change and not has_plot_intent)) and has_previous_sql:
            return {
                "route": ROUTE_SQL_REWRITE,
                "reason": "用户基于上一轮查询修改 SQL 条件或字段",
                "confidence": 0.75,
            }
        return {
            "route": ROUTE_FULL_QUERY,
            "reason": "用户输入更像新的业务查询问题",
            "confidence": 0.65,
        }

    def _latest_user_text(self, ctx: InvocationContext) -> str:
        for event in reversed(ctx.session.events or []):
            if getattr(event, "author", "") == "user" and event.content and event.content.parts:
                for part in event.content.parts:
                    text = getattr(part, "text", "")
                    if text:
                        return text
        return ""

    def _event_text(self, event: Event) -> str:
        if not event or not event.content or not event.content.parts:
            return ""
        return "".join(
            getattr(part, "text", "") or ""
            for part in event.content.parts
            if getattr(part, "text", None)
        )

    def _decision_from_state_delta(self, event: Event) -> Optional[Any]:
        actions = getattr(event, "actions", None)
        delta = getattr(actions, "state_delta", None) if actions else None
        if not delta:
            return None
        return delta.get("route_decision")


def create_bi_router_workflow_agent(
        name: str,
        db_connector: DatabaseConnector,
        neo4j_connector: Neo4jConnector,
        llm_config: Optional[Dict[str, Any]] = None,
) -> Optional[BIQueryWorkflowAgent]:
    try:
        logger.info(f"[BI_WORKFLOW_CREATE] 创建 Router + Workflow Agent: {name}")
        router_agent = create_adk_agent(
            name="BIQueryRouter",
            llm_config=llm_config,
            instruction=route_decision_prompt,
            tools=[],
            output_key="route_decision",
            planner=PlanReActPlanner(),
        )

        semantic_search_tool = SemanticSearchTool()
        sql_plan_agent = getSqlPlanAgent(llm_config=llm_config, tools=[semantic_search_tool])
        sql_executor_agent = SQLExecutorAgent(
            name="SQLExecutor",
            db_connector=db_connector,
            neo4j_connector=neo4j_connector,
            llm_config=llm_config,
        )
        plot_agent = getPlotAgent(llm_config)

        workflow_agent = BIQueryWorkflowAgent(
            name=name,
            router_agent=router_agent,
            sql_plan_agent=sql_plan_agent,
            sql_executor_agent=sql_executor_agent,
            plot_agent=plot_agent,
        )
        logger.info("[BI_WORKFLOW_CREATE_OK] Router + Workflow Agent 创建成功")
        return workflow_agent
    except Exception as exc:
        logger.error(f"[BI_WORKFLOW_CREATE_FAIL] 创建 Router Workflow 失败: {exc}")
        import traceback
        logger.error(f"[BI_WORKFLOW_TRACE] {traceback.format_exc()}")
        traceback.print_exc()
        return None
