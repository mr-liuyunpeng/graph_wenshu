# -*- coding: utf-8 -*-
from typing import Optional, List, Any, AsyncGenerator
from google.adk.agents.base_agent import BaseAgentState
from google.adk.events import Event
from google.adk.planners import PlanReActPlanner
from google.adk.utils.context_utils import Aclosing
from pydantic import BaseModel
from typing_extensions import override

from prompt.plan_generate_prompt import generate_plan_prompt
from tools.base import create_adk_agent, create_lite_llm_model
from google.adk.agents import LlmAgent, InvocationContext

from utility import logger
from utility.utility import sanitize_for_state


class SqlPlanAgentConfig(BaseModel):
    """
    SQL 方案生成智能体配置数据模型
    """
    name: str = "SQLPlanGenerator"
    model: Optional[Any] = None
    tools: Optional[List[Any]] = None
    instruction: Optional[str] = None
    output_key: str = "sql_plan"
    planner: Optional[Any] = None


from google.adk.agents import Agent


class SqlPlanAgent(Agent):
    """
    SQL 方案生成智能体
    """

    def __init__(self, sql_plan_agent_config: SqlPlanAgentConfig):
        super(SqlPlanAgent, self).__init__(name=sql_plan_agent_config.name,
                                           model=sql_plan_agent_config.model,
                                           tools=sql_plan_agent_config.tools,
                                           instruction=sql_plan_agent_config.instruction,
                                           output_key=sql_plan_agent_config.output_key,
                                           planner=sql_plan_agent_config.planner)

    @override
    async def _run_async_impl(
            self, ctx: InvocationContext
    ) -> AsyncGenerator[Event, None]:
        agent_state = self._load_agent_state(ctx, BaseAgentState)
        # If there is a sub-agent to resume, run it and then end the current
        # agent.
        if agent_state is not None and (
                agent_to_transfer := self._get_subagent_to_resume(ctx)
        ):
            async with Aclosing(agent_to_transfer.run_async(ctx)) as agen:
                async for event in agen:
                    logger.info(f"[SQL_PLAN_AGENT_END2] {event}")
                    yield event

            ctx.set_agent_state(self.name, end_of_agent=True)
            # logger.info(f"[SQL_PLAN_AGENT_END3] {self._create_agent_state_event(ctx)}")
            yield self._create_agent_state_event(ctx)
            return

        should_pause = False
        async with Aclosing(self._llm_flow.run_async(ctx)) as agen:
            async for event in agen:
                logger.info(f"[SQL_PLAN_AGENT_END4] {event}")
                self.__maybe_save_output_to_state(event)
                self.__save_neo4j_content(event, ctx)
                yield event
                if ctx.should_pause_invocation(event):
                    # Do not pause immediately, wait until the long running tool call is
                    # executed.
                    should_pause = True
        if should_pause:
            return

        if ctx.is_resumable:
            events = ctx._get_events(current_invocation=True, current_branch=True)
            if events and any(ctx.should_pause_invocation(e) for e in events[-2:]):
                return
            # Only yield an end state if the last event is no longer a long running
            # tool call.
            ctx.set_agent_state(self.name, end_of_agent=True)
            event = self._create_agent_state_event(ctx)
            logger.info(f"[SQL_PLAN_AGENT_END1] {event}")
            yield self._create_agent_state_event(ctx)

    def __maybe_save_output_to_state(self, event: Event):
        """Saves the model output to state if needed."""
        # skip if the event was authored by some other agent (e.g. current agent
        # transferred to another agent)
        if event.author != self.name:
            logger.debug(
                'Skipping output save for agent %s: event authored by %s',
                self.name,
                event.author,
            )
            return
        if (
                self.output_key
                and event.is_final_response()
                and event.content
                and event.content.parts
        ):

            result = ''.join(
                part.text
                for part in event.content.parts
                if part.text and not part.thought
            )
            if self.output_schema:
                # If the result from the final chunk is just whitespace or empty,
                # it means this is an empty final chunk of a stream.
                # Do not attempt to parse it as JSON.
                if not result.strip():
                    return
                result = self.output_schema.model_validate_json(result).model_dump(
                    exclude_none=True
                )
            event.actions.state_delta[self.output_key] = sanitize_for_state(result)

    def __save_neo4j_content(self, event: Event, ctx: InvocationContext):
        if event.author != self.name:
            logger.debug(
                'Skipping output save for agent %s: event authored by %s',
                self.name,
                event.author,
            )
            return
        if event.get_function_responses():
            neo4j_content = event.get_function_responses()[0].to_json_dict().get("response", {}).get("data", "")
            if neo4j_content:
                # 累积合并：多次搜索的结果合并到 graph_info，避免覆盖
                existing = ctx.session.state.get("graph_info", {}) if ctx and ctx.session else {}
                if isinstance(existing, dict) and isinstance(neo4j_content, dict):
                    merged = {
                        "tables": (existing.get("tables", []) or []) + (neo4j_content.get("tables", []) or []),
                        "columns": (existing.get("columns", []) or []) + (neo4j_content.get("columns", []) or []),
                        "text_values": (existing.get("text_values", []) or []) + (neo4j_content.get("text_values", []) or []),
                    }
                    event.actions.state_delta["graph_info"] = sanitize_for_state(merged)
                else:
                    event.actions.state_delta["graph_info"] = sanitize_for_state(neo4j_content)


def getSqlPlanAgent(llm_config, tools):
    llm_model = create_lite_llm_model(llm_config)
    sql_plan_agent_config = SqlPlanAgentConfig(name="SQLPlanGenerator", model=llm_model, tools=tools,
                                               instruction=generate_plan_prompt,
                                               output_key="sql_plan", planner=PlanReActPlanner())
    sql_plan_generator = SqlPlanAgent(sql_plan_agent_config)
    return sql_plan_generator
