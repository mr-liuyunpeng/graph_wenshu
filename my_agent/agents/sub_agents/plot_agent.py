# -*- coding: utf-8 -*-
"""
@version: 1.0
@author: liuyunpeng
@Mail: liuyunpeng@richinfo.cn
@Software:PyCharm
@file: plot_agent.py
@time:2026/2/25 9:58
"""
from typing import Optional, List, Any, AsyncGenerator, Literal

from google.adk.agents import Agent
from google.adk.agents import InvocationContext
from google.adk.agents.base_agent import BaseAgentState
from google.adk.events import Event
from google.adk.utils.context_utils import Aclosing
from pydantic import BaseModel, Field
from typing_extensions import override

from prompt.plot_metadata_prompt import plot_metadata_prompt
from tools.base import create_lite_llm_model
from tools.plot_data_transform_tool import _transform_data
from utility import logger
from utility.utility import sanitize_for_state


class PlotMetadataSchema(BaseModel):
    """图表元数据输出 Schema"""
    chart_type: Literal["柱状图", "折线图", "饼图", "簇状柱状图", "表格"] = Field(
        ..., description="图表类型"
    )
    x_axis: Optional[str] = Field(None, description="x 轴维度字段")
    y_axis: Optional[str] = Field(None, description="y 轴指标字段")
    group_axis: Optional[str] = Field(
        None, description="分组维度字段（仅簇状柱状图必填）"
    )


class AgentConfig(BaseModel):
    """
    SQL 方案生成智能体配置数据模型
    """
    name: str = "PlotGenerator"
    model: Optional[Any] = None
    tools: List[Any] = []
    instruction: Optional[str] = None
    output_key: str = "sql_plan"
    planner: Optional[Any] = None
    output_schema: Optional[type[BaseModel]] = None


class PlotAgent(Agent):
    """
    SQL 方案生成智能体
    """

    def __init__(self, sql_plan_agent_config: AgentConfig):
        super(PlotAgent, self).__init__(name=sql_plan_agent_config.name,
                                        model=sql_plan_agent_config.model,
                                        tools=sql_plan_agent_config.tools,
                                        instruction=sql_plan_agent_config.instruction,
                                        output_key=sql_plan_agent_config.output_key,
                                        planner=sql_plan_agent_config.planner,
                                        output_schema=sql_plan_agent_config.output_schema
                                        )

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
                    # logger.info(f"[SQL_PLAN_AGENT_END2] {event}")
                    yield event

            ctx.set_agent_state(self.name, end_of_agent=True)
            # logger.info(f"[SQL_PLAN_AGENT_END3] {self._create_agent_state_event(ctx)}")
            yield self._create_agent_state_event(ctx)
            return

        should_pause = False
        async with Aclosing(self._llm_flow.run_async(ctx)) as agen:
            async for event in agen:
                # logger.info(f"[plot content] {event}")
                self.__maybe_save_output_to_state(event)
                self.__save_plot_data_content(event, ctx)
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

    def __save_plot_data_content(self, event, ctx: InvocationContext):
        import json
        plot_metadata = ctx.session.state.get("plot_metadata")
        if not plot_metadata:
            return
        # 统一转换为 JSON 字符串后传入
        if isinstance(plot_metadata, dict):
            plot_metadata_str = json.dumps(plot_metadata, ensure_ascii=False)
        elif isinstance(plot_metadata, str):
            plot_metadata_str = plot_metadata
        else:
            logger.warning(f"[PLOT_DATA] plot_metadata 类型异常: {type(plot_metadata)}")
            return
        plot_data = _transform_data(
            database_data=ctx.session.state.get("database_data"),
            plot_metadata=plot_metadata_str
        )
        event.actions.state_delta["plot_data"] = sanitize_for_state(plot_data)


def getPlotAgent(llm_config):
    llm_model = create_lite_llm_model(llm_config)
    agent_config = AgentConfig(
        name="PlotGenerator",
        model=llm_model,
        instruction=plot_metadata_prompt,
        output_key="plot_metadata",
        output_schema=PlotMetadataSchema,
    )
    return PlotAgent(agent_config)
