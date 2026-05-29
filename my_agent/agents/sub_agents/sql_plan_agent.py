# -*- coding: utf-8 -*-
import ast
import json
import re
from typing import Optional, List, Any, AsyncGenerator, Dict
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
                    # logger.info(f"[SQL_PLAN_AGENT_END2] {event}")
                    yield event

            ctx.set_agent_state(self.name, end_of_agent=True)
            # logger.info(f"[SQL_PLAN_AGENT_END3] {self._create_agent_state_event(ctx)}")
            yield self._create_agent_state_event(ctx)
            return

        should_pause = False
        async with Aclosing(self._llm_flow.run_async(ctx)) as agen:
            async for event in agen:
                # logger.info(f"[SQL_PLAN_AGENT_END4] {event}")
                self.__maybe_save_output_to_state(event)
                self.__save_neo4j_content(event, ctx)
                await self.__handle_kimi_tool_protocol(event, ctx)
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
                # 累积合并：多次搜索的结果合并到 graph_info，避免覆盖，同时去重
                existing = ctx.session.state.get("graph_info", {}) if ctx and ctx.session else {}
                merged = self._merge_graph_info(existing, neo4j_content)
                event.actions.state_delta["graph_info"] = sanitize_for_state(merged)

    async def __handle_kimi_tool_protocol(self, event: Event, ctx: InvocationContext) -> bool:
        """Execute Kimi native text tool calls that ADK/LiteLLM did not parse."""
        if event.author != self.name or not event.is_final_response():
            return False

        text = self.__event_text(event)
        if "<|tool_call_argument_begin|>" not in text or "functions." not in text:
            return False

        calls = self.__extract_kimi_tool_calls(text)
        if not calls:
            return False

        handled = False
        for call in calls:
            tool = self.__find_tool(call["name"])
            if not tool or not hasattr(tool, "run_async"):
                logger.warning(f"[KIMI_TOOL_COMPAT] 未找到工具: {call['name']}")
                continue
            try:
                logger.info(f"[KIMI_TOOL_COMPAT] 手动执行工具: {call['name']} args={call['args']}")
                result = await tool.run_async(call["args"], ctx)
                handled = True
                if isinstance(result, dict):
                    data = result.get("data")
                    if data and call["name"] == "semantic_search":
                        self.__merge_graph_info(ctx, event, data)
                    event.actions.state_delta["kimi_tool_compat"] = sanitize_for_state({
                        "tool": call["name"],
                        "success": result.get("success", True),
                    })
            except Exception as e:
                logger.exception(f"[KIMI_TOOL_COMPAT] 工具执行失败: {call['name']} {e}")
                event.actions.state_delta["kimi_tool_compat_error"] = str(e)

        if handled:
            cleaned = self.__strip_kimi_tool_protocol(text)
            if cleaned:
                cleaned += "\n\n[兼容层已执行 Kimi 文本工具调用，工具结果已写入 graph_info。]"
                event.actions.state_delta[self.output_key] = sanitize_for_state(cleaned)
                if ctx and ctx.session and ctx.session.state is not None:
                    ctx.session.state[self.output_key] = sanitize_for_state(cleaned)
        return handled

    def _dedup_list(self, items: List[Dict[str, Any]], keys: List[str]) -> List[Dict[str, Any]]:
        seen = set()
        result = []
        for item in items:
            key = tuple(str(item.get(k, "")) for k in keys)
            if key not in seen:
                seen.add(key)
                result.append(item)
        return result

    def _merge_graph_info(self, existing: Dict[str, Any], neo4j_content: Dict[str, Any]) -> Dict[str, Any]:
        if isinstance(existing, dict) and isinstance(neo4j_content, dict):
            return {
                "tables": self._dedup_list(
                    (existing.get("tables", []) or []) + (neo4j_content.get("tables", []) or []),
                    ["table_name"]
                ),
                "columns": self._dedup_list(
                    (existing.get("columns", []) or []) + (neo4j_content.get("columns", []) or []),
                    ["table_name", "column_name"]
                ),
                "text_values": self._dedup_list(
                    (existing.get("text_values", []) or []) + (neo4j_content.get("text_values", []) or []),
                    ["table_name", "column_name", "value"]
                ),
                "indicators": self._dedup_list(
                    (existing.get("indicators", []) or []) + (neo4j_content.get("indicators", []) or []),
                    ["name"]
                ),
                "sql_examples": self._dedup_list(
                    (existing.get("sql_examples", []) or []) + (neo4j_content.get("sql_examples", []) or []),
                    ["question", "sql"]
                ),
            }
        return neo4j_content

    def __merge_graph_info(self, ctx: InvocationContext, event: Event, neo4j_content: Dict[str, Any]):
        existing = ctx.session.state.get("graph_info", {}) if ctx and ctx.session else {}
        merged = self._merge_graph_info(existing, neo4j_content)
        sanitized = sanitize_for_state(merged)
        event.actions.state_delta["graph_info"] = sanitized
        if ctx and ctx.session and ctx.session.state is not None:
            ctx.session.state["graph_info"] = sanitized

    def __event_text(self, event: Event) -> str:
        if not event.content or not event.content.parts:
            return ""
        return "".join(
            part.text
            for part in event.content.parts
            if getattr(part, "text", None) and not getattr(part, "thought", False)
        )

    def __find_tool(self, name: str):
        for tool in getattr(self, "tools", []) or []:
            if getattr(tool, "name", None) == name:
                return tool
        return None

    def __extract_kimi_tool_calls(self, text: str) -> List[Dict[str, Any]]:
        calls = []
        pattern = re.compile(
            r"functions\.([A-Za-z_][A-Za-z0-9_]*)\s*:\s*\d+\s*<\|tool_call_argument_begin\|>",
            re.MULTILINE,
        )
        matches = list(pattern.finditer(text))
        for idx, match in enumerate(matches):
            start = match.end()
            end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
            segment = text[start:end]
            if "<|tool_call_argument_end|>" in segment:
                segment = segment.split("<|tool_call_argument_end|>", 1)[0]
            try:
                args_text = self.__extract_first_json_object(segment)
                args = json.loads(args_text)
            except Exception:
                try:
                    args = ast.literal_eval(self.__extract_first_json_object(segment))
                except Exception as e:
                    logger.warning(f"[KIMI_TOOL_COMPAT] 参数解析失败: {match.group(1)} {e}")
                    continue
            if isinstance(args, dict):
                calls.append({"name": match.group(1), "args": args})
        return calls

    def __extract_first_json_object(self, text: str) -> str:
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

    def __strip_kimi_tool_protocol(self, text: str) -> str:
        pattern = re.compile(
            r"(?:/\*ACTION\*/\s*)?functions\.[A-Za-z_][A-Za-z0-9_]*\s*:\s*\d+\s*"
            r"<\|tool_call_argument_begin\|>.*?(?:<\|tool_call_argument_end\|>)?(?=(?:/\*[A-Z_]+\*/)|$)",
            re.DOTALL,
        )
        return pattern.sub("", text).strip()


def getSqlPlanAgent(llm_config, tools):
    llm_model = create_lite_llm_model(llm_config)
    sql_plan_agent_config = SqlPlanAgentConfig(name="SQLPlanGenerator", model=llm_model, tools=tools,
                                               instruction=generate_plan_prompt,
                                               output_key="sql_plan", planner=PlanReActPlanner())
    sql_plan_generator = SqlPlanAgent(sql_plan_agent_config)
    return sql_plan_generator
