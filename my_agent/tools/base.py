"""
Google ADK 工具基类
集成真正的 Google ADK (Agent Development Kit)

支持:
- Google Gemini 模型 (需要 GOOGLE_API_KEY)
- 第三方模型如通义千问 (通过 LiteLLM)

"""

import os, sys
import asyncio
from typing import Any, Dict, List, Optional, Callable, Union
from dataclasses import dataclass, field

from pydantic import Field

from utility import logger
from config.conf import setting
from google.adk.agents import LlmAgent as ADKLlmAgent
from google.adk.models import LiteLlm
from google.adk.planners import PlanReActPlanner, BasePlanner

LITE_LLM_AVAILABLE = setting.LITE_LLM_AVAILABLE


def create_lite_llm_model(config: dict):
    """
    创建 LiteLLM 模型实例（用于第三方模型如通义千问）
    
    按 config 内容缓存实例，避免 api_key 变更后仍使用旧实例
    
    Returns:
        LiteLlm 实例，如果配置不完整则返回 None
    """
    import hashlib
    model = config.get('model') or ''
    base_url = config.get('base_url') or ''
    api_key = config.get('api_key') or ''
    cache_key = hashlib.md5(f"{model}|{base_url}|{api_key}".encode()).hexdigest()

    # 按 config 内容缓存
    if not hasattr(create_lite_llm_model, '_cache'):
        create_lite_llm_model._cache = {}
    if cache_key in create_lite_llm_model._cache:
        return create_lite_llm_model._cache[cache_key]

    # 确保底层 litellm 库能找到 api_key
    if api_key:
        os.environ["OPENAI_API_KEY"] = api_key

    try:
        # 对于 DashScope (通义千问)，需要特殊处理模型名
        # LiteLLM 格式: openai/<model_name> 或 provider/<model_name>
        is_dashscope = 'openai' not in base_url

        if is_dashscope:
            # 通义千问通过 OpenAI 兼容接口
            lite_model = f"openai/{model}"
        else:
            lite_model = model

        # 构建 LiteLlm 参数
        # 根据 Google ADK 官方文档，LiteLlm 构造函数支持：
        # - model: 模型名称
        # - api_base: API 基础 URL
        # - api_key: API 密钥
        # - enable_thinking: 是否启用思考模式（DashScope 需要设为 False）
        llm_params = {
            "model": lite_model
        }

        # 添加 api_base
        if base_url:
            llm_params["api_base"] = base_url

        # 添加 api_key
        if api_key:
            llm_params["api_key"] = api_key

        # 对于 DashScope，直接传递 enable_thinking=False
        # 这是 Google ADK LiteLlm 支持的直接参数
        if is_dashscope:
            drop_params = setting.EXTRA_BODY
            llm_params["extra_body"] = {"thinking": {"type": "disabled"}}
            # llm_params["enable_thinking"] = False
            print(f"   ✅ DashScope 配置: enable_thinking=False")
        print(f"   ✅ LiteLLM 配置: {llm_params}")
        # 创建并缓存单例 LiteLlm 实例到函数属性
        # 根据官方示例，LiteLlm 会直接使用这些参数
        instance = LiteLlm(**llm_params)
        create_lite_llm_model._cache[cache_key] = instance
        return instance
    except Exception as e:
        print(f"⚠️ 创建 LiteLLM 模型失败: {e}")
        import traceback
        traceback.print_exc()
        # 根据用户要求，遇到大模型报错时抛出异常
        raise RuntimeError(f"创建 LiteLLM 模型失败: {str(e)}") from e


# ============================================================
# 工具参数和结果 (兼容层)
# ============================================================

@dataclass
class ToolParameter:
    """工具参数定义"""
    name: str
    type: str
    description: str
    required: bool = False
    default: Any = None


from abc import ABC


@dataclass
class ToolResult(ABC):
    """工具执行结果"""
    success: bool
    data: Optional[Dict[str, Any]] = None
    error: Optional[str] = None

    def __post_init__(self):
        if self.data is None:
            self.data = {}


# ============================================================
# Tool 基类 (兼容层 + ADK 集成)
# ============================================================

class Tool:
    """
    工具基类
    
    提供与 Google ADK 的兼容层，允许现有代码无缝迁移
    """
    name: str = "base_tool"
    description: str = "Base tool"
    parameters: List[ToolParameter] = []

    def __init__(self):
        pass

    async def execute(self, **kwargs) -> ToolResult:
        """执行工具，子类需要重写此方法"""
        raise NotImplementedError("Subclass must implement execute method")

    def execute_sync(self, **kwargs) -> ToolResult:
        """同步执行工具"""
        try:
            loop = asyncio.get_event_loop()
            if loop.is_running():
                # 如果已经在异步环境中
                import concurrent.futures
                with concurrent.futures.ThreadPoolExecutor() as pool:
                    future = pool.submit(asyncio.run, self.execute(**kwargs))
                    return future.result()
            else:
                return loop.run_until_complete(self.execute(**kwargs))
        except RuntimeError:
            return asyncio.run(self.execute(**kwargs))

    def to_adk_function_tool(self) -> Optional["FunctionTool"]:
        """
        将此工具转换为 ADK FunctionTool
        
        根据 Google ADK 文档，FunctionTool 可以直接包装函数。
        函数应该接受 ToolContext 作为第一个参数（如果需要在工具中访问上下文）。
        
        Returns:
            FunctionTool 对象，如果 ADK 不可用则返回 None
        """
        if not ADK_AVAILABLE:
            return None

        # 创建同步包装函数
        # 根据 ADK 文档，工具函数可以接受 ToolContext 作为第一个参数
        # 但为了兼容现有代码，我们使用 **kwargs 方式
        def sync_wrapper(**kwargs):
            # 如果第一个参数是 ToolContext，提取实际参数
            # 否则直接使用 kwargs
            result = self.execute_sync(**kwargs)
            if result.success:
                return result.data
            else:
                return {"error": result.error}

        # 设置函数名称和文档（ADK 需要）
        sync_wrapper.__name__ = self.name
        sync_wrapper.__doc__ = self.description

        # FunctionTool 直接包装函数（根据 Google ADK 文档）
        return FunctionTool(sync_wrapper)


# ============================================================
# Agent 基类 (兼容层 + ADK 集成)
# ============================================================

class Agent:
    """
    Agent 基类
    
    提供与 Google ADK Agent 的兼容层
    """

    def __init__(self, name: str = "agent", **kwargs):
        self.name = name
        self.kwargs = kwargs
        self._adk_agent = None

    async def run(self, message: str) -> str:
        """
        运行 Agent
        
        根据 Google ADK 文档，应该使用 Runner 来执行 Agent，
        而不是直接调用 Agent 的 run_async 方法。
        """
        if ADK_AVAILABLE and self._adk_agent:
            # 根据 Google ADK 文档，应该使用 Runner 来执行
            try:
                from google.adk.runners import Runner
                from google.adk.sessions import InMemorySessionService
                from google.genai import types

                session_service = InMemorySessionService()
                runner = Runner(
                    agent=self._adk_agent,
                    app_name=self.name,
                    session_service=session_service
                )

                # 创建会话
                session = await session_service.create_session(
                    app_name=self.name,
                    user_id="default_user"
                )

                # 运行并收集响应
                response_text = ""
                async for event in runner.run_async(
                        user_id="default_user",
                        session_id=session.id,
                        new_message=types.Content(
                            role="user",
                            parts=[types.Part(text=message)]
                        )
                ):
                    # 根据 ADK 文档，事件可能包含 content 属性
                    if hasattr(event, 'content') and event.content:
                        for part in event.content.parts:
                            if hasattr(part, 'text') and part.text:
                                response_text += part.text

                return response_text if response_text else f"[{self.name}] 处理完成"
            except Exception as e:
                print(f"⚠️ ADK 运行错误: {e}")
                return f"[{self.name}] ADK 错误: {str(e)}"
        else:
            # 回退到简单实现
            return f"[{self.name}] 收到消息: {message}"

    def run_sync(self, message: str) -> str:
        """同步运行 Agent"""
        try:
            loop = asyncio.get_event_loop()
            if loop.is_running():
                import concurrent.futures
                with concurrent.futures.ThreadPoolExecutor() as pool:
                    future = pool.submit(asyncio.run, self.run(message))
                    return future.result()
            else:
                return loop.run_until_complete(self.run(message))
        except RuntimeError:
            return asyncio.run(self.run(message))


class LlmAgent(Agent):
    """
    LLM Agent 基类
    
    集成 Google ADK 的 LlmAgent
    """

    def __init__(
            self,
            name: str = "llm_agent",
            model: str = None,
            system_instruction: str = "",
            tools: List[Tool] = None,
            **kwargs
    ):
        super().__init__(name, **kwargs)
        self.model = model or DEFAULT_MODEL
        self.system_instruction = system_instruction
        self.tools = tools or []

        # 初始化 ADK LlmAgent
        # 根据 Google ADK 文档，支持两种模式：
        # 1. AI Studio 模式（使用 GOOGLE_API_KEY）
        # 2. Vertex AI 模式（使用 GOOGLE_GENAI_USE_VERTEXAI=TRUE）
        if ADK_AVAILABLE and (GOOGLE_API_KEY or GOOGLE_GENAI_USE_VERTEXAI == "TRUE"):
            try:
                # 转换工具为 ADK 格式
                adk_tools = []
                for tool in self.tools:
                    if hasattr(tool, 'to_adk_function_tool'):
                        adk_tool = tool.to_adk_function_tool()
                        if adk_tool:
                            adk_tools.append(adk_tool)

                # 根据 Google ADK 文档，LlmAgent 构造函数参数：
                # - name: Agent 名称
                # - model: 模型名称（如 "gemini-2.0-flash"）
                # - instruction: 系统指令
                # - tools: 工具列表（可选）
                self._adk_agent = ADKLlmAgent(
                    name=name,
                    model=self.model,
                    instruction=self.system_instruction,
                    tools=adk_tools if adk_tools else None
                )
                print(f"✅ ADK LlmAgent '{name}' 初始化成功 (模型: {self.model})")
            except Exception as e:
                print(f"⚠️ ADK LlmAgent 初始化失败: {e}")
                import traceback
                traceback.print_exc()
                self._adk_agent = None
        else:
            if not ADK_AVAILABLE:
                print(f"⚠️ Agent '{name}': ADK 不可用，使用本地模式")
            elif not GOOGLE_API_KEY and GOOGLE_GENAI_USE_VERTEXAI != "TRUE":
                print(f"⚠️ Agent '{name}': 未配置 GOOGLE_API_KEY 或 Vertex AI，使用本地模式")

    async def run(self, message: str) -> str:
        """
        运行 LLM Agent
        
        如果 ADK 可用，使用 Google Gemini 模型
        否则回退到简单响应
        """
        if ADK_AVAILABLE and self._adk_agent and GOOGLE_API_KEY:
            try:
                # 使用 ADK 的 Runner 来执行
                from google.adk.runners import Runner
                from google.adk.sessions import InMemorySessionService

                session_service = InMemorySessionService()
                runner = Runner(
                    agent=self._adk_agent,
                    app_name=self.name,
                    session_service=session_service
                )

                # 创建会话并运行
                session = await session_service.create_session(
                    app_name=self.name,
                    user_id="user"
                )

                response_text = ""
                async for event in runner.run_async(
                        user_id="user",
                        session_id=session.id,
                        new_message=types.Content(
                            role="user",
                            parts=[types.Part(text=message)]
                        )
                ):
                    if hasattr(event, 'content') and event.content:
                        for part in event.content.parts:
                            if hasattr(part, 'text') and part.text:
                                response_text += part.text

                return response_text if response_text else f"[{self.name}] 处理完成"

            except Exception as e:
                print(f"⚠️ ADK 运行错误: {e}")
                return f"[{self.name}] ADK 错误: {str(e)}"
        else:
            return f"[{self.name}] 收到消息: {message}"


class SequentialAgent(Agent):
    """
    顺序执行 Agent
    
    按顺序执行多个子 Agent
    """

    def __init__(
            self,
            name: str = "sequential_agent",
            sub_agents: List[Agent] = None,
            **kwargs
    ):
        super().__init__(name, **kwargs)
        self.sub_agents = sub_agents or []

        # 初始化 ADK SequentialAgent
        if ADK_AVAILABLE and GOOGLE_API_KEY:
            try:
                adk_sub_agents = []
                for agent in self.sub_agents:
                    if hasattr(agent, '_adk_agent') and agent._adk_agent:
                        adk_sub_agents.append(agent._adk_agent)

                if adk_sub_agents:
                    self._adk_agent = ADKSequentialAgent(
                        name=name,
                        sub_agents=adk_sub_agents
                    )
                    print(f"✅ ADK SequentialAgent '{name}' 初始化成功")
            except Exception as e:
                print(f"⚠️ ADK SequentialAgent 初始化失败: {e}")

    async def run(self, message: str) -> str:
        """顺序运行所有子 Agent"""
        if ADK_AVAILABLE and self._adk_agent:
            return await super().run(message)

        # 回退：顺序执行子 Agent
        result = message
        for agent in self.sub_agents:
            result = await agent.run(result)
        return result


# ============================================================
# ADK Agent 运行器
# ============================================================

class ADKAgentRunner:
    """
    ADK Agent 运行器
    
    封装 ADK 的 Runner 和 Session 管理，提供简单的调用接口
    
    使用示例:
    ```python
    runner = ADKAgentRunner(agent)
    response = await runner.run("你好，请帮我分析数据库结构")
    print(response)
    ```
    """

    def __init__(self, agent: "Agent", app_name: str = None):
        """
        初始化运行器
        
        Args:
            agent: Agent 实例（LlmAgent 或其子类）
            app_name: 应用名称
        """
        self.agent = agent
        self.app_name = app_name or agent.name
        self._runner = None
        self._session_service = None
        self._session = None

        if ADK_AVAILABLE and GOOGLE_API_KEY:
            self._init_adk_runner()

    def _init_adk_runner(self):
        """初始化 ADK Runner"""
        try:
            from google.adk.runners import Runner
            from google.adk.sessions import InMemorySessionService

            # 获取 ADK Agent
            adk_agent = None
            if hasattr(self.agent, '_adk_agent') and self.agent._adk_agent:
                adk_agent = self.agent._adk_agent

            if adk_agent:
                self._session_service = InMemorySessionService()
                self._runner = Runner(
                    agent=adk_agent,
                    app_name=self.app_name,
                    session_service=self._session_service
                )
                print(f"✅ ADK Runner 初始化成功: {self.app_name}")
            else:
                print(f"⚠️ Agent '{self.agent.name}' 没有有效的 ADK Agent")
        except Exception as e:
            print(f"⚠️ ADK Runner 初始化失败: {e}")

    async def create_session(self, user_id: str = "default_user") -> Optional[str]:
        """
        创建会话
        
        Args:
            user_id: 用户ID
        
        Returns:
            会话ID
        """
        if not self._session_service:
            return None

        try:
            self._session = await self._session_service.create_session(
                app_name=self.app_name,
                user_id=user_id
            )
            return self._session.id
        except Exception as e:
            print(f"⚠️ 创建会话失败: {e}")
            return None

    async def run(self, message: str, user_id: str = "default_user") -> str:
        """
        运行 Agent 并获取响应
        
        Args:
            message: 用户消息
            user_id: 用户ID
        
        Returns:
            Agent 响应文本
        """
        if not ADK_AVAILABLE or not GOOGLE_API_KEY:
            # 回退到本地模式
            return await self.agent.run(message)

        if not self._runner:
            return await self.agent.run(message)

        try:
            # 确保有会话
            if not self._session:
                await self.create_session(user_id)

            if not self._session:
                return f"[{self.agent.name}] 会话创建失败"

            # 构建消息
            from google.genai import types
            content = types.Content(
                role="user",
                parts=[types.Part(text=message)]
            )

            # 运行并收集响应
            response_text = ""
            async for event in self._runner.run_async(
                    user_id=user_id,
                    session_id=self._session.id,
                    new_message=content
            ):
                # 处理不同类型的事件
                if hasattr(event, 'content') and event.content:
                    for part in event.content.parts:
                        if hasattr(part, 'text') and part.text:
                            response_text += part.text

                # 处理工具调用结果
                if hasattr(event, 'tool_calls'):
                    for tool_call in event.tool_calls:
                        print(f"🔧 工具调用: {tool_call.name}")

                # 处理函数响应
                if hasattr(event, 'function_response'):
                    print(f"📤 函数响应: {event.function_response}")

            return response_text if response_text else f"[{self.agent.name}] 处理完成（无文本响应）"

        except Exception as e:
            print(f"⚠️ ADK 运行错误: {e}")
            import traceback
            traceback.print_exc()
            return f"[{self.agent.name}] 错误: {str(e)}"

    def run_sync(self, message: str, user_id: str = "default_user") -> str:
        """同步运行 Agent"""
        try:
            loop = asyncio.get_event_loop()
            if loop.is_running():
                import concurrent.futures
                with concurrent.futures.ThreadPoolExecutor() as pool:
                    future = pool.submit(asyncio.run, self.run(message, user_id))
                    return future.result()
            else:
                return loop.run_until_complete(self.run(message, user_id))
        except RuntimeError:
            return asyncio.run(self.run(message, user_id))


# ============================================================
# 辅助函数
# ============================================================

def create_function_tool(
        name: str,
        description: str,
        func: Callable,
        parameters: Dict[str, Dict] = None
) -> Optional["FunctionTool"]:
    """
    创建 ADK FunctionTool
    
    Args:
        name: 工具名称
        description: 工具描述
        func: 要执行的函数 (签名: func(**kwargs) -> dict)
        parameters: 参数 schema (可选)
    
    Returns:
        FunctionTool 对象
    
    使用示例:
    ```python
    def my_search(query: str) -> dict:
        '''搜索数据库'''
        return {"results": ["result1", "result2"]}
    
    tool = create_function_tool(
        name="search",
        description="搜索数据库",
        func=my_search
    )
    ```
    """

    # 设置函数名称和文档（ADK 使用这些信息）
    func.__name__ = name
    func.__doc__ = description

    # FunctionTool 直接包装函数
    return FunctionTool(func)


def create_adk_agent(
        name: str,
        llm_config=None,
        instruction: str = "",
        tools: List[Any] = [],
        output_key: str = "",
        planner: BasePlanner = None,
        *args, **kwargs
) -> Optional["ADKLlmAgent"]:
    """
    创建 ADK LlmAgent（支持 Google 模型和第三方模型如通义千问）
    
    Args:
        name: Agent 名称
        llm_config: 模型配置
        instruction: 系统指令/提示词
        tools: 工具函数列表
        output_key: LLM 响应中主要文本内容的键（默认为 "response"）,
        planner: 计划器
        *args:
        **kwargs:
    Returns:
        ADKLlmAgent 实例
    
    使用示例:
    ```python
    def search_database(query: str) -> dict:
        '''搜索数据库'''
        return {"results": [...]}
    
    agent = create_adk_agent(
        name="db_agent",
        instruction="你是数据库助手",
        tools=[search_database]
    )
    ```
    """
    # 确定使用哪个模型
    if llm_config is None:
        llm_config = {}
    llm_model = None
    # 优先尝试使用 LiteLLM（第三方模型如通义千问）
    if LITE_LLM_AVAILABLE:
        llm_model = create_lite_llm_model(llm_config)
    try:

        # 创建 LlmAgent
        # 根据 ADK 文档，LlmAgent 构造函数参数：
        # - name: Agent 名称
        # - model: 模型名称或模型实例
        # - instruction: 系统指令
        # - tools: 工具列表（可选）
        # 确保 tools 是一个列表
        tools_list = tools if tools is not None else []

        if LITE_LLM_AVAILABLE and llm_model:
            # 使用 LiteLLM 模型实例
            agent = ADKLlmAgent(
                name=name,
                model=llm_model,  # 传递模型实例
                instruction=instruction,
                tools=tools_list,
                output_key=output_key,
                planner=planner,
                *args, **kwargs
            )
        else:
            # 使用 Google Gemini 模型名称
            agent = ADKLlmAgent(
                name=name,
                model=llm_config.get("model", setting.DEFAULT_MODEL),  # 传递模型名称
                instruction=instruction,
                tools=tools_list
            )
        print(f"✅ ADK Agent '{name}' 创建成功")
        return agent

    except Exception as e:
        print(f"⚠️ 创建 ADK Agent '{name}' 失败: {e}")
        import traceback
        traceback.print_exc()
        return None


async def run_adk_agent(
        agent: "ADKLlmAgent",
        message: str,
        user_id: str = "default_user"
) -> str:
    """
    运行 ADK Agent 并获取响应
    
    Args:
        agent: ADK Agent 实例
        message: 用户消息
        user_id: 用户ID
    
    Returns:
        Agent 响应文本
    
    使用示例:
    ```python
    agent = create_adk_agent("my_agent", instruction="你是助手")
    response = await run_adk_agent(agent, "你好")
    print(response)
    ```
    """

    if not agent:
        return "Agent 为空"

    try:
        from google.adk.runners import Runner
        from google.adk.sessions import InMemorySessionService
        from google.genai import types

        # 根据 Google ADK 文档创建 Session 和 Runner
        # Runner 负责执行 Agent，SessionService 管理会话状态
        session_service = InMemorySessionService()
        runner = Runner(
            agent=agent,
            app_name=agent.name,
            session_service=session_service
        )

        # 创建会话（根据 ADK 文档，会话用于管理对话历史）
        session = await session_service.create_session(
            app_name=agent.name,
            user_id=user_id
        )

        # 运行 Agent（根据 ADK 文档，run_async 返回事件流）
        response_text = ""
        async for event in runner.run_async(
                user_id=user_id,
                session_id=session.id,
                new_message=types.Content(
                    role="user",
                    parts=[types.Part(text=message)]
                )
        ):
            # 根据 ADK 文档，事件可能包含不同类型的内容
            # 处理文本内容
            if hasattr(event, 'content') and event.content:
                for part in event.content.parts:
                    if hasattr(part, 'text') and part.text:
                        response_text += part.text

            # 处理工具调用事件（可选，用于调试）
            if hasattr(event, 'tool_calls'):
                for tool_call in event.tool_calls:
                    print(f"🔧 工具调用: {tool_call.name}")

        return response_text if response_text else "处理完成"

    except Exception as e:
        import traceback
        traceback.print_exc()
        # 根据用户要求，遇到大模型报错时抛出异常
        raise RuntimeError(f"LLM API 错误: {str(e)}") from e


def run_adk_agent_sync(
        agent: "ADKLlmAgent",
        message: str,
        user_id: str = "default_user"
) -> str:
    """
    同步运行 ADK Agent
    
    使用示例:
    ```python
    agent = create_adk_agent("my_agent", instruction="你是助手")
    response = run_adk_agent_sync(agent, "你好")
    print(response)
    ```
    """
    try:
        loop = asyncio.get_event_loop()
        if loop.is_running():
            import concurrent.futures
            with concurrent.futures.ThreadPoolExecutor() as pool:
                future = pool.submit(asyncio.run, run_adk_agent(agent, message, user_id))
                return future.result()
        else:
            return loop.run_until_complete(run_adk_agent(agent, message, user_id))
    except RuntimeError:
        return asyncio.run(run_adk_agent(agent, message, user_id))


# ============================================================
# 导出
# ============================================================

__all__ = [
    # 基类
    'Tool',
    'ToolParameter',
    'ToolResult',
    'Agent',
    'LlmAgent',
    'SequentialAgent',
    # ADK 运行器
    'ADKAgentRunner',
    # 辅助函数
    'create_function_tool',
    'create_adk_agent',
    'run_adk_agent',
    'run_adk_agent_sync',
    'create_lite_llm_model',
]

# ============================================================
# 使用示例
# ============================================================
"""
## 快速开始

### 1. 检查 ADK 状态
```python
from tools.base import get_adk_status

status = get_adk_status()
print(f"ADK 就绪: {status['ready']}")
```

### 2. 创建简单 Agent
```python
from tools.base import create_adk_agent, run_adk_agent_sync

# 创建 Agent
agent = create_adk_agent(
    name="my_agent",
    instruction="你是一个友好的助手"
)

# 运行
if agent:
    response = run_adk_agent_sync(agent, "你好")
    print(response)
```

### 3. 创建带工具的 Agent
```python
from tools.base import create_adk_agent, run_adk_agent_sync

# 定义工具函数
def search_database(query: str) -> dict:
    '''在数据库中搜索'''
    return {"results": [f"找到: {query}"]}

def get_table_info(table_name: str) -> dict:
    '''获取表信息'''
    return {"table": table_name, "columns": ["id", "name"]}

# 创建 Agent
agent = create_adk_agent(
    name="db_agent",
    instruction="你是数据库助手，可以搜索数据库和获取表信息",
    tools=[search_database, get_table_info]
)

# 运行
if agent:
    response = run_adk_agent_sync(agent, "帮我查一下用户表的结构")
    print(response)
```

### 4. 使用 ADKAgentRunner
```python
from tools.base import LlmAgent, ADKAgentRunner

# 创建 LlmAgent
agent = LlmAgent(
    name="chat_agent",
    model="gemini-2.0-flash",
    system_instruction="你是智能助手"
)

# 使用 Runner
runner = ADKAgentRunner(agent)
response = runner.run_sync("你好")
print(response)
```

### 5. 异步使用
```python
import asyncio
from tools.base import create_adk_agent, run_adk_agent

async def main():
    agent = create_adk_agent("async_agent", instruction="你是助手")
    if agent:
        response = await run_adk_agent(agent, "异步调用测试")
        print(response)

asyncio.run(main())
```
"""
