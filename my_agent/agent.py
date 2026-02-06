import asyncio
from google.adk.runners import Runner
from google.adk.agents import LlmAgent
from google.adk.models.lite_llm import LiteLlm

# --- 使用托管在 vLLM 端点上的模型的智能体示例 ---

# 由你的 vLLM 部署提供的端点 URL
from google.adk.sessions import InMemorySessionService

from my_agent.tools.database_tool import GetDatabaseSchemasTool

api_base_url = "https://dashscope.aliyuncs.com/compatible-mode/v1"

# 你的 vLLM 端点配置识别的模型名称
model_name_at_endpoint = "hosted_vllm/qwen3-32b"  # vllm_test.py 的示例

# 认证 (示例：为 Cloud Run 部署使用 gcloud 身份令牌)
# 根据你的端点的安全性调整这一点
print("正在获取 gcloud 身份令牌...")
schema_agent = LlmAgent(
    model=LiteLlm(
        model=model_name_at_endpoint,
        api_base=api_base_url,
        enable_thinking=False,
        # 或者，如果端点使用 API 密钥：
        api_key="sk-67ae92ff301b4047a787554f6f443fad",

    ),
    name="test_agent",
    description="这是一个协调助手，主要根据用户的要求调用不同工具",
    instruction="""
    你是一个调度工具的助手，需要根据用户要求选择工具，你有一个工具get_database_schemas，主要用户来获取用户数据库的schema，
    """,
    tools=[GetDatabaseSchemasTool()]
)

session_service = InMemorySessionService()

APP_NAME = "weather_tutorial_app"
USER_ID = "user_1"
SESSION_ID = "session_001"  # 为简单起见使用固定 ID


async def init_session(app_name: str, user_id: str, session_id: str) -> InMemorySessionService:
    session = await session_service.create_session(
        app_name=app_name,
        user_id=user_id,
        session_id=session_id
    )
    print(f"会话已创建：App='{app_name}'，User='{user_id}'，Session='{session_id}'")
    return session


# @title 定义智能体交互函数

from google.genai import types  # 用于创建消息 Content/Parts


async def call_agent_async(query: str, runner, user_id, session_id):
    """向智能体发送查询并打印最终响应。"""
    print(f"\n>>> 用户查询：{query}")

    # 以 ADK 格式准备用户的消息
    content = types.Content(role='user', parts=[types.Part(text=query)])

    final_response_text = "智能体没有产生最终响应。"  # 默认值

    # 关键概念：run_async 执行智能体逻辑并产生事件。
    # 我们遍历事件以找到最终答案。
    async for event in runner.run_async(user_id=user_id, session_id=session_id, new_message=content):
        # 你可以取消注释下面的行以查看执行期间的*所有*事件
        print(f"  [事件] 作者：{event.author}，类型：{type(event).__name__}，最终：{event.is_final_response()}，内容：{event.content}")

        # 关键概念：is_final_response() 标记轮次的结束消息。
        if event.is_final_response():
            if event.content and event.content.parts:
                # 假设第一部分中的文本响应
                final_response_text = event.content.parts[0].text
            elif event.actions and event.actions.escalate:  # 处理潜在错误/升级
                final_response_text = f"智能体升级：{event.error_message or '无特定消息。'}"
            # 如果需要，在这里添加更多检查（例如，特定错误代码）
            break  # 找到最终响应后停止处理事件

    print(f"<<< 智能体响应：{final_response_text}")


# @title 运行初始对话

# 我们需要一个 async 函数来 await 我们的交互辅助函数
async def run_conversation():
    await call_agent_async("获取数据库的schema",
                           runner=runner,
                           user_id=USER_ID,
                           session_id=SESSION_ID)


if __name__ == '__main__':
    session = asyncio.run(init_session(APP_NAME, USER_ID, SESSION_ID))
    runner = Runner(
        agent=schema_agent,  # 我们要运行的智能体
        app_name=APP_NAME,  # 将运行与我们的应用关联
        session_service=session_service  # 使用我们的会话管理器
    )
    print(f"已为智能体 '{runner.agent.name}' 创建 Runner。")
    asyncio.run(run_conversation())
