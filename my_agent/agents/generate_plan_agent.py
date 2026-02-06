"""
查询计划生成智能体
使用 Google ADK A2A 协议
负责根据用户查询需求生成 SQL 查询计划
"""

import traceback
from typing import Any, Dict, List, Optional
import asyncio
import sys
import json
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utility import logger
from prompt.plan_generate_prompt import GENERATE_PLAN_SYSTEM_PROMPT
from schema.data_model import DatabaseConfig
from tools.sql_generate_agent_tool import EnhancedSQLGenerationAgent, ExecutePlanTool, GenerateSQLTool
from utility.utility import remove_emoji
from tools.base import (
    ADK_AVAILABLE
)
from tools.database_tool import DatabaseConnector
from tools.neo4j_tool import Neo4jConnector, SemanticSearchTool
from config.conf import setting

to_a2a = None


class GeneratePlanAgent:
    """
    查询计划生成智能体
    
    使用 Google ADK A2A 协议
    """

    def __init__(
            self,
            db_connector: DatabaseConnector,
            neo4j_connector: Neo4jConnector,
            model: str = setting.DEFAULT_MODEL,
            llm_config: Optional[Dict[str, Any]] = None,
    ):
        """
        初始化查询计划生成智能体
        
        Args:
            db_connector: 数据库连接器
            neo4j_connector: Neo4j 连接器
            model: 使用的模型名称
            llm_config: LLM 配置字典（用于第三方模型）
        """
        self.db_connector = db_connector
        self.neo4j_connector = neo4j_connector
        self.model = model
        self.llm_config = llm_config

        # 初始化 ADK Agent
        self._init_adk_agent()

    def _init_adk_agent(self):
        """初始化 ADK Agent"""
        # 如果提供了 llm_config，设置为全局配置
        if self.llm_config:
            from tools.base import set_llm_config
            set_llm_config(self.llm_config)

        # 导入工具类
        from tools.database_tool import ExecuteSQLTool
        from tools.neo4j_tool import QueryGraphTool

        # 创建工具实例

        query_graph_tool = QueryGraphTool(self.neo4j_connector)

        # 转换为工具函数列表（用于 create_adk_agent）
        tools = []
        tools.append(ExecuteSQLTool())

        # SemanticSearch 工具（通过 Neo4j）

        tools.append(SemanticSearchTool())

        # GenerateSQL 工具（通过 EnhancedSQLGenerationAgent）
        # 在服务启动时创建智能体工具实例（单例模式）

        # 包装为工具函数
        tools.append(GenerateSQLTool())
        tools.append(ExecutePlanTool())

        # 使用 create_adk_agent 函数创建智能体（支持 LiteLLM 第三方模型）
        try:
            logger.info(f"[DEBUG] 开始创建查询计划 ADK Agent，模型: {self.model}")

            # 导入 create_adk_agent 函数
            from tools.base import create_adk_agent, set_llm_config

            # 设置 LLM 配置（从 config/conf.py 获取）
            if not self.llm_config:
                # 使用默认配置
                llm_config = {
                    'model': self.model,
                    'base_url': setting.LLM_BASE_URL,
                    'api_key': setting.DEFAULT_LLM_API_KEY
                }
                set_llm_config(llm_config)
                logger.info(f"[DEBUG] 设置 LiteLLM 配置: model={self.model}, base_url={setting.LLM_BASE_URL}")
            else:
                set_llm_config(self.llm_config)

            # 创建 ADK Agent
            self._adk_agent = create_adk_agent(
                name="generate_plan_agent",
                model=self.model,
                instruction=GENERATE_PLAN_SYSTEM_PROMPT,
                tools=tools,
                tool_descriptions={tool.name: tool.description for tool in tools},
                use_lite_llm=True  # 使用 LiteLLM 支持第三方模型
            )

            if self._adk_agent:
                logger.info("[OK] 查询计划生成 ADK Agent 初始化成功")
                logger.info(f"   Agent 名称: {self._adk_agent.name}")
                logger.info(f"   模型: {self.model}")
                logger.info(f"   工具数量: {len(tools)}")
            else:
                error_msg = "查询计划生成 ADK Agent 创建失败"
                logger.info(f"[WARN] {error_msg}")
                self._adk_agent = None
                raise RuntimeError(error_msg)

        except:
            traceback.print_exc()

    async def run(self, query: str) -> str:
        """
        运行查询计划生成智能体
        
        Args:
            query: 用户查询描述
        
        Returns:
            智能体响应（包含 SQL 和结果）
        """
        if not self._adk_agent:
            error_msg = "查询计划智能体未初始化"
            logger.info(f"[ERROR] {error_msg}")
            return remove_emoji(error_msg)

        try:
            from google.adk.runners import Runner
            from google.adk.sessions import InMemorySessionService
            from google.genai import types

            print(f"[DEBUG] 开始运行查询计划智能体，查询: {query}")

            session_service = InMemorySessionService()
            runner = Runner(
                agent=self._adk_agent,
                app_name="generate_plan",
                session_service=session_service
            )

            session = await session_service.create_session(
                app_name="generate_plan",
                user_id="user"
            )

            response_text = ""
            tool_errors = []

            async for event in runner.run_async(
                    user_id="user",
                    session_id=session.id,
                    new_message=types.Content(
                        role="user",
                        parts=[types.Part(text=query)]
                    )
            ):
                # 处理工具调用错误
                if hasattr(event, 'function_response') and event.function_response:
                    func_resp = event.function_response
                    if hasattr(func_resp, 'response'):
                        # 检查工具返回的响应是否包含错误
                        import json
                        try:
                            if isinstance(func_resp.response, dict):
                                if not func_resp.response.get("success", True):
                                    error = func_resp.response.get("error", "工具执行失败")
                                    tool_errors.append(f"工具 {func_resp.name} 错误: {error}")
                                    logger.info(f"[WARN] 工具调用错误: {func_resp.name} - {error}")
                            elif isinstance(func_resp.response, str):
                                try:
                                    resp_dict = json.loads(func_resp.response)
                                    if not resp_dict.get("success", True):
                                        error = resp_dict.get("error", "工具执行失败")
                                        tool_errors.append(f"工具 {func_resp.name} 错误: {error}")
                                        logger.info(f"[WARN] 工具调用错误: {func_resp.name} - {error}")
                                except json.JSONDecodeError:
                                    pass
                        except Exception as e:
                            logger.info(f"[WARN] 解析工具响应时出错: {e}")

                # 处理内容响应
                if hasattr(event, 'content') and event.content:
                    for part in event.content.parts:
                        if hasattr(part, 'text') and part.text:
                            response_text += part.text

            # 如果工具调用出错，在响应中包含错误信息
            if tool_errors and not response_text:
                error_summary = "\n".join(tool_errors)
                logger.info(f"[ERROR] 查询计划生成失败，工具错误:\n{error_summary}")
                # 移除 emoji 避免编码错误
                error_summary = remove_emoji(error_summary)
                return f"查询计划生成失败:\n{error_summary}"

            if response_text:
                logger.info(f"[DEBUG] 查询计划智能体响应: {response_text}")
                # 移除响应文本中的 emoji 避免编码错误
                response_text = remove_emoji(response_text)
                return response_text
            else:
                error_msg = "查询计划智能体未返回响应"
                logger.info(f"[WARN] {error_msg}")
                return error_msg
        except Exception as e:
            import traceback
            error_msg = f"运行错误: {str(e)}"
            traceback.print_exc()
            logger.info(f"[ERROR] {error_msg}")
            # 确保错误消息不包含 emoji
            error_msg = remove_emoji(error_msg)
            return error_msg

    def expose_as_a2a(self, port: int = 8002) -> Any:
        """
        将智能体暴露为 A2A 服务
        
        Args:
            port: 服务端口
        
        Returns:
            A2A 服务实例
        
        Note:
            如果 A2A 不可用，此方法会抛出异常。
            请先安装: pip install "google-adk[a2a]"
        """

        if not self._adk_agent:
            raise RuntimeError("查询计划智能体未初始化")

        return to_a2a(self._adk_agent, port=port)


# ============================================================
# 调试代码 - 用于测试 GeneratePlanAgent
# ============================================================

def debug_generate_plan_agent():
    """
    调试 GeneratePlanAgent 的代码
    用于测试智能体的初始化和基本功能
    """
    import sys
    import os

    print("=" * 60)
    print("开始调试 GeneratePlanAgent")
    print("=" * 60)

    try:
        # 1. 检查 ADK 可用性
        print("\n1. 检查 ADK 可用性:")
        if not ADK_AVAILABLE:
            print("   ❌ ADK 不可用，请安装: pip install google-adk")
            return False
        print("   ✅ ADK 可用")

        # 2. 检查数据库连接器
        print("\n2. 检查数据库连接器:")
        try:
            from tools.database_tool import DatabaseConnector
            db_connector = DatabaseConnector()
            print("   ✅ DatabaseConnector 导入成功")
        except Exception as e:
            print(f"   ❌ DatabaseConnector 导入失败: {e}")
            return False

        # 3. 检查 Neo4j 连接器
        print("\n3. 检查 Neo4j 连接器:")
        try:
            from tools.neo4j_tool import Neo4jConnector
            neo4j_connector = Neo4jConnector()
            print("   ✅ Neo4jConnector 导入成功")
        except Exception as e:
            print(f"   ❌ Neo4jConnector 导入失败: {e}")
            return False

        # 4. 创建 GeneratePlanAgent 实例
        print("\n4. 创建 GeneratePlanAgent 实例:")
        try:
            agent = GeneratePlanAgent(
                db_connector=db_connector,
                neo4j_connector=neo4j_connector,
                model=setting.DEFAULT_MODEL
            )
            print(f"   ✅ GeneratePlanAgent 创建成功")
            print(f"     模型: {agent.model}")
            print(f"     ADK Agent: {'已初始化' if agent._adk_agent else '未初始化'}")
            a = asyncio.run(agent.run("销售部门的员工有多少人？"))
            print(a)
        except Exception as e:
            print(f"   ❌ GeneratePlanAgent 创建失败: {e}")
            import traceback
            traceback.print_exc()
            return False

        # 5. 测试工具配置
        print("\n5. 测试工具配置:")
        try:
            # 检查 GenerateSQLTool
            from my_agent.tools.sql_generate_agent_tool import GenerateSQLTool
            gen_sql_tool = GenerateSQLTool()
            print(f"   ✅ GenerateSQLTool 可用: {gen_sql_tool.name}")

            # 检查 ExecutePlanTool
            from my_agent.tools.sql_generate_agent_tool import ExecutePlanTool
            exec_plan_tool = ExecutePlanTool()
            print(f"   ✅ ExecutePlanTool 可用: {exec_plan_tool.name}")
        except Exception as e:
            print(f"   ❌ 工具检查失败: {e}")
            return False

        print("\n" + "=" * 60)
        print("GeneratePlanAgent 调试完成 - 所有检查通过!")
        print("=" * 60)
        return True

    except Exception as e:
        print(f"\n❌ 调试过程中发生错误: {e}")
        import traceback
        traceback.print_exc()
        return False


# 如果直接运行此文件，执行调试
if __name__ == "__main__":
    success = debug_generate_plan_agent()
    sys.exit(0 if success else 1)
