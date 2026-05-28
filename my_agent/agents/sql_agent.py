"""
查询计划生成智能体
使用 Google ADK LoopAgent 协议
负责根据用户查询需求生成 SQL 查询计划并执行
"""

import asyncio
import json
import os
import sys
import traceback
from typing import Any, Dict, Optional
from google.adk.agents import SequentialAgent
from google.adk.agents.run_config import StreamingMode
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from agents.sub_agents.plot_agent import getPlotAgent
from google.adk.a2a.utils.agent_to_a2a import to_a2a
from agents.router_workflow_agent import create_bi_router_workflow_agent
from agents.sub_agents.sql_plan_agent import getSqlPlanAgent
from agents.sub_agents.sql_excute_agent import SQLExecutorAgent
from utility import logger
from prompt.plan_generate_prompt import generate_plan_prompt
from utility.utility import remove_emoji
from tools.base import create_adk_agent
from tools.database_tool import DatabaseConnector
from tools.neo4j_tool import Neo4jConnector, SemanticSearchTool
from config.conf import setting
from google.adk.agents import LoopAgent, SequentialAgent, RunConfig


class SQLGenerateSearchAgent:
    """
    SQL 查询生成和执行智能体
    
    使用 Google ADK LoopAgent 协议，包含两个阶段：
    1. SQL 方案生成阶段
    2. SQL 执行和修复阶段
    """

    def __init__(
            self,
            db_connector: DatabaseConnector,
            neo4j_connector: Neo4jConnector,
            llm_config: Optional[Dict[str, Any]] = None,
            use_loop_agent: bool = True  # 是否使用 LoopAgent
    ):
        """
        初始化查询计划生成智能体
        
        Args:
            db_connector: 数据库连接器
            neo4j_connector: Neo4j 连接器
            llm_config: 使用的模型配置
            llm_config: LLM 配置字典（用于第三方模型）
            use_loop_agent: 是否使用 LoopAgent（包含方案生成和执行）
        """
        self.db_connector = db_connector
        self.neo4j_connector = neo4j_connector
        self.llm_config = llm_config
        self.use_loop_agent = use_loop_agent
        self._adk_agent = None


        # 初始化 ADK Agent
        self._init_adk_agent()

    def _init_adk_agent(self):
        """初始化 ADK Agent"""
        try:
            logger.info(f"[DEBUG] 开始初始化查询计划智能体，模型: {self.llm_config}")
            self._workflow_agent = create_bi_router_workflow_agent(
                name="BIQueryWorkflow",
                db_connector=self.db_connector,
                neo4j_connector=self.neo4j_connector,
                llm_config=self.llm_config
            )

            if self._workflow_agent:
                logger.info("[OK] BI Router + Workflow Agent 初始化成功")
                self._adk_agent = self._workflow_agent
            else:
                logger.warning("[WARN] BI Router + Workflow Agent 创建失败")
        except Exception as e:
            logger.error(f"[ERROR] 初始化智能体失败: {e}")
            traceback.print_exc()
            self._adk_agent = None

    async def run(self, query: str) -> str:
        """
        运行查询计划生成智能体
        
        Args:
            query: 用户查询描述
        
        Returns:
            智能体响应（包含 SQL 方案和查询结果）
        """
        if not self._adk_agent:
            error_msg = "查询计划智能体未初始化"
            logger.error(f"[ERROR] {error_msg}")
            return remove_emoji(error_msg)

        try:
            from google.adk.runners import Runner
            from google.adk.sessions import InMemorySessionService
            from google.genai import types

            logger.info(f"[RUN_START] ========== 开始执行查询处理流程 ==========")
            logger.info(f"[RUN_INPUT] 用户查询: {query}")
            logger.info(f"[RUN_CONFIG] 使用 LoopAgent: {self.use_loop_agent}")
            # 获取图谱语义搜索结果
            logger.info(f"[RUN_GRAPH_SEARCH] 开始获取图谱知识库信息")
            graph_data = {}
            try:
                # search_result = await SemanticSearchTool.run_semantic_search(
                #     {"query": query, "top_k": 5}
                # )
                # if isinstance(search_result, dict) and search_result.get("success"):
                #     graph_data = search_result.get("data", {})
                #     table_count = len(graph_data.get('tables', []))
                #     logger.info(f"[RUN_GRAPH_SEARCH_OK] 图谱搜索成功，找到 {table_count} 个表")
                #     logger.info(f"[RUN_GRAPH_DATA] 图谱数据内容: {str(graph_data)[:300]}")
                pass
            except Exception as e:
                logger.warning(f"[RUN_GRAPH_SEARCH_FAIL] 图谱搜索失败: {e}")
                graph_data = {}

            # 准备初始会话状态
            # 说明：
            # - user_question: 用户问题（提供给 SQLPlanGenerator）
            # - graph_info: 图谱信息（提供给 SQLPlanGenerator）
            # - sql_plan: SQL 方案（由 SQLPlanGenerator 生成）
            # - query_result: 查询结果（由 SQLExecutor 的 LlmAgent 生成）
            logger.info(f"[RUN_STATE_INIT] 初始化会话状态")
            initial_state = {
                "user_question": query,
                "graph_info": "",
                "sql_plan": "",
                "query_result": "",
                "sql": "",
                "error": "",
                "plot_metadata": "",
                "database_data": "",
                "plot_data": "",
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
                "user_id": "default",
            }
            logger.info(f"[RUN_STATE_INIT_OK] 会话状态初始化完成，包含 {len(initial_state)} 个字段")

            logger.info(f"[RUN_SESSION_CREATE] 创建会话服务和运行器")
            session_service = InMemorySessionService()
            runner = Runner(
                agent=self._adk_agent,
                app_name="sql_query",
                session_service=session_service
            )

            session = await session_service.create_session(
                app_name="sql_query",
                user_id="user",
                state=initial_state
            )
            logger.info(f"[RUN_SESSION_CREATED] 会话创建成功，session_id: {session.id}")
            tool_errors = []
            event_count = 0

            logger.info(f"[RUN_AGENT_EXECUTE] 开始执行 LoopAgent")
            logger.info(f"[RUN_AGENT_FLOW] 执行流程: SQLPlanGenerator -> SQLExecutor")

            # from google.adk.agents.run_config import RunConfig, StreamingMode
            # from google.genai import types
            #
            # # Native audio models require AUDIO response modality with audio transcription
            # response_modalities = ["AUDIO"]
            # run_config = RunConfig(
            #     streaming_mode=StreamingMode.BIDI,
            #     response_modalities=response_modalities,
            #     input_audio_transcription=types.AudioTranscriptionConfig(),
            #     output_audio_transcription=types.AudioTranscriptionConfig(),
            #     session_resumption=types.SessionResumptionConfig()
            # )
            #
            # from google.adk.agents.live_request_queue import LiveRequestQueue
            # live_request_queue = LiveRequestQueue()
            #
            # from google.genai import types
            #
            # # Send text content
            # content = types.Content(parts=[types.Part(text=query)])
            # live_request_queue.send_content(content)
            #
            # async for event in runner.run_live(
            #         user_id="user",
            #         session_id=session.id,
            #         live_request_queue=live_request_queue,
            #         run_config=run_config
            # ):
            #     event_json = event.model_dump_json(exclude_none=True, by_alias=True)
            #     logger.info(event_json)
            run_config = RunConfig()
            run_config.streaming_mode = StreamingMode.SSE

            async for event in runner.run_async(
                    user_id="user",
                    session_id=session.id,
                    new_message=types.Content(
                        role="user",
                        parts=[types.Part(text=query)]
                    ),
                    run_config=run_config
            ):
                event_count += 1
                # logger.info(f"[RUN_AGENT_EVENT] 事件 #{event_count}: {type(event).__name__}")

                # 处理工具调用错误
                if hasattr(event, 'function_response') and event.function_response:
                    func_resp = event.function_response
                    logger.info(f"[RUN_TOOL_CALLED] 工具被调用: {func_resp.name}")
                    if hasattr(func_resp, 'response'):
                        try:
                            if isinstance(func_resp.response, dict):
                                if not func_resp.response.get("success", True):
                                    error = func_resp.response.get("error", "工具执行失败")
                                    tool_errors.append(f"工具 {func_resp.name} 错误: {error}")
                                    logger.error(f"[RUN_TOOL_RESULT_ERROR] 工具 {func_resp.name} 执行失败: {error}")
                                else:
                                    logger.info(f"[RUN_TOOL_RESULT_OK] 工具 {func_resp.name} 执行成功")
                            elif isinstance(func_resp.response, str):
                                resp_dict = json.loads(func_resp.response)
                                if not resp_dict.get("success", True):
                                    error = resp_dict.get("error", "工具执行失败")
                                    tool_errors.append(f"工具 {func_resp.name} 错误: {error}")
                                    logger.error(f"[RUN_TOOL_RESULT_ERROR] 工具 {func_resp.name} 执行失败: {error}")
                                else:
                                    logger.info(f"[RUN_TOOL_RESULT_OK] 工具 {func_resp.name} 执行成功")
                        except:
                            logger.warning(f"[RUN_TOOL_RESPONSE_PARSE_FAIL] 解析工具响应时出错: {traceback.format_exc()}")

                # 处理内容响应
                # if hasattr(event, 'content') and event.content:
                #     logger.info(f"[RUN_AGENT_RESPONSE] 收到 LLM 响应{event}")
                    # for part in event.content.parts:
                    #     if hasattr(part, 'text') and part.text:
                    #         logger.info(f"[RUN_AGENT_RESPONSE_TEXT] 响应内容: {part.text}")
                    #         pass
                    #     print("=" * 40)

            logger.info(f"[RUN_AGENT_FINISHED] LoopAgent 执行完成，共处理 {event_count} 个事件")

            # 从最终会话状态提取结果
            logger.info(f"[RUN_STATE_RETRIEVE] 从会话获取最终状态")
            final_session = await session_service.get_session(
                app_name="sql_query",
                user_id="user",
                session_id=session.id
            )
            final_state = final_session.state if final_session else {}

            # 【关键修复】检查 SQLExecutorAgent 是否在执行过程中保存了 SQL
            # 如果 final_state 中没有 sql，但 session 中有，则同步
            logger.info(f"[RUN_STATE_SYNC] 检查是否需要同步 SQL 状态")
            if not final_state.get("sql") and session and hasattr(session, 'state'):
                if session.state.get("sql"):
                    sql_from_session = session.state.get("sql")
                    final_state["sql"] = sql_from_session
                    logger.info(f"[RUN_STATE_SYNC_OK] 从当前会话同步 SQL: {sql_from_session[:100]}")
                else:
                    logger.warning(f"[RUN_STATE_SYNC_FAIL] 当前会话中也没有 SQL")
            logger.info(f"[RUN_STATE_FINAL] 最终会话状态: {final_state}")

            # 如果是 LoopAgent，组装 SQL 方案和查询结果
            if self.use_loop_agent:
                logger.info(f"[RUN_STATE_EXTRACT] 从最终状态提取字段")

                sql_plan: str = final_state.get("sql_plan", "")
                query_result = final_state.get("query_result", "")
                sql = final_state.get("sql", "")

                if sql_plan:
                    logger.info(f"[RUN_STATE_SQL_PLAN_CONTENT] 内容: {sql_plan}")
                else:
                    logger.warning(f"[RUN_STATE_SQL_PLAN_EMPTY] SQL 方案为空")

                if sql:
                    logger.info(f"[RUN_STATE_SQL_CONTENT] 内容: {sql[:300]}")
                else:
                    logger.warning(f"[RUN_STATE_SQL_EMPTY] SQL 语句为空")

                if query_result:
                    logger.info(f"[RUN_STATE_QUERY_RESULT_CONTENT] 内容: {query_result[:300]}")
                else:
                    logger.warning(f"[RUN_STATE_QUERY_RESULT_EMPTY] 查询结果为空")

                if tool_errors:
                    logger.warning(f"[RUN_STATE_TOOL_ERRORS] 工具错误数: {len(tool_errors)}")
                    for error in tool_errors:
                        logger.warning(f"[RUN_STATE_TOOL_ERROR] - {error}")
                else:
                    logger.info(f"[RUN_STATE_NO_ERRORS] 没有工具错误")

                logger.info(f"[RUN_END] ========== 查询处理流程完成 ==========")

                return query_result if query_result else "查询未返回结果"
        except Exception as e:
            error_msg = f"运行错误: {str(e)}"
            traceback.print_exc()
            logger.error(f"[RUN_EXCEPTION] 运行期间发生异常: {str(e)}")
            logger.error(f"[RUN_EXCEPTION_TRACE] 异常堆栈: {traceback.format_exc()}")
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
# SQL 查询处理 LoopAgent
# ============================================================

def create_sql_query_loop_agent(
        name: str,
        db_connector: DatabaseConnector,
        neo4j_connector: Neo4jConnector,
        llm_config: Optional[Dict[str, Any]] = None
) -> Optional[SequentialAgent | LoopAgent]:
    """
    创建 SQL 查询处理 LoopAgent
    
    包含两个阶段：
    1. SQL 方案生成：根据用户问题和图谱信息生成 SQL 方案
    2. SQL 执行：根据方案生成、执行和修复 SQL
    
    Args:
        name: Agent 名称
        db_connector: 数据库连接器
        neo4j_connector: Neo4j 连接器
        llm_config: LLM 配置
    
    Returns:
        LoopAgent 实例或 None
    """

    try:
        logger.info(f"[LOOP_AGENT_CREATE] 开始创建 SQL 查询 LoopAgent '{name}'")
        # 阶段1：SQL 方案生成智能体
        # 根据用户问题和图谱知识生成 SQL 查询方案
        logger.info(f"[LOOP_AGENT_STAGE1] 创建 SQLPlanGenerator 阶段")
        logger.info(f"[LOOP_AGENT_STAGE1_CONFIG] - 名称: SQLPlanGenerator")
        logger.info(f"[LOOP_AGENT_STAGE1_CONFIG] - 工具数: 1 (仅生成方案)")
        logger.info(f"[LOOP_AGENT_STAGE1_CONFIG] - 输出键: sql_plan")
        semantic_search_tool = SemanticSearchTool()
        sql_plan_generator = getSqlPlanAgent(llm_config=llm_config, tools=[semantic_search_tool])
        if not sql_plan_generator:
            logger.error(f"[LOOP_AGENT_STAGE1_FAIL] SQL 方案生成智能体创建失败")
            return None

        logger.info(f"[LOOP_AGENT_STAGE1_OK] SQLPlanGenerator 创建成功")

        # 阶段2：SQL 执行智能体
        logger.info(f"[LOOP_AGENT_STAGE2] 创建 SQLExecutor 阶段")
        logger.info(f"[LOOP_AGENT_STAGE2_CONFIG] - 名称: SQLExecutor")
        logger.info(f"[LOOP_AGENT_STAGE2_CONFIG] - 工具数: 1 (execute_sql_query)")
        logger.info(f"[LOOP_AGENT_STAGE2_CONFIG] - 输出键: query_result")

        sql_executor = SQLExecutorAgent(
            name="SQLExecutor",
            db_connector=db_connector,
            neo4j_connector=neo4j_connector,
            llm_config=llm_config
        )

        logger.info(f"[LOOP_AGENT_STAGE2_OK] SQLExecutor 创建成功")

        # 创建 LoopAgent：在方案和执行之间循环
        # 如果执行失败可以重新调整方案
        logger.info(f"[LOOP_AGENT_COMBINE] 组合两个阶段成 LoopAgent")
        logger.info(f"[LOOP_AGENT_COMBINE_CONFIG] - Sub-agents: [SQLPlanGenerator, SQLExecutor]")
        logger.info(f"[LOOP_AGENT_COMBINE_CONFIG] - Max iterations: 1")
        logger.info(f"[LOOP_AGENT_COMBINE_CONFIG] - 执行流程: SQLPlanGenerator -> SQLExecutor")

        # LoopAgent  SequentialAgent
        loop_agent = LoopAgent(
            name=name,
            sub_agents=[sql_plan_generator, sql_executor],
            max_iterations=1  # 只执行1次循环：sql_plan_generator → SQLExecutor
        )

        logger.info(f"[LOOP_AGENT_CREATE_OK] SQL 查询 LoopAgent '{name}' 创建成功")
        logger.info(f"[LOOP_AGENT_READY] LoopAgent 已准备就绪，等待执行")
        return loop_agent

    except Exception as e:
        logger.error(f"[LOOP_AGENT_CREATE_FAIL] 创建 SQL 查询 LoopAgent 失败: {e}")
        import traceback
        logger.error(f"[LOOP_AGENT_ERROR_TRACE] {traceback.format_exc()}")
        traceback.print_exc()
        return None


# 如果直接运行此文件，执行调试
async def main():
    from tools.database_tool import DatabaseConnector
    db_connector = DatabaseConnector()
    db_connector.connect()  # 确保连接成功
    from tools.neo4j_tool import Neo4jConnector
    neo4j_connector = Neo4jConnector()

    model = setting.DEFAULT_MODEL
    base_url = setting.LLM_BASE_URL
    api_key = setting.DEFAULT_LLM_API_KEY

    llm_config = {
        'model': model,
        'base_url': base_url,
        'api_key': api_key
    }

    print("LLM 配置:", llm_config)

    print(setting.EXTRA_BODY)

    agent = SQLGenerateSearchAgent(
        db_connector=db_connector,
        neo4j_connector=neo4j_connector,
        llm_config=llm_config,
        use_loop_agent=True  # 启用 LoopAgent
    )

    result = await agent.run("2025年第一季度各省移动宽带终端量与联通宽带终端量的具体数值分别是多少？差值是多少")


if __name__ == "__main__":
    asyncio.run(main())
