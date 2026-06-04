# -*- coding: utf-8 -*-

import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utility import logger
from utility.utility import sanitize_for_state
from google.adk.tools import ToolContext
from tools.database_tool import DatabaseConnector


def create_sql_executor_tool(db_connector: DatabaseConnector):
    """创建 SQL 执行工具"""
    def execute_sql_query(sql: str, tool_context: ToolContext) -> dict:
        """
        执行 SQL 查询
        Args:
            sql: SQL 查询语句
            tool_context: 工具上下文
        Returns:
            执行结果字典
        """
        try:
            logger.info(f"[TOOL_EXECUTE_START] 执行 SQL 查询")
            logger.info(f"[TOOL_SQL_INPUT] SQL 语句: {sql}")
            
            # 【关键】尽最大努力保存 SQL 到 session state
            # 方法1：直接写入 session.state（最可靠）
            logger.info(f"[TOOL_STATE_SAVE] 尝试保存 SQL 到 session.state")
            if tool_context and hasattr(tool_context, 'session') and tool_context.session:
                if hasattr(tool_context.session, 'state'):
                    tool_context.session.state["sql"] = sql
                    logger.info(f"[TOOL_STATE_SAVE_OK] SQL 已成功保存到 session.state['sql']")
                else:
                    logger.warning(f"[TOOL_STATE_SAVE_FAIL] tool_context.session 没有 state 属性")
            else:
                logger.warning(f"[TOOL_STATE_SAVE_FAIL] tool_context.session 不可用，使用返回值作为备用")
            
            # 执行 SQL 查询
            logger.info(f"[TOOL_DB_EXECUTE] 在数据库中执行 SQL")
            result = db_connector.execute_query(sql)
            logger.info(f"[TOOL_EXECUTE_SUCCESS] 查询成功，返回 {result}")
            tool_context.session.state["database_data"] = sanitize_for_state(result)
            tool_context.session.state["error"] = ""
            tool_context.session.state["sql_query_success"] = True
            # 方法2：在返回值中包含 SQL（备用方案）
            # LLM 会看到这个 SQL，但不会自动写入 session.state
            # 【重要】格式化 SQL 便于 LLM 提取和记录
            
            response = {
                "success": True,
                "data": result,
                "error": None,
                "sql": sql
            }
            logger.info(f"[TOOL_EXECUTE_RESPONSE] 返回工具结果: success={response['success']}, rows={result}")
            return response
            
        except Exception as e:
            error_msg = str(e)
            if tool_context and hasattr(tool_context, "session") and tool_context.session:
                tool_context.session.state["error"] = error_msg
                tool_context.session.state["sql_query_success"] = False
            logger.error(f"[TOOL_EXECUTE_FAIL] SQL 执行出错: {error_msg}")
            logger.error(f"[TOOL_ERROR_DETAIL] 异常信息: {error_msg}")
            
            response = {
                "success": False,
                "data": None,
                "error": error_msg,
                "sql": sql
            }
            logger.info(f"[TOOL_EXECUTE_RESPONSE] 返回错误结果: {response['error']}")
            return response
    
    return execute_sql_query
