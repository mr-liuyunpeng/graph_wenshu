# -*- coding: utf-8 -*-
from prompt.plan_generate_prompt import generate_plan_prompt
from tools.base import create_adk_agent


def get_sql_plan_agent(llm_config):
    sql_plan_generator = create_adk_agent(
        name="SQLPlanGenerator",
        llm_config=llm_config,
        instruction=generate_plan_prompt,
        tools=[],  # 无需工具，仅生成方案
        output_key="sql_plan"  # 将输出保存到 sql_plan 状态键
    )
    return sql_plan_generator
