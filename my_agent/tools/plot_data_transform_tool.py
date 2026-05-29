# -*- coding: utf-8 -*-
"""
@version: 1.0
@author: liuyunpeng
@Mail: liuyunpeng@richinfo.cn
@Software:PyCharm
@file: plot_data_transform.py
@time:2026/2/25 11:00
"""


def _transform_data(database_data, plot_metadata):
    """数据转换核心逻辑（兼容 dict 和 str 入参）"""
    import pandas as pd
    import json

    # 统一解析 plot_metadata
    if isinstance(plot_metadata, dict):
        content_dict = plot_metadata
    elif isinstance(plot_metadata, str):
        try:
            content_dict = json.loads(plot_metadata)
        except json.JSONDecodeError:
            content_dict = {}
    else:
        content_dict = {}

    chart_type = content_dict.get("chart_type")
    group_axis = content_dict.get("group_axis")
    chart_info, chart_info01 = {}, {}

    # 统一解析 database_data
    if isinstance(database_data, dict):
        data_result_dict = database_data
    elif isinstance(database_data, str):
        try:
            data_result_dict = json.loads(database_data)
        except json.JSONDecodeError:
            data_result_dict = {}
    else:
        data_result_dict = {}

    try:
        if chart_type == "表格" or not chart_type or not data_result_dict:
            chart_info = {}
        elif not group_axis:
            try:
                x_axis = content_dict["x_axis"]
                y_axis = content_dict["y_axis"]

                df = pd.DataFrame(data_result_dict)
                chart_info = {
                    "x_axis": x_axis,
                    "y_axis": y_axis,
                    "data": df[[x_axis, y_axis]].to_dict(orient='list')
                }
            except:
                chart_info = {}
        else:
            # 处理簇状柱状图（含group_axis）的逻辑
            try:
                x_axis = content_dict["x_axis"]  # brand
                y_axis = content_dict["y_axis"]  # day_active_cnt
                group_col = group_axis  # prov_name

                # 解析数据（data_result为字符串格式，需先转DataFrame）
                df = pd.DataFrame(data_result_dict)

                # 1. 获取x轴唯一值（品牌），保持原始数据中的品牌顺序（去重）
                x_unique = df[x_axis].drop_duplicates().tolist()

                # 2. 获取分组轴唯一值（省份），保持原始数据中的省份顺序（去重）
                group_unique = df[group_col].drop_duplicates().tolist()

                # 3. 按x轴顺序分组，提取每个分组下的y轴数值（确保与x_unique顺序一致）
                y_group_data = {}
                for group in group_unique:
                    # 筛选当前省份的数据
                    group_df = df[df[group_col] == group]
                    # 按x_unique的顺序对齐数据（确保每个品牌的激活量位置正确）
                    y_values = []
                    for x_val in x_unique:
                        val = group_df[group_df[x_axis] == x_val][y_axis].values
                        y_values.append(val[0] if len(val) > 0 else 0)  # 无数据时填0
                    y_group_data[group] = y_values

                # 构建最终chart_info结构
                chart_info01 = {
                    "x_axis": x_axis,
                    "y_axis": y_axis,
                    "group": group_col,
                    "data": {
                        x_axis: x_unique,
                        group_col: group_unique,
                        y_axis: y_group_data
                    }
                }
            except:
                chart_info01 = {}
    except:
        chart_info, chart_info01 = {}, {}

    ret = {
        "result": json.dumps({"chart_info": chart_info, "chart_info01": chart_info01}, ensure_ascii=False)
    }
    return ret
