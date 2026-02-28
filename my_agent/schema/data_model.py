import sys, os

from pydantic import BaseModel, Field

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from typing import Any, Dict, List, Optional
from dataclasses import dataclass, field, asdict

# ============================================================
# 数据模型
# ============================================================

@dataclass
class MatchedTable:
    """匹配到的表信息"""
    name: str
    description: Optional[str] = None
    score: float = 0.0
    related_tables: List[str] = field(default_factory=list)


@dataclass
class MatchedColumn:
    """匹配到的字段信息"""
    name: str
    table_name: str
    column_type: Optional[str] = None
    description: Optional[str] = None
    date_format: Optional[str] = None  # 日期格式（日期型字段）
    sample_value: Optional[str] = None  # 示例值（非数值/非日期/非文本类型）
    score: float = 0.0
    related_tables: List[str] = field(default_factory=list)


@dataclass
class MatchedValue:
    """匹配到的字段值信息"""
    value: str
    column_name: str
    table_name: str
    column_type: Optional[str] = None
    score: float = 0.0
    related_tables: List[str] = field(default_factory=list)


@dataclass
class DatabaseConfig:
    """数据库配置"""
    db_type: str  # sqlite, mysql, postgresql, oracle, sqlserver
    host: Optional[str] = None
    port: Optional[int] = None
    database: Optional[str] = None
    username: Optional[str] = None
    password: Optional[str] = None

    def to_connection_params(self) -> Dict[str, Any]:
        """转换为连接参数"""
        params = {"db_type": self.db_type}
        if self.host:
            params["host"] = self.host
        if self.port:
            params["port"] = self.port
        if self.database:
            params["database"] = self.database
        if self.username:
            params["username"] = self.username
        if self.password:
            params["password"] = self.password
        return params


@dataclass
class SQLGenerationRequest:
    """SQL 生成请求"""
    # 用户的自然语言查询
    query: str
    # 匹配到的表
    matched_tables: List[MatchedTable] = field(default_factory=list)
    # 匹配到的字段
    matched_columns: List[MatchedColumn] = field(default_factory=list)
    # 匹配到的字段值
    matched_values: List[MatchedValue] = field(default_factory=list)
    # 数据库配置
    db_config: Optional[DatabaseConfig] = None
    # 是否执行 SQL
    execute: bool = True
    # 返回行数限制
    limit: int = 100


@dataclass
class SQLGenerationResponse:
    """SQL 生成响应"""
    success: bool
    sql: Optional[str] = None
    results: Optional[List[Dict[str, Any]]] = None
    row_count: int = 0
    error: Optional[str] = None
    explanation: Optional[str] = None


# ============================================================
# 多步查询数据模型
# ============================================================

@dataclass
class QueryStep:
    """查询步骤"""
    step_id: str  # 步骤ID
    sql: str  # SQL 语句
    description: str  # 步骤描述
    depends_on: List[str] = field(default_factory=list)  # 依赖的步骤ID列表
    result_table_name: str = ""  # 结果临时表名（用于后续步骤引用）
    is_final: bool = False  # 是否是最终结果步骤

    def can_run_parallel_with(self, other: 'QueryStep') -> bool:
        """检查是否可以与另一个步骤并行执行"""
        # 如果两个步骤互不依赖，则可以并行
        return (self.step_id not in other.depends_on and
                other.step_id not in self.depends_on)


@dataclass
class StepExecutionResult:
    """步骤执行结果"""
    step_id: str
    success: bool
    sql: str  # 实际执行的 SQL（可能经过修正）
    results: Optional[List[Dict[str, Any]]] = None
    row_count: int = 0
    error: Optional[str] = None
    retry_count: int = 0  # 重试次数
    error_history: List[str] = field(default_factory=list)  # 错误历史


@dataclass
class QueryPlan:
    """查询计划"""
    plan_id: str
    description: str  # 计划整体描述
    steps: List[QueryStep] = field(default_factory=list)
    execution_order: List[List[str]] = field(default_factory=list)  # 执行顺序，每个内部列表可并行执行

    def get_step(self, step_id: str) -> Optional[QueryStep]:
        """获取指定步骤"""
        for step in self.steps:
            if step.step_id == step_id:
                return step
        return None

    def get_final_step(self) -> Optional[QueryStep]:
        """获取最终步骤"""
        for step in self.steps:
            if step.is_final:
                return step
        return self.steps[-1] if self.steps else None


@dataclass
class QueryPlanExecutionResult:
    """查询计划执行结果"""
    success: bool
    plan: QueryPlan
    step_results: Dict[str, StepExecutionResult] = field(default_factory=dict)
    final_results: Optional[List[Dict[str, Any]]] = None
    final_row_count: int = 0
    error: Optional[str] = None
    execution_log: List[str] = field(default_factory=list)


@dataclass
class QueryPlanResult(BaseModel):
    """查询计划结果"""
    sql_plan: str = Field(description="sql_plan的最终结果")


class PlotMetadata(BaseModel):
    chart_type: str
    x_axis: str
    y_axis: str
    group_axis: str
