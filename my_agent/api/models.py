"""Pydantic 请求/响应模型"""
from pydantic import BaseModel, Field
from typing import Optional, List, Any, Dict


class LLMConfigModel(BaseModel):
    baseUrl: str = Field(default="https://api.openai.com/v1")
    apiKey: str = ""
    model: str = Field(default="gpt-4o")
    temperature: float = Field(default=0.7, ge=0, le=2)
    maxTokens: int = Field(default=4096, ge=1)
    extraBody: Optional[str] = None


class DBConfigModel(BaseModel):
    dbType: str = Field(default="mysql")
    host: str = ""
    port: int = Field(default=3306)
    database: str = ""
    username: str = ""
    password: str = ""
    charset: str = Field(default="utf8mb4")
    poolMin: int = Field(default=5)
    poolMax: int = Field(default=20)
    jdbcUrl: str = ""


class Neo4jConfigModel(BaseModel):
    uri: str = Field(default="bolt://localhost:7687")
    username: str = Field(default="neo4j")
    password: str = ""
    database: str = Field(default="neo4j")


class EmbeddingConfigModel(BaseModel):
    baseUrl: str = ""
    apiKey: str = ""
    model: str = ""
    dimension: int = Field(default=1024)


class IndicatorCreate(BaseModel):
    name: str
    description: str
    formula: str
    source: Optional[str] = "manual"


class IndicatorUpdate(BaseModel):
    name: Optional[str] = None
    description: Optional[str] = None
    formula: Optional[str] = None


class FewShotCreate(BaseModel):
    question: str
    sql: str
    description: Optional[str] = None
    source: Optional[str] = "manual"


class FewShotUpdate(BaseModel):
    question: Optional[str] = None
    sql: Optional[str] = None
    description: Optional[str] = None


class KnowledgeExtractRequest(BaseModel):
    source: str = Field(default="latest")  # latest | session | manual
    session_id: Optional[str] = None
    text: Optional[str] = None
    types: List[str] = Field(default_factory=lambda: ["indicator", "fewshot"])


class UserMemoryCreate(BaseModel):
    category: str = Field(default="preference")
    content: str
    source: Optional[str] = "manual"
    pinned: bool = False


class UserMemoryUpdate(BaseModel):
    category: Optional[str] = None
    content: Optional[str] = None
    source: Optional[str] = None
    pinned: Optional[bool] = None


class UserMemoryExtractRequest(BaseModel):
    source: str = Field(default="latest")  # latest | session | manual
    session_id: Optional[str] = None
    text: Optional[str] = None


class ChatSendRequest(BaseModel):
    session_id: str
    query: str


class ChatNewResponse(BaseModel):
    sessionId: str


class FeedbackRequest(BaseModel):
    session_id: str
    message_id: str
    rating: str  # "positive" | "negative"


class ApiResponse(BaseModel):
    success: bool = True
    data: Any = None
    error: Optional[str] = None


class SyncStatusResponse(BaseModel):
    status: str = "idle"  # idle | running | completed | failed
    progress: int = 0
    lastSyncTime: Optional[str] = None
    tablesCount: int = 0
    columnsCount: int = 0
    valuesCount: int = 0
    message: Optional[str] = None
