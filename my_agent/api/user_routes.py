"""用户画像路由"""
import os
import sys
from fastapi import APIRouter, Request

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from api.models import (
    ApiResponse, UserMemoryCreate, UserMemoryUpdate, UserMemoryExtractRequest,
)
from api.db import (
    get_profile, reset_profile, list_user_memories, add_user_memory,
    update_user_memory, delete_user_memory, get_recent_conversation_context,
    get_user_config,
)
from api.deps import get_current_user_id, get_llm_config

router = APIRouter()


def _clean_llm_config(user_config: dict) -> dict:
    cfg = get_llm_config(user_config)
    return {
        "model": cfg.get("model"),
        "base_url": cfg.get("base_url") or cfg.get("baseUrl"),
        "api_key": cfg.get("api_key") or cfg.get("apiKey"),
    }


def _memory_context(uid: str, payload: UserMemoryExtractRequest) -> str:
    if payload.source == "manual" and payload.text:
        return payload.text.strip()
    if payload.text and len(payload.text.strip()) > 20:
        return payload.text.strip()
    return get_recent_conversation_context(uid, payload.session_id, limit=14)


def _normalize_memory_payload(data: dict) -> list:
    memories = data.get("memories") or data.get("memory_items") or []
    return memories if isinstance(memories, list) else []


async def _extract_memories_with_llm(context: str, user_config: dict) -> list:
    from tools.llm_tool import create_llm_service

    llm = create_llm_service(_clean_llm_config(user_config))
    system_prompt = """
你是用户长期记忆提取助手。请从 BI 对话上下文中提取“下次回答这个用户时应该记住”的稳定偏好或事实。

只提取用户独有记忆，不要提取数据库事实本身，不要提取临时问题。

适合提取：
- 用户偏好的默认时间范围、地区、业务口径、排序方式、图表类型
- 用户经常关注的业务范围、部门、指标、维度
- 用户明确要求以后都这样处理的规则

不适合提取：
- 单次查询结果
- SQL 执行细节
- 临时筛选条件，除非用户表达为偏好或以后默认

输出严格 JSON：
{
  "memories": [
    {
      "category": "preference | business | visualization | terminology | constraint",
      "content": "可直接注入 Agent 的一句记忆",
      "confidence": 0.0,
      "reason": "为什么值得记住"
    }
  ]
}
"""
    data = await llm.generate_json(system_prompt, context, temperature=0.1)
    return _normalize_memory_payload(data)


@router.get("/profile")
async def user_profile(request: Request):
    try:
        uid = get_current_user_id(request)
        profile = get_profile(uid)
        return {
            "success": True,
            "data": {
                "userId": uid,
                "totalQueries": profile.get("total_queries", 0),
                "satisfactionRate": profile.get("satisfaction_rate", 0),
                "topTables": profile.get("top_tables", []),
                "topIndicators": profile.get("top_indicators", []),
                "topDimensions": profile.get("top_dimensions", []),
                "queryPeriod": profile.get("query_period", "未知"),
                "contributedIndicators": profile.get("contributed_indicators", 0),
                "contributedFewShots": profile.get("contributed_fewshots", 0),
                "commonErrors": profile.get("common_errors", []),
                "memoryItems": profile.get("memory_items", []),
                "memorySummary": profile.get("memory_summary", ""),
                "lastActive": profile.get("last_active", ""),
            }
        }
    except Exception as e:
        return {"success": False, "error": str(e)}


@router.post("/reset-profile")
async def reset_user_profile(request: Request):
    try:
        uid = get_current_user_id(request)
        reset_profile(uid)
        return ApiResponse(success=True, data={"reset": True})
    except Exception as e:
        return ApiResponse(success=False, error=str(e))


@router.get("/memories")
async def user_memories(request: Request):
    try:
        uid = get_current_user_id(request)
        return ApiResponse(success=True, data=list_user_memories(uid))
    except Exception as e:
        return ApiResponse(success=False, error=str(e))


@router.post("/memory")
async def create_user_memory(payload: UserMemoryCreate, request: Request):
    try:
        uid = get_current_user_id(request)
        item = add_user_memory(
            uid,
            category=payload.category,
            content=payload.content,
            source=payload.source or "manual",
            pinned=payload.pinned,
        )
        return ApiResponse(success=True, data=item)
    except Exception as e:
        return ApiResponse(success=False, error=str(e))


@router.put("/memory/{memory_id}")
async def edit_user_memory(memory_id: str, payload: UserMemoryUpdate, request: Request):
    try:
        uid = get_current_user_id(request)
        item = update_user_memory(uid, memory_id, payload.model_dump(exclude_unset=True))
        if not item:
            return ApiResponse(success=False, error="记忆不存在")
        return ApiResponse(success=True, data=item)
    except Exception as e:
        return ApiResponse(success=False, error=str(e))


@router.delete("/memory/{memory_id}")
async def remove_user_memory(memory_id: str, request: Request):
    try:
        uid = get_current_user_id(request)
        deleted = delete_user_memory(uid, memory_id)
        return ApiResponse(success=True, data={"deleted": deleted})
    except Exception as e:
        return ApiResponse(success=False, error=str(e))


@router.post("/extract-memory")
async def extract_user_memory(payload: UserMemoryExtractRequest, request: Request):
    try:
        uid = get_current_user_id(request)
        context = _memory_context(uid, payload)
        if not context:
            return ApiResponse(success=False, error="没有可提取的上下文，请选择最近对话或粘贴文本")
        memories = await _extract_memories_with_llm(context, get_user_config(uid))
        return ApiResponse(success=True, data={
            "memories": memories,
            "contextPreview": context[:500],
            "source": payload.source,
        })
    except Exception as e:
        return ApiResponse(success=False, error=str(e))
