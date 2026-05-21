"""用户画像路由"""
import os
import sys
from fastapi import APIRouter, Request

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from api.models import ApiResponse
from api.db import get_profile, reset_profile
from api.deps import get_current_user_id

router = APIRouter()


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
