"""认证路由：注册 + 登录"""
import os
import sys
from fastapi import APIRouter, HTTPException, Header
from pydantic import BaseModel

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from api.db import create_user, get_user_by_username
from api.auth_utils import hash_password, verify_password, create_token

router = APIRouter()


class RegisterRequest(BaseModel):
    username: str
    password: str


class LoginRequest(BaseModel):
    username: str
    password: str


@router.post("/register")
async def register(payload: RegisterRequest):
    if len(payload.username) < 2:
        raise HTTPException(status_code=400, detail="用户名至少2个字符")
    if len(payload.password) < 4:
        raise HTTPException(status_code=400, detail="密码至少4个字符")

    existing = get_user_by_username(payload.username)
    if existing:
        raise HTTPException(status_code=409, detail="用户名已存在")

    user_id = create_user(payload.username, hash_password(payload.password))
    token = create_token(user_id, payload.username)

    return {
        "success": True,
        "data": {
            "userId": user_id,
            "username": payload.username,
            "token": token,
        }
    }


@router.post("/login")
async def login(payload: LoginRequest):
    user = get_user_by_username(payload.username)
    if not user:
        raise HTTPException(status_code=401, detail="用户名或密码错误")

    if not verify_password(payload.password, user["password_hash"]):
        raise HTTPException(status_code=401, detail="用户名或密码错误")

    token = create_token(user["user_id"], user["username"])

    return {
        "success": True,
        "data": {
            "userId": user["user_id"],
            "username": user["username"],
            "token": token,
        }
    }
