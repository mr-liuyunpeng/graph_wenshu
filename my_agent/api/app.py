"""FastAPI 应用入口"""
import os
import sys
from contextlib import asynccontextmanager
from fastapi import FastAPI, Request, HTTPException
from fastapi.middleware.cors import CORSMiddleware

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from api.db import init_db, close_db
from api.deps import get_current_user_id
from api.config_routes import router as config_router
from api.knowledge_routes import router as knowledge_router
from api.chat_routes import router as chat_router
from api.user_routes import router as user_router
from api.auth_routes import router as auth_router

DB_FILE = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "app.db")


@asynccontextmanager
async def lifespan(app: FastAPI):
    os.makedirs(os.path.dirname(DB_FILE), exist_ok=True)
    init_db(DB_FILE)
    yield
    close_db()


app = FastAPI(title="Datalk API", version="1.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173", "*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def require_auth(request: Request) -> str:
    user_id = get_current_user_id(request)
    if user_id == "default":
        raise HTTPException(status_code=401, detail="请先登录")
    return user_id


app.include_router(auth_router, prefix="/api/auth", tags=["认证"])
app.include_router(config_router, prefix="/api/config", tags=["配置"])
app.include_router(knowledge_router, prefix="/api/knowledge", tags=["知识管理"])
app.include_router(chat_router, prefix="/api/chat", tags=["对话"])
app.include_router(user_router, prefix="/api/user", tags=["用户"])


@app.get("/api/health")
async def health():
    return {"status": "ok"}
