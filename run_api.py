"""
启动 Datalk FastAPI 服务
Usage: python run_api.py [--port 8010] [--host 0.0.0.0]
"""
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "my_agent"))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "api.app:app",
        host="0.0.0.0",
        port=8010,
        reload=True,
        reload_dirs=[os.path.join(os.path.dirname(__file__), "my_agent", "api")],
    )
