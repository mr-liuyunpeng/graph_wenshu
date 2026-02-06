# -*- coding: utf-8 -*-
"""
@version: 1.0
@author: liuyunpeng
@Mail: liuyunpeng@richinfo.cn
@Software:PyCharm
@file: run_adk.py
@time:2025/12/29 18:10
"""

import subprocess
import sys
import os

if __name__ == "__main__":
    # 确保在项目根目录运行
    os.chdir(os.path.dirname(os.path.abspath(__file__)))

    # 调用 adk web .
    result = subprocess.run([
        # sys.executable, "-m", "google.adk.cli", "web", "."
        sys.executable, "-m", "google.adk.cli", "run", "my_agent"
    ], cwd=".")

    sys.exit(result.returncode)
