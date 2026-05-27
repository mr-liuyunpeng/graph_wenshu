# Emoji 替换映射
import os
import sys

ROOT_PATH = os.path.abspath(os.path.abspath(os.path.dirname(__file__)) + '/../')
print(ROOT_PATH)
EMOJI_MAP = {
    '✅': '[OK]', '❌': '[ERROR]', '⚠️': '[WARN]',
    '📋': '[INFO]', '🔧': '[FIX]', '🚀': '[START]',
    '💡': '[TIP]', '📊': '[DATA]', '📝': '[NOTE]',
    '💎': '[VALUE]', '🔗': '[LINK]', '📍': '[LOC]',
    '🌐': '[NET]', '🤖': '[BOT]', '📈': '[CHART]'
}

def remove_emoji(text: str) -> str:
    """移除文本中的 emoji，避免编码错误"""
    if not isinstance(text, str):
        return text
    for emoji, replacement in EMOJI_MAP.items():
        text = text.replace(emoji, replacement)
    return text


# 安全的打印函数，处理编码问题
def safe_print(*args, **kwargs):
    """安全打印函数，处理 Windows GBK 编码问题"""
    try:
        # 检查控制台编码
        encoding = getattr(sys.stdout, 'encoding', None)
        if encoding and encoding.lower() in ['gbk', 'gb2312', 'cp936']:
            # Windows GBK 编码，替换 emoji
            safe_args = []
            for arg in args:
                if isinstance(arg, str):
                    safe_str = remove_emoji(arg)
                    safe_args.append(safe_str)
                else:
                    safe_args.append(arg)
            print(*safe_args, **kwargs)
        else:
            print(*args, **kwargs)
    except (UnicodeEncodeError, UnicodeDecodeError):
        # 如果仍然出错，移除所有非 ASCII 字符
        safe_args = []
        for arg in args:
            if isinstance(arg, str):
                safe_str = remove_emoji(arg)
                safe_str = safe_str.encode('ascii', errors='ignore').decode('ascii')
                safe_args.append(safe_str)
            else:
                safe_args.append(arg)
        print(*safe_args, **kwargs)


def abspath(r_path):
    path = os.path.abspath(os.path.join(ROOT_PATH, r_path))
    sh_path = '/'.join(path.split('\\'))

    return sh_path


# ============================================================
# 清洗不可 JSON 序列化的对象（Decimal→float/int），供 ADK state 持久化前使用
# ============================================================
from typing import Any
from decimal import Decimal


def sanitize_for_state(obj: Any) -> Any:
    """递归清洗对象，去除 Decimal 等不可 JSON 序列化的类型，供 ADK state 使用。"""
    if isinstance(obj, Decimal):
        return int(obj) if obj == obj.to_integral_value() else float(obj)
    if isinstance(obj, dict):
        return {k: sanitize_for_state(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [sanitize_for_state(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(sanitize_for_state(v) for v in obj)
    return obj
