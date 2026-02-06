"""
LLM 服务工具
支持 OpenAI 兼容接口的大模型调用
"""

import asyncio
import json
import re
from typing import Any, Dict, List, Optional
import aiohttp
import logging

from config.conf import setting, Settings

logger = logging.getLogger(__name__)


class LLMService:
    """
    LLM 大模型服务
    支持 OpenAI 兼容接口 (如本地部署的 qwen、ollama 等)
    """
    
    def __init__(self, config: Dict[str, Any] = {}):
        """
        初始化 LLM 服务
        
        Args:
            config: 配置字典，包含:
                - base_url: API 基础地址 (默认从 settings 获取)
                - model: 模型名称 (默认从 settings 获取)
                - api_key: API 密钥 (默认从 settings 获取)
                - temperature: 温度参数 (默认从 settings 获取)
                - max_tokens: 最大 token 数 (默认从 settings 获取)
        """
        config = config or {}
        self.base_url = config.get("base_url", setting.LLM_BASE_URL)
        self.model = config.get("model", setting.DEFAULT_MODEL)
        self.api_key = config.get("api_key", setting.DEFAULT_LLM_API_KEY)
        self.temperature = config.get("temperature", setting.DEFAULT_LLM_TEMPERATURE)
        self.max_tokens = config.get("max_tokens", setting.DEFAULT_LLM_MAX_TOKENS)
        
        # 确保 base_url 不以 / 结尾
        self.base_url = self.base_url.rstrip("/")
        
        logger.info(f"LLMService 初始化: base_url={self.base_url}, model={self.model}")
    
    def _get_headers(self) -> Dict[str, str]:
        """获取请求头"""
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers
    
    async def chat(
        self,
        messages: List[Dict[str, str]],
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> str:
        """
        调用 Chat Completion API
        
        Args:
            messages: 消息列表 [{"role": "system/user/assistant", "content": "..."}]
            temperature: 温度参数 (可选，覆盖默认值)
            max_tokens: 最大 token 数 (可选，覆盖默认值)
            
        Returns:
            模型生成的回复文本
        """
        url = f"{self.base_url}/chat/completions"
        
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature if temperature is not None else self.temperature,
            "max_tokens": max_tokens if max_tokens is not None else self.max_tokens,
        }
        
        # 阿里云 DashScope qwen3 模型需要关闭 thinking 模式（非流式调用）
        if "dashscope" in self.base_url or "qwen3" in self.model.lower():
            payload["enable_thinking"] = False
        
        logger.debug(f"LLM 请求: {url}, model={self.model}")
        
        async with aiohttp.ClientSession() as session:
            async with session.post(
                url,
                headers=self._get_headers(),
                json=payload,
                timeout=aiohttp.ClientTimeout(total=120),  # LLM 可能需要更长时间
            ) as response:
                if response.status != 200:
                    error_text = await response.text()
                    logger.error(f"LLM API 错误 ({response.status}): {error_text}")
                    raise Exception(f"LLM API 错误 ({response.status}): {error_text}")
                
                result = await response.json()
                
                # 解析响应
                choices = result.get("choices", [])
                if not choices:
                    raise Exception("LLM 返回空响应")
                
                content = choices[0].get("message", {}).get("content", "")
                logger.debug(f"LLM 响应长度: {len(content)} 字符")
                
                return content
    
    async def generate_with_system_prompt(
        self,
        system_prompt: str,
        user_message: str,
        temperature: Optional[float] = None,
    ) -> str:
        """
        使用系统提示词生成回复
        
        Args:
            system_prompt: 系统提示词
            user_message: 用户消息
            temperature: 温度参数
            
        Returns:
            模型生成的回复
        """
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message},
        ]
        return await self.chat(messages, temperature=temperature)
    
    async def generate_json(
        self,
        system_prompt: str,
        user_message: str,
        temperature: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        生成 JSON 格式的回复
        
        Args:
            system_prompt: 系统提示词 (需要指示输出 JSON)
            user_message: 用户消息
            temperature: 温度参数
            
        Returns:
            解析后的 JSON 字典
        """
        response = await self.generate_with_system_prompt(
            system_prompt, user_message, temperature
        )
        
        # 尝试提取 JSON
        json_str = self._extract_json(response)
        
        try:
            return json.loads(json_str)
        except json.JSONDecodeError as e:
            logger.warning(f"JSON 解析失败: {e}, 原始响应: {response[:200]}")
            # 返回原始内容作为 fallback
            return {"raw_response": response, "parse_error": str(e)}
    
    def _extract_json(self, text: str) -> str:
        """
        从文本中提取 JSON 字符串
        
        支持提取:
        - ```json ... ``` 代码块
        - { ... } 对象
        """
        # 尝试匹配 ```json ... ``` 代码块
        json_block_pattern = r'```(?:json)?\s*\n?([\s\S]*?)\n?```'
        match = re.search(json_block_pattern, text)
        if match:
            return match.group(1).strip()
        
        # 尝试匹配 { ... } 对象
        brace_pattern = r'\{[\s\S]*\}'
        match = re.search(brace_pattern, text)
        if match:
            return match.group(0)
        
        # 返回原始文本
        return text.strip()


# 全局单例实例
_llm_service_instance = None
_config_hash = None


def create_llm_service(config: Dict[str, Any]) -> LLMService:
    """
    创建 LLM 服务实例（单例模式）
    
    Args:
        config: 配置字典
        
    Returns:
        LLMService 实例
    """
    global _llm_service_instance, _config_hash
    
    # 计算配置的哈希值用于判断是否需要重新创建实例
    config_tuple = tuple(sorted((config or {}).items())) if config else None
    current_config_hash = hash(config_tuple) if config_tuple else None
    
    # 如果实例不存在或配置已更改，则创建新实例
    if _llm_service_instance is None or _config_hash != current_config_hash:
        _llm_service_instance = LLMService(config)
        _config_hash = current_config_hash
    
    return _llm_service_instance
