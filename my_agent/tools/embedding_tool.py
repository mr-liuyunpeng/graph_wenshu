"""
Embedding 服务工具
支持本地部署的 OpenAI 兼容接口和云端 API
"""

import asyncio
from typing import Any, Dict, List, Optional, Union
import aiohttp
import json

from config.conf import setting
from utility import logger

DEFAULT_EMBEDDING_BASE_URL=setting.DEFAULT_EMBEDDING_BASE_URL
DEFAULT_EMBEDDING_MODEL=setting.DEFAULT_EMBEDDING_MODEL
DEFAULT_EMBEDDING_DIMENSION=setting.DEFAULT_EMBEDDING_DIMENSION
DEFAULT_EMBEDDING_KEY=setting.DEFAULT_EMBEDDING_KEY
class EmbeddingService:
    """
    Embedding 服务
    支持本地 OpenAI 兼容接口 (如 qwen3-embedding)
    """
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """
        初始化 Embedding 服务
        
        Args:
            config: 配置字典，包含:
                - base_url: API 基础地址
                - model: 模型名称
                - api_key: API 密钥 (可选，本地服务通常不需要)
                - dimension: 向量维度
        """
        config = config or {}
        self.base_url = config.get("base_url", DEFAULT_EMBEDDING_BASE_URL)
        self.model = config.get("model", DEFAULT_EMBEDDING_MODEL)
        self.api_key = config.get("api_key", DEFAULT_EMBEDDING_KEY)
        self.dimension = config.get("dimension", DEFAULT_EMBEDDING_DIMENSION)
        
        # 确保 base_url 不以 / 结尾
        self.base_url = self.base_url.rstrip("/")
        
    def _get_headers(self) -> Dict[str, str]:
        """获取请求头"""
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers
    
    async def embed_text(self, text: str) -> List[float]:
        """
        获取单个文本的 embedding 向量
        
        Args:
            text: 输入文本
            
        Returns:
            embedding 向量列表
        """
        embeddings = await self.embed_texts([text])
        return embeddings[0] if embeddings else []
    
    async def embed_texts(self, texts: List[str]) -> List[List[float]]:
        """
        批量获取文本的 embedding 向量
        
        Args:
            texts: 输入文本列表
            
        Returns:
            embedding 向量列表的列表
        """
        url = f"{self.base_url}/embeddings"
        logger.info(
            f"========请求 Embedding API: URL={url}, Model={self.model}, Texts Count={len(texts)}"
        )
        payload = {
            "model": self.model,
            "input": texts,
        }
        
        async with aiohttp.ClientSession() as session:
            async with session.post(
                url, 
                headers=self._get_headers(),
                json=payload,
                timeout=aiohttp.ClientTimeout(total=60),
            ) as response:
                if response.status != 200:
                    error_text = await response.text()
                    raise Exception(f"Embedding API 错误 ({response.status}): {error_text}")
                
                result = await response.json()
                
                # 解析响应，按 index 排序返回
                embeddings_data = result.get("data", [])
                embeddings_data.sort(key=lambda x: x.get("index", 0))
                
                return [item.get("embedding", []) for item in embeddings_data]
    
    def embed_text_sync(self, text: str) -> List[float]:
        """
        同步方式获取单个文本的 embedding 向量
        
        Args:
            text: 输入文本
            
        Returns:
            embedding 向量列表
        """
        return asyncio.run(self.embed_text(text))
    
    def embed_texts_sync(self, texts: List[str]) -> List[List[float]]:
        """
        同步方式批量获取文本的 embedding 向量
        
        Args:
            texts: 输入文本列表
            
        Returns:
            embedding 向量列表的列表
        """
        return asyncio.run(self.embed_texts(texts))


# 实例缓存字典，用于单例模式
_embedding_service_cache = {}


def _get_config_key(config: Optional[Dict[str, Any]] = None) -> str:
    """
    将配置字典转换为缓存键
    
    Args:
        config: 配置字典
        
    Returns:
        字符串形式的缓存键
    """
    if config is None:
        return "default"
    
    # 对配置进行规范化处理，确保相同的配置产生相同的键
    normalized_config = {}
    for key in sorted(config.keys()):
        value = config[key]
        if value is not None:
            normalized_config[key] = value
    
    # 使用 JSON 字符串作为键
    return json.dumps(normalized_config, sort_keys=True)


# 创建默认实例的工厂函数（单例模式）
def create_embedding_service(config: Optional[Dict[str, Any]] = None) -> EmbeddingService:
    """
    创建 Embedding 服务实例（单例模式）
    
    对于相同的配置，返回相同的实例。
    
    Args:
        config: 配置字典
        
    Returns:
        EmbeddingService 实例
    """
    config_key = _get_config_key(config)
    
    if config_key not in _embedding_service_cache:
        _embedding_service_cache[config_key] = EmbeddingService(config)
    
    return _embedding_service_cache[config_key]


# 便捷函数：直接使用默认配置获取 embedding
async def get_embedding(text: str, config: Optional[Dict[str, Any]] = None) -> List[float]:
    """
    便捷函数：获取单个文本的 embedding
    
    Args:
        text: 输入文本
        config: 可选配置
        
    Returns:
        embedding 向量
    """
    service = create_embedding_service(config)
    return await service.embed_text(text)


async def get_embeddings(texts: List[str], config: Optional[Dict[str, Any]] = None) -> List[List[float]]:
    """
    便捷函数：批量获取文本的 embedding
    
    Args:
        texts: 输入文本列表
        config: 可选配置
        
    Returns:
        embedding 向量列表
    """
    service = create_embedding_service(config)
    return await service.embed_texts(texts)
