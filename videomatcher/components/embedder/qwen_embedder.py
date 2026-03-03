"""文本嵌入器实现"""
from typing import List, Union, Any, Optional

import numpy as np
from numpy import ndarray, dtype

from .base import Embedder, EmbedderException


class QwenMultimodalEmbedder(Embedder):
    """Qwen3 多模态嵌入器
    
    使用阿里云 Qwen3 多模态模型生成文本和图像嵌入。
    
    支持的输入类型：
    - 纯文本
    - 图像 URL
    - 图像本地路径
    - 文本+图像组合
    
    使用方式：
        embedder = QwenMultimodalEmbedder(
            model="qwen2.5-embed-7b-instruct",  # 或 qwen2.5-embed-7b
            api_key="your-api-key"
        )
        
        # 文本嵌入
        text_embeddings = embedder.encode(["hello world", "你好世界"])
        
        # 图像嵌入
        image_embeddings = embedder.encode(["https://example.com/image.jpg"])
        
        # 混合嵌入
        mixed_embeddings = embedder.encode([
            {"text": "图片描述", "image": "https://example.com/image.jpg", "video": "https://example.com/image.mp4"},
            {"text": "另一段文本"}
        ])
    """

    def __init__(
            self,
            model: str = "qwen3-vl-embedding",
            api_key: str = "",
            dimensions: int = 2560,
            truncate: bool = True
    ):
        """
        初始化 Qwen 多模态嵌入器
        
        Args:
            model: Qwen 嵌入模型名称
            api_key: API 密钥，默认从环境变量 DASHSCOPE_API_KEY 获取
            dimensions: 输出向量维度，默认 1024
            truncate: 是否截断输入，默认 True
        """
        import os
        self.model = model
        self.api_key = api_key or os.getenv("DASHSCOPE_API_KEY", "")
        self.dimensions = dimensions
        self.truncate = truncate
        self._client = None

        self._init_client()

    def _init_client(self):
        """初始化 dashscope 客户端"""
        try:
            import dashscope
            dashscope.api_key = self.api_key
            self._client = dashscope
        except ImportError:
            raise EmbedderException("dashscope not installed. Install with: pip install dashscope")

    def encode(
            self,
            inputs: Union[str, List[str], List[dict]]
    ) -> List[List[float]]:
        """
        将文本/图像编码为向量
        
        Args:
            inputs: 输入数据，可以是：
                - str: 单个文本
                - List[str]: 文本列表
                - dict: 单个文本+图像+视频组合 {"text": str, "image": str, "video": str}
                - List[dict]: 文本+图像组合列表
        
        Returns:
            向量表示列表
        """
        if not inputs:
            return []

        # 统一转换为列表格式
        if isinstance(inputs, str):
            inputs = [inputs]
        elif isinstance(inputs, dict):
            inputs = [inputs]

        # 构建 API 请求格式
        formatted_inputs = []
        for item in inputs:
            if isinstance(item, str):
                # 纯文本
                formatted_inputs.append({"text": item})
            elif isinstance(item, dict):
                # 文本+图像组合
                formatted_input = {}
                if "text" in item:
                    formatted_input["text"] = item["text"]
                if "image" in item:
                    formatted_input["image"] = item["image"]
                if "video" in item:
                    formatted_input["video"] = item["video"]
                formatted_inputs.append(formatted_input)

        try:
            response = self._client.MultiModalEmbedding.call(
                model=self.model,
                input=formatted_inputs,
                dimensions=self.dimensions,
                truncate=self.truncate
            )

            if response.status_code == 200:
                embeddings = []
                for item in response.output["embeddings"]:
                    embeddings.append(item["embedding"])
                return embeddings
            else:
                raise EmbedderException(
                    f"API call failed: {response.code} - {response.message}"
                )

        except Exception as e:
            raise EmbedderException(f"Failed to encode: {str(e)}")

    def encode_text(self, texts: List[str]) -> Optional[np.ndarray]:
        """
        纯文本嵌入
        
        Args:
            texts: 文本列表
            
        Returns:
            向量列表
        """
        embeddings = self.encode(texts)

        if embeddings and len(embeddings) > 0:
            return np.array(embeddings[0])

        return None

    def encode_image(self, images: List[str]) -> List[List[float]]:
        """
        图像嵌入
        
        Args:
            images: 图像 URL 或本地路径列表
            
        Returns:
            向量列表
        """
        return self.encode([{"image": image} for image in images])

    def encode_mixed(
            self,
            items: List[dict]
    ) -> List[List[float]]:
        """
        混合嵌入（文本+图像+视频）
        
        Args:
            items: [{"text": str, "image": str, "video": str}, ...]
            
        Returns:
            向量列表
        """
        return self.encode(items)

    def get_embedding_dim(self) -> int:
        """获取嵌入向量维度"""
        return self.dimensions
