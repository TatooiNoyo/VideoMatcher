"""嵌入器基类"""
from abc import ABC, abstractmethod
from typing import List, Union, Protocol, TYPE_CHECKING
import numpy as np
from ...core.models import VideoSegment, VideoDocument

# 避免循环导入
if TYPE_CHECKING:
    from ..parser.base import VideoAnalysisResult


class Embedder(ABC):
    """嵌入器抽象基类"""

    @abstractmethod
    def encode(self, texts: List[str]) -> List[List[float]]:
        """
        将文本编码为向量
        
        Args:
            texts: 输入文本列表
            
        Returns:
            向量表示列表
        """
        pass

    @abstractmethod
    def get_embedding_dim(self) -> int:
        """获取嵌入向量维度"""
        pass

    def encode_single(self, text: str) -> List[float]:
        """编码单个文本"""
        return self.encode([text])[0]




class EmbedderException(Exception):
    """嵌入器相关异常"""
    pass
