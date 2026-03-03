"""视频解析器基类"""
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional
import numpy as np


@dataclass
class VideoAnalysisResult:
    """视频分析结果
    
    包含视频解析后的所有信息：
    - embedding: 视频向量表示
    - sentiment: 视频情感
    - scenes: 场景标签列表
    - 原始特征数据
    """
    video_id: str
    description: str
    video_embedding: Optional[np.ndarray]
    description_embedding: Optional[np.ndarray]
    sentiment_embedding: Optional[np.ndarray]
    scenes_embedding: Optional[np.ndarray]
    sentiment: str  # positive / negative / neutral
    scenes: List[str] = field(default_factory=list)
    key_frames: List[np.ndarray] = field(default_factory=list)
    audio_text: Optional[str] = None
    ocr_text: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        """验证数据有效性"""
        if self.scenes is None:
            self.scenes = []
        if self.key_frames is None:
            self.key_frames = []
        if self.metadata is None:
            self.metadata = {}


class VideoParser(ABC):
    """视频解析器抽象基类
    
    负责解析视频内容，提取：
    - 情感分析
    - 场景识别
    - 向量表示
    - 文本信息（OCR、语音）
    
    仅定义接口，具体实现由用户提供。
    """

    @abstractmethod
    def parse(self, video_path: str) -> VideoAnalysisResult:
        """解析视频文件
        
        Args:
            video_path: 视频文件路径或URL
            
        Returns:
            VideoAnalysisResult: 包含情感、场景、向量等分析结果
        """
        pass

    @abstractmethod
    def extract_embedding(self, context: dict, video_path: str) -> np.ndarray:
        """提取视频向量
        
        Args:
            video_path: 视频文件路径或URL
            
        Returns:
            视频向量表示
        """
        pass

    @abstractmethod
    def analyze_sentiment(self, video_path: str) -> str:
        """分析视频情感
        
        Args:
            video_path: 视频文件路径或URL
            
        Returns:
            情感标签: positive / negative / neutral
        """
        pass

    @abstractmethod
    def detect_scenes(self, video_path: str) -> List[str]:
        """检测视频场景
        
        Args:
            video_path: 视频文件路径或URL
            
        Returns:
            场景标签列表
        """
        pass


class VideoParserException(Exception):
    """视频解析器相关异常"""
    pass
