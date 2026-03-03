"""分段器基类"""
from abc import ABC, abstractmethod
from typing import List
from ...core.models import VideoDocument, VideoSegment


class Segmenter(ABC):
    """分段器抽象基类"""
    
    @abstractmethod
    def segment(self, video_doc: VideoDocument) -> List[VideoSegment]:
        """对视频文档进行分段"""
        pass


class SegmenterException(Exception):
    """分段器相关异常"""
    pass