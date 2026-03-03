"""
VideoMatcher 重构后主模块
"""

#核数据模型
from .core.models import (
    VideoDocument, VideoSegment, VideoMetadata,
    SearchRequest, SearchResult, VideoResult, SegmentHit,
    IndexStats, VideoStatus
)

#视频源接口
from .components.video_source.core import (
    VideoSourceInterface, VideoSourceFactory,
    VideoMetadata as VideoSourceMetadata,  # 重命名避免冲突
    VideoSegment as VideoSourceSegment
)

#存储接口
from .components.storage.core import (
    StorageInterface, StorageFactory,
    StorageConfig, StorageMetadata, StorageType, StorageCapability
)

#器组件
from .components.embedder.base import Embedder
from .components.embedder.qwen_embedder import QwenMultimodalEmbedder

# 分段器组件
from .components.segmenter.base import Segmenter
from .components.segmenter.time_segmenter import TimeSegmenter

__version__ = "2.0.0"
__author__ = "VideoMatcher Team"

__all__ = [
    #核心数据模型
    "VideoDocument", "VideoSegment", "VideoMetadata",
    "SearchRequest", "SearchResult", "VideoResult", "SegmentHit",
    "IndexStats", "VideoStatus",
    
    #视频源接口
    "VideoSourceInterface", "VideoSourceFactory",
    "VideoSourceMetadata", "VideoSourceSegment",
    
    #存储接口
    "StorageInterface", "StorageFactory",
    "StorageConfig", "StorageMetadata", "StorageType", "StorageCapability",
    
    #器组件
    "Embedder", "QwenMultimodalEmbedder",
    
    # 分段器组件
    "Segmenter", "TimeSegmenter",
]
