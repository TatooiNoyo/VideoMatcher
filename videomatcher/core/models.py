"""核心数据模型定义"""
from __future__ import annotations
from typing import List, Optional, Dict, Any
from dataclasses import dataclass, field
from datetime import datetime
import hashlib
from enum import Enum


class VideoStatus(Enum):
    """视频状态枚举"""
    ACTIVE = "active"
    INACTIVE = "inactive"
    PROCESSING = "processing"
    ERROR = "error"


@dataclass
class VideoMetadata:
    """视频元数据结构"""
    video_id: str
    title: str
    description: Optional[str] = None
    duration: Optional[float] = None  #秒
    file_path: Optional[str] = None
    url: Optional[str] = None
    thumbnail_url: Optional[str] = None
    tags: List[str] = None
    status: VideoStatus = VideoStatus.ACTIVE
    created_at: Optional[datetime] = None
    updated_at: Optional[datetime] = None
    
    def __post_init__(self):
        if self.tags is None:
            self.tags = []
        if self.created_at is None:
            self.created_at = datetime.now()
        if self.updated_at is None:
            self.updated_at = datetime.now()


@dataclass
class VideoSegment:
    """视频片段数据结构"""
    segment_id: str
    video_id: str
    start_time: float  # 秒
    end_time: float    # 秒
    text: Optional[str] = None
    embedding: Optional[List[float]] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def __post_init__(self):
        if self.start_time >= self.end_time:
            raise ValueError("start_time must be less than end_time")
    
    @classmethod
    def create_from_time_range(cls, video_id: str, start_time: float, 
                              end_time: float, text: Optional[str] = None) -> 'VideoSegment':
        """根据时间范围创建片段"""
        segment_id = f"{video_id}_{int(start_time)}_{int(end_time)}"
        return cls(
            segment_id=segment_id,
            video_id=video_id,
            start_time=start_time,
            end_time=end_time,
            text=text
        )


@dataclass
class VideoDocument:
    """视频文档数据结构"""
    video_id: str
    file_hash: str
    duration: float  # 秒
    title: str
    description: str = ""
    tags: List[str] = field(default_factory=list)
    segments: List[VideoSegment] = field(default_factory=list)
    created_at: float = field(default_factory=lambda: datetime.now().timestamp())
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    @property
    def segment_count(self) -> int:
        return len(self.segments)
    
    def add_segment(self, segment: VideoSegment):
        """添加片段"""
        if segment.video_id != self.video_id:
            raise ValueError("Segment video_id must match document video_id")
        self.segments.append(segment)
    
    def get_segment_by_id(self, segment_id: str) -> Optional[VideoSegment]:
        """根据ID获取片段"""
        for segment in self.segments:
            if segment.segment_id == segment_id:
                return segment
        return None


@dataclass
class SegmentHit:
    """片段检索命中结果"""
    segment_id: str
    score: float
    start_time: float
    end_time: float
    text: Optional[str] = None
    video_id: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class VideoResult:
    """视频检索结果"""
    video_id: str
    score: float
    title: str
    description: str = ""
    duration: float = 0.0
    sources: List[SegmentHit] = field(default_factory=list)
    tags: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    @property
    def source_count(self) -> int:
        return len(self.sources)


@dataclass
class SearchResult:
    """搜索结果"""
    query: str
    videos: List[VideoResult] = field(default_factory=list)
    total_hits: int = 0
    search_time: float = 0.0  # 搜索耗时(秒)
    
    def __post_init__(self):
        self.total_hits = len(self.videos)


@dataclass
class IndexStats:
    """索引统计信息"""
    total_videos: int = 0
    total_segments: int = 0
    avg_segments_per_video: float = 0.0
    last_updated: float = 0.0
    storage_size: int = 0  # 字节


@dataclass
class SearchRequest:
    """搜索请求"""
    query: str
    top_k: int = 10
    threshold: float = 0.0
    filters: Dict[str, Any] = field(default_factory=dict)
    include_text: bool = True
    rerank: bool = False


# 向量数据库Payload结构
VECTOR_PAYLOAD_SCHEMA = {
    "video_id": "string",
    "segment_id": "string", 
    "start_time": "float",
    "end_time": "float",
    "text": "string?"
}