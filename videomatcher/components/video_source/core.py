"""
视频源核心接口和数据结构
仅定义用户需要实现的接口，具体实现由用户处理
"""

from abc import ABC, abstractmethod
from typing import Iterator, Optional, Dict, Any, List
from dataclasses import dataclass
from datetime import datetime
from enum import Enum


class VideoSourceError(Exception):
    """视频源相关错误"""
    pass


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
    """视频片段结构"""
    segment_id: str
    video_id: str
    start_time: float  #秒
    end_time: float    #秒      content: Optional[str] = None  #片段内容描述
    embedding: Optional[List[float]] = None  #向嵌入
    metadata: Optional[Dict[str, Any]] = None
    
    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}


class VideoSourceInterface(ABC):
    """
   视频源核心接口
    用户需要实现这个接口来提供视频数据
    """
    
    @abstractmethod
    def list_videos(self, limit: Optional[int] = None, offset: int = 0) -> Iterator[VideoMetadata]:
        """
       列出视频
        
        Args:
            limit: 限制返回数量
            offset:量
            
        Returns:
           视频元数据迭代器
        """
        pass
    
    @abstractmethod
    def get_video_by_id(self, video_id: str) -> Optional[VideoMetadata]:
        """
       根据ID获取视频
        
        Args:
            video_id:视频ID
            
        Returns:
           视频元数据，如果不存在返回None
        """
        pass
    
    @abstractmethod
    def get_video_content(self, video_id: str) -> Optional[str]:
        """
        获取视频内容（用于编码）
        
        Args:
            video_id:视频ID
            
        Returns:
           视频内容文本，如果无法获取返回None
        """
        pass
    
    @abstractmethod
    def get_video_path(self, video_id: str) -> Optional[str]:
        """
        获取视频文件路径
        
        Args:
            video_id:视频ID
            
        Returns:
           视频文件路径，如果无法获取返回None
        """
        pass
    
    @abstractmethod
    def search_videos(self, query: str, limit: int = 10) -> List[VideoMetadata]:
        """
       搜索视频
        
        Args:
            query:搜索查询
            limit: 限制返回数量
            
        Returns:
           匹的视频列表
        """
        pass
    
    @abstractmethod
    def get_video_segments(self, video_id: str) -> Iterator[VideoSegment]:
        """
        获取视频片段
        
        Args:
            video_id:视频ID
            
        Returns:
           视频片段迭代器
        """
        pass
    
    def validate_video(self, video: VideoMetadata) -> bool:
        """
       验证视频数据是否有效（可选重写）
        
        Args:
            video:视频元数据
            
        Returns:
            数据是否有效
        """
        return bool(video.video_id and (video.title or video.description))
    
    def get_stats(self) -> Dict[str, Any]:
        """
        获取视频源统计信息（可选实现）
        
        Returns:
           统计信息字典
        """
        return {
            "total_videos": 0,
            "active_videos": 0,
            "status": "unknown"
        }


class VideoSourceFactory:
    """视频源工厂 - 管理用户实现的视频源"""
    
    _source_classes = {}
    
    @classmethod
    def register_source(cls, name: str, source_class: type):
        """
        注册视频源实现
        
        Args:
            name:视频源名称
            source_class:视频源类（必须实现VideoSourceInterface）
        """
        if not issubclass(source_class, VideoSourceInterface):
            raise ValueError("Source class must implement VideoSourceInterface")
        
        cls._source_classes[name] = source_class
    
    @classmethod
    def create_source(cls, name: str, **kwargs) -> VideoSourceInterface:
        """
        创建视频源实例
        
        Args:
            name:视频源名称
            **kwargs: 传递给视频源构造函数的参数
            
        Returns:
           视频源实例
            
        Raises:
            ValueError: 不支持的视频源类型
        """
        if name not in cls._source_classes:
            raise ValueError(f"Unsupported video source: {name}")
        
        source_class = cls._source_classes[name]
        return source_class(**kwargs)
    
    @classmethod
    def get_available_sources(cls) -> List[str]:
        """获取可用视频源列表"""
        return list(cls._source_classes.keys())


# 用户实现示例模板
class UserVideoSourceTemplate(VideoSourceInterface):
    """
    用户视频源实现模板
    用户需要继承此类并实现所有抽象方法
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        初始化视频源
        
        Args:
            config:配置字典，用户可以定义自己的配置项
                例如: {
                    "api_key": "your_api_key",
                    "endpoint": "https://api.example.com",
                    "database_url": "postgresql://user:pass@host/db"
                }
        """
        self.config = config
        self._initialize_source()
    
    def _initialize_source(self):
        """用户初始化逻辑"""
        # 用户在这里实现初始化逻辑
        # 例如：建立数据库连接、API客户端初始化等
        pass
    
    def list_videos(self, limit: Optional[int] = None, offset: int = 0) -> Iterator[VideoMetadata]:
        """
        用户实现视频列表逻辑
        """
        # 用户需要实现具体的视频列表逻辑
        # 例如：从数据库查询、调用API等
        raise NotImplementedError("User must implement list_videos method")
    
    def get_video_by_id(self, video_id: str) -> Optional[VideoMetadata]:
        """
        用户实现根据ID获取视频逻辑
        """
        # 用户需要实现具体的获取逻辑
        raise NotImplementedError("User must implement get_video_by_id method")
    
    def get_video_content(self, video_id: str) -> Optional[str]:
        """
        用户实现获取视频内容逻辑
        """
        # 用户需要实现具体的获取视频内容逻辑
        #可以是OCR文本、语音转文字、字幕等
        raise NotImplementedError("User must implement get_video_content method")
    
    def get_video_path(self, video_id: str) -> Optional[str]:
        """
        用户实现获取视频路径逻辑
        """
        # 用户需要实现具体的获取视频路径逻辑
        # 返回视频文件的本地路径或可访问的URL
        raise NotImplementedError("User must implement get_video_path method")
    
    def search_videos(self, query: str, limit: int = 10) -> List[VideoMetadata]:
        """
        用户实现搜索逻辑
        """
        # 用户需要实现具体的搜索逻辑
        #可以使用数据库查询、全文搜索、向量搜索等
        raise NotImplementedError("User must implement search_videos method")
    
    def get_video_segments(self, video_id: str) -> Iterator[VideoSegment]:
        """
        用户实现获取视频片段逻辑
        """
        # 用户需要实现具体的片段分割逻辑
        #可以基于时间窗口、场景变化、内容分析等
        raise NotImplementedError("User must implement get_video_segments method")


#视频源实现示例

class DatabaseVideoSource(UserVideoSourceTemplate):
    """数据库视频源示例"""
    
    def _initialize_source(self):
        """初始化数据库连接"""
        # 用户实现数据库连接逻辑
        # 例如: self.db_connection = create_connection(self.config['database_url'])
        pass
    
    def list_videos(self, limit: Optional[int] = None, offset: int = 0) -> Iterator[VideoMetadata]:
        """从数据库获取视频列表"""
        # 用户实现具体的数据库查询逻辑
        # 例如: SELECT * FROM videos LIMIT {limit} OFFSET {offset}
        pass
    
    def get_video_by_id(self, video_id: str) -> Optional[VideoMetadata]:
        """从数据库获取特定视频"""
        # 用户实现具体的数据库查询逻辑
        # 例如: SELECT * FROM videos WHERE video_id = %s
        pass


class APIVideoSource(UserVideoSourceTemplate):
    """API视频源示例"""
    
    def _initialize_source(self):
        """初始化API客户端"""
        # 用户实现API客户端初始化
        # 例如: self.api_client = APIClient(self.config['api_key'])
        pass
    
    def list_videos(self, limit: Optional[int] = None, offset: int = 0) -> Iterator[VideoMetadata]:
        """调用API获取视频列表"""
        # 用户实现具体的API调用逻辑
        # 例如: self.api_client.get('/videos', params={'limit': limit, 'offset': offset})
        pass


class FileSystemVideoSource(UserVideoSourceTemplate):
    """文件系统视频源示例"""
    
    def _initialize_source(self):
        """初始化文件系统路径"""
        self.base_path = self.config.get('base_path', './videos')
        # 用户可以添加其他初始化逻辑
        pass
    
    def list_videos(self, limit: Optional[int] = None, offset: int = 0) -> Iterator[VideoMetadata]:
        """扫描文件系统获取视频列表"""
        # 用户实现文件系统扫描逻辑
        # 例如:目录，读取文件元数据等
        pass


# 注册内置示例
def register_builtin_video_sources():
    """注册内置视频源示例"""
    try:
        VideoSourceFactory.register_source("database", DatabaseVideoSource)
        VideoSourceFactory.register_source("api", APIVideoSource)
        VideoSourceFactory.register_source("filesystem", FileSystemVideoSource)
    except Exception as e:
        print(f"Warning: Failed to register built-in video sources: {e}")


# 在模块导入时注册示例
register_builtin_video_sources()