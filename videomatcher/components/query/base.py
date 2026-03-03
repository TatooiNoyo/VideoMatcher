"""查询分析器基类"""
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional


# 标准情感标签
class Sentiment:
    POSITIVE = "positive"
    NEGATIVE = "negative"
    NEUTRAL = "neutral"


# 标准场景标签
class Scene:
    # 地点场景
    INDOOR = "indoor"
    OUTDOOR = "outdoor"
    OFFICE = "office"
    MEETING_ROOM = "meeting_room"
    STREET = "street"
    NATURE = "nature"
    BEACH = "beach"
    MOUNTAIN = "mountain"
    
    # 场所场景
    HOME = "home"
    CAFE = "cafe"
    RESTAURANT = "restaurant"
    STORE = "store"
    GYM = "gym"
    LIBRARY = "library"
    
    # 活动场景
    MEETING = "meeting"
    PRESENTATION = "presentation"
    INTERVIEW = "interview"
    LECTURE = "lecture"
    SPORTS = "sports"
    CONCERT = "concert"
    
    # 通用场景
    VEHICLE = "vehicle"
    KITCHEN = "kitchen"
    BEDROOM = "bedroom"
    CLASSROOM = "classroom"


# 常用场景列表
AVAILABLE_SCENES = [
    # 地点
    "indoor", "outdoor", "office", "meeting_room", "street", "nature",
    "beach", "mountain", "home", "cafe", "restaurant", "store", "gym",
    "library", "kitchen", "bedroom", "classroom",
    # 活动
    "meeting", "presentation", "interview", "lecture", "sports", "concert",
    # 其他
    "vehicle", "classroom", "stage", "audience", "studio"
]


@dataclass
class QueryAnalysisResult:
    """查询分析结果
    
    包含 LLM 对用户文案的分析结果：
    - original_query: 原始文案
    - topic: 主题标签
    - sentiment: 情感标签
    - scenes: 场景标签列表
    - enhanced_query: 增强后的描述（用于向量匹配）
    """
    original_query: str
    topic: str = ""
    sentiment: str = Sentiment.NEUTRAL
    scenes: List[str] = field(default_factory=list)
    enhanced_query: str = ""
    keywords: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def __post_init__(self):
        if self.scenes is None:
            self.scenes = []
        if self.keywords is None:
            self.keywords = []
        if self.metadata is None:
            self.metadata = {}


class QueryAnalyzer(ABC):
    """查询分析器抽象基类
    
    负责分析用户输入的文案，提取：
    - 情感倾向
    - 场景需求
    - 关键词
    - 增强描述
    """
    
    @abstractmethod
    def analyze(self, query: str) -> QueryAnalysisResult:
        """分析用户查询
        
        Args:
            query: 用户输入的文案
            
        Returns:
            QueryAnalysisResult: 分析结果
        """
        pass
    
    @abstractmethod
    def analyze_sentiment(self, query: str) -> str:
        """分析情感
        
        Args:
            query: 用户输入的文案
            
        Returns:
            情感标签: positive / negative / neutral
        """
        pass
    
    @abstractmethod
    def detect_scenes(self, query: str) -> List[str]:
        """检测场景
        
        Args:
            query: 用户输入的文案
            
        Returns:
            场景标签列表
        """
        pass


class QueryAnalyzerException(Exception):
    """查询分析器相关异常"""
    pass
