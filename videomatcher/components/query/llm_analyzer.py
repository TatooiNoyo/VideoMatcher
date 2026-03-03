"""基于 Qwen 大模型的查询分析器"""
import logging
import os
from typing import List, Tuple
from .base import (
    QueryAnalyzer, 
    QueryAnalysisResult, 
    Sentiment,
    AVAILABLE_SCENES
)


class QwenQueryAnalyzer(QueryAnalyzer):
    """基于 Qwen 大模型的查询分析器
    
    使用阿里云 Qwen 大语言模型分析用户文案，
    通过一次调用同时提取情感和场景信息。
    """
    
    def __init__(self, 
                 model: str = "qwen3-max",
                 api_key: str = ""):
        """初始化 Qwen 查询分析器
        
        Args:
            model: Qwen 模型名称，默认 qwen3-max
            api_key: API 密钥，默认从环境变量 DASHSCOPE_API_KEY 获取
        """
        self.model = model
        self.api_key = api_key or os.getenv("DASHSCOPE_API_KEY", "")
        self.logger = logging.getLogger(self.__class__.__name__)
        
        self._init_client()
    
    def _init_client(self):
        """初始化 dashscope 客户端"""
        try:
            import dashscope
            dashscope.api_key = self.api_key
            self.client = dashscope
            self.logger.info(f"Initialized Qwen client: {self.model}")
        except ImportError:
            self.logger.warning("dashscope not installed")
            self.client = None
    
    def analyze(self, query: str) -> QueryAnalysisResult:
        """分析用户查询
        
        通过一次 LLM 调用同时获取主题、情感和场景。
        
        Args:
            query: 用户输入的文案
            
        Returns:
            QueryAnalysisResult: 分析结果
        """
        # 调用 Qwen 一次获取主题、情感和场景
        topic, sentiment, scenes = self._llm_analyze(query)
        
        return QueryAnalysisResult(
            original_query=query,
            topic=topic,
            sentiment=sentiment,
            scenes=scenes,
            enhanced_query=query,
            keywords=self._extract_keywords(query)
        )
    
    def analyze_sentiment(self, query: str) -> str:
        """分析情感（保留接口兼容）
        
        Args:
            query: 用户输入的文案
            
        Returns:
            情感标签
        """
        _, sentiment, _ = self._llm_analyze(query)
        return sentiment
    
    def detect_scenes(self, query: str) -> List[str]:
        """检测场景（保留接口兼容）
        
        Args:
            query: 用户输入的文案
            
        Returns:
            场景标签列表
        """
        _, _, scenes = self._llm_analyze(query)
        return scenes
    
    def _llm_analyze(self, query: str) -> Tuple[str, str, List[str]]:
        """使用 Qwen 大模型自由形式分析主题、情感和场景
        
        不限制预定义选项，让 LLM 自由分析并返回 JSON 格式结果。
        
        Args:
            query: 用户输入的文案
            
        Returns:
            (主题, 情感, 场景列表)
        """
        if not self.client:
            self.logger.warning("dashscope not available, return empty topic, neutral and empty scenes")
            return "", Sentiment.NEUTRAL, []
        
        prompt = f"""你是一个视频搜索意图分析助手。请深度分析用户的搜索查询。

用户查询：{query}

请以 JSON 格式返回分析结果，包含以下字段：
- 主题：用简短的中文描述用户想找什么类型的视频（如"工作汇报演讲"、"美食制作教程"等）
- 情感：用户的情感倾向（positive/negative/neutral）
- 场景：相关使用场景列表（如"公司会议"、"社交媒体"、"婚礼现场"等）
- 关键词：提取的核心关键词
- 意图：用户的搜索目的（如"找参考素材"、"找灵感"、"直接使用"等）

要求：
1. JSON 必须是合法的 Python dict 格式
2. 主题应该是自由的描述性文本，不限制预定义选项
3. 场景应该是语义相关的，可以是任意合理的场景描述
4. 直接返回 JSON，不要任何解释或额外内容

示例输出：
{{"主题": "工作汇报演讲视频", "情感": "positive", "场景": ["公司会议", "PPT演示", "正式场合"], "关键词": ["汇报", "演讲", "正式"], "意图": "找参考素材"}}
"""

        try:
            response = self.client.Generation.call(
                model=self.model,
                prompt=prompt,
                result_format='message'
            )
            
            if response.status_code == 200:
                content = response.output.choices[0].message.content.strip()
                self.logger.info(f"LLM response: {content[:200]}...")
                return self._parse_response(content)
            else:
                self.logger.warning(f"LLM API error: {response.status_code} - {response.code if hasattr(response, 'code') else 'unknown'}")
            
        except Exception as e:
            self.logger.warning(f"LLM analysis failed: {e}")
        
        return "", Sentiment.NEUTRAL, []
    
    def _parse_response(self, content: str) -> Tuple[str, str, List[str]]:
        """解析 LLM 返回的 JSON 内容
        
        Args:
            content: LLM 返回的 JSON 内容
            
        Returns:
            (主题, 情感, 场景列表)
        """
        import json
        
        content = content.strip()
        
        # 尝试解析 JSON
        try:
            # 尝试直接解析
            data = json.loads(content)
        except json.JSONDecodeError:
            # 如果失败，尝试提取 JSON 部分
            # 查找第一个 { 和最后一个 }
            start = content.find('{')
            end = content.rfind('}')
            if start != -1 and end != -1 and end > start:
                json_str = content[start:end+1]
                try:
                    data = json.loads(json_str)
                except json.JSONDecodeError:
                    self.logger.warning(f"Failed to parse JSON: {content}")
                    return "", Sentiment.NEUTRAL, []
            else:
                self.logger.warning(f"No JSON found in response: {content}")
                return "", Sentiment.NEUTRAL, []
        
        # 解析主题
        topic = data.get("主题", "") or data.get("topic", "") or ""
        
        # 解析情感
        sentiment_str = (data.get("情感", "") or data.get("sentiment", "")).lower()
        sentiment = Sentiment.NEUTRAL
        if "positive" in sentiment_str or "积极" in sentiment_str:
            sentiment = Sentiment.POSITIVE
        elif "negative" in sentiment_str or "消极" in sentiment_str:
            sentiment = Sentiment.NEGATIVE
        
        # 解析场景（可能是列表或逗号分隔的字符串）
        scenes = []
        scenes_data = data.get("场景", []) or data.get("scenes", [])
        
        if isinstance(scenes_data, list):
            scenes = scenes_data
        elif isinstance(scenes_data, str):
            # 逗号分隔的字符串
            scenes = [s.strip() for s in scenes_data.split(",")]
        
        # 过滤空场景
        scenes = [s for s in scenes if s][:5]  # 最多5个
        
        return topic, sentiment, scenes
    
    def _extract_keywords(self, query: str) -> List[str]:
        """提取关键词
        
        Args:
            query: 用户输入的文案
            
        Returns:
            关键词列表
        """
        # 停用词列表
        stopwords = {
            # 中文停用词
            "的", "了", "在", "是", "我", "有", "和", "就", "不", "人",
            "都", "一", "一个", "上", "也", "很", "到", "说", "要", "去",
            "你", "他", "她", "它", "们", "这", "那", "里", "为", "与",
            "可以", "需要", "想要", "什么", "怎么", "如何",
            # 英文停用词
            "the", "a", "an", "is", "are", "in", "on", "at", "to",
            "for", "of", "with", "by", "and", "or", "but", "if",
            "this", "that", "it", "we", "you", "he", "she", "they"
        }
        
        # 简单分词
        words = query.replace(",", " ").replace(".", " ").replace("!", " ").replace("?", " ").split()
        
        # 过滤停用词和短词
        keywords = [w for w in words if w.lower() not in stopwords and len(w) > 1]
        
        return keywords[:10]
