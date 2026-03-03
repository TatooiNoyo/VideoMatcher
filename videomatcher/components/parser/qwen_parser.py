"""视频解析器实现"""
import logging
from typing import List, Dict, Any, Optional
import numpy as np
import hashlib

from .base import VideoParser, VideoAnalysisResult, VideoParserException
from ..embedder import QwenMultimodalEmbedder


class QwenVideoParser(VideoParser):
    """使用 Qwen3-VL 的视频解析器
    
    基于阿里云 Qwen3-VL 模型进行视频解析。
    """

    def __init__(self, model_name: str = "qwen3-vl-embedding",
                 api_key: str = ""):
        """初始化
        
        Args:
            model_name: Qwen 模型名称
            api_key: API 密钥
        """
        import os
        self.model_name = model_name
        self.api_key = api_key or os.getenv("DASHSCOPE_API_KEY")
        self.logger = logging.getLogger(self.__class__.__name__)

        # 初始化 Qwen 多模态嵌入器
        self._embedder = QwenMultimodalEmbedder(
            model=self.model_name,
            api_key=self.api_key,
            dimensions=2560
        )

    def parse(self, video_path: str) -> VideoAnalysisResult:
        """使用 Qwen3-VL 解析视频"""
        video_id = self._generate_video_id(video_path)

        # Qwen3-VL 本身不直接提供情感和场景
        # 可以结合其他模型或规则进行分析
        result = self.analyze_video_with_qwen_vl(video_path)
        sentiment = result.get("sentiment")
        scenes = result.get("scenes")
        description = result.get("description")

        video_embedding = self.extract_embedding(result, video_path)
        description_embedding = self._embedder.encode_text([description])
        sentiment_embedding = self._embedder.encode_text([sentiment])
        return VideoAnalysisResult(
            video_id=video_id,
            video_embedding=video_embedding,
            description=description,
            description_embedding=description_embedding,
            sentiment=sentiment,
            sentiment_embedding=sentiment_embedding,
            scenes=scenes,
            scenes_embedding=None,
            metadata={'model': self.model_name}
        )

    def extract_embedding(self, context: dict, video_path: str) -> Optional[np.ndarray]:
        """使用 QwenMultimodalEmbedder 提取向量, 默认2560维度"""
        try:
            import os
            video_path = os.path.abspath(video_path)
            description = context.get("description", "")

            # 使用 QwenMultimodalEmbedder 进行向量化
            embeddings = self._embedder.encode([
                {"video": video_path},
                {"text": f"视频描述: {description}"}
            ])

            if embeddings and len(embeddings) > 0:
                return np.array(embeddings[0])

            self.logger.warning("Embedder 返回空结果")
            return None

        except Exception as e:
            self.logger.error(f"提取向量失败: {str(e)}")
            return None

    def analyze_video_with_qwen_vl(self, video_path: str) -> dict:
        """
        使用Qwen-VL模型分析视频并返回情感和场景信息

        Args:
            video_path:视频文件路径

        Returns:
           包含情感和场景信息的字典
        """
        try:
            from http import HTTPStatus
            import dashscope
            import os

            # 构建输入
            video_path = os.path.abspath(video_path)
            video_input = f"file://{video_path}"

            # 分析提示，改为自由形式分析，不限制预定义选项
            analysis_prompt = (
                "你是一个视频内容分析助手。请深度分析这个视频的内容。\n\n"
                "请以JSON格式返回分析结果，包含以下字段：\n"
                "- description：详细描述视频内容（场景、人物、动作等）\n"
                "- topic：用简短的中文描述视频主题（如\"工作汇报演讲\"、\"美食制作教程\"等）\n"
                "- sentiment：视频传达的情感倾向（positive/negative/neutral）\n"
                "- scenes：相关使用场景列表（如\"公司会议\"、\"社交媒体\"、\"婚礼现场\"等）\n"
                "- keywords：提取的核心关键词\n"
                "- intent：视频的主要用途（如\"商业展示\"、\"教学培训\"、\"娱乐分享\"等）\n\n"
                "要求：\n"
                "1. JSON 必须是合法的 Python dict 格式\n"
                "2. 主题应该是自由的描述性文本，不限制预定义选项\n"
                "3. 场景应该是语义相关的，可以是任意合理的场景描述\n"
                "4. 直接返回 JSON，不要任何解释或额外内容\n\n"
                "示例输出：\n"
                "{\"description\": \"一个人在办公室进行工作汇报演讲\", \"topic\": \"工作汇报演讲视频\", \"sentiment\": \"positive\", \"scenes\": [\"公司会议\", \"PPT演示\", \"正式场合\"], \"keywords\": [\"汇报\", \"演讲\", \"办公室\"], \"intent\": \"商业展示\"}"
            )

            input_data = [
                {"video": video_input},
                {"text": analysis_prompt}
            ]

            resp = dashscope.MultiModalConversation.call(
                api_key=self.api_key,
                model="qwen-vl-max",
                messages=[
                    {
                        "role": "user",
                        "content": input_data
                    }
                ],
                response_format={"type": "json_object"}
            )

            if resp.status_code == HTTPStatus.OK:
                if hasattr(resp, 'output') and resp.output and 'choices' in resp.output:
                    choices = resp.output['choices']
                    if choices and len(choices) > 0:
                        content = choices[0]['message']['content'][0]['text']

                        try:
                            import json
                            import re

                            # 提取JSON部分
                            json_match = re.search(r'\{.*\}', content, re.DOTALL)
                            if json_match:
                                json_str = json_match.group()
                                result = json.loads(json_str)

                                # 确返回保返回格式正确
                                return {
                                    "description": result.get("description", ""),
                                    "sentiment": result.get("sentiment", "neutral"),
                                    "scenes": result.get("scenes", ["unknown"])
                                }
                        except Exception as e:
                            self.logger.warning(f"JSON解析失败: {str(e)}")

            # 返回默认值
            return {"description": "", "sentiment": "neutral", "scenes": ["unknown"]}

        except Exception as e:
            self.logger.error(f"视频分析失败: {str(e)}")
            return {"description": "", "sentiment": "neutral", "scenes": ["unknown"]}

    def analyze_sentiment(self, video_path: str) -> str:
        """分析情感（需要结合其他模型）"""
        # QwenVideoParser使用 analyze_video_with_qwen_vl 方法进行综合分析
        return "neutral"

    def detect_scenes(self, video_path: str) -> List[str]:
        """检测场景（需要结合其他模型）"""
        # QwenVideoParser使用 analyze_video_with_qwen_vl 方法进行综合分析
        return ["unknown"]

    def _generate_video_id(self, video_path: str) -> str:
        """生成视频ID - 基于文件内容的哈希值
        
        Args:
            video_path: 视频文件路径
            
        Returns:
            视频ID（SHA256哈希值）
        """
        import hashlib

        # 计算文件内容的哈希值
        sha256_hash = hashlib.sha256()

        # 以二进制方式读取文件，分块计算哈希
        with open(video_path, "rb") as f:
            # 读取文件块（1MB）
            for byte_block in iter(lambda: f.read(1024 * 1024), b""):
                sha256_hash.update(byte_block)

        return sha256_hash.hexdigest()
