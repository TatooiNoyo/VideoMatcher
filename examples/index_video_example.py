#!/usr/bin/env python3
"""
视频索引示例
展示如何将视频源中的视频解析并存储到 Storage 中

流程：
视频源 → VideoParser → 向量化 → Storage
"""

import sys
import os
from typing import List, Dict, Any

from videomatcher.components.storage.postgresql import PostgreSQLStorage

# 添加项目根目录到 Python 路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

# 导入核心组件
from videomatcher.components.video_source.core import (
    VideoSourceInterface,
    VideoMetadata,
    VideoSegment
)
from videomatcher.components.parser.qwen_parser import QwenVideoParser
from videomatcher.components.storage.core import (
    StorageInterface,
    StorageConfig,
    StorageType,
    StorageCapability,
    StorageMetadata
)
import numpy as np


class LocalVideoSource(VideoSourceInterface):
    """本地文件系统视频源示例"""

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.base_path = config.get("base_path", "./sample_videos")
        self._videos = []
        self._scan_videos()

    def _scan_videos(self):
        """扫描视频目录"""
        if not os.path.exists(self.base_path):
            print(f"警告: 视频目录不存在: {self.base_path}")
            return

        video_exts = ['.mp4', '.avi', '.mov', '.mkv']
        for filename in os.listdir(self.base_path):
            ext = os.path.splitext(filename)[1].lower()
            if ext in video_exts:
                video_path = os.path.join(self.base_path, filename)
                self._videos.append(VideoMetadata(
                    video_id=filename,
                    title=filename,
                    description=f"本地视频: {filename}",
                    duration=120.0,  # 默认时长
                    file_path=video_path,
                    tags=[ext[1:]]  # 使用扩展名作为标签
                ))

    def list_videos(self, limit=None, offset=0):
        """列出视频"""
        videos = self._videos[offset:]
        if limit:
            videos = videos[:limit]
        return iter(videos)

    def get_video_by_id(self, video_id: str):
        """获取视频"""
        for video in self._videos:
            if video.video_id == video_id:
                return video
        return None

    def get_video_content(self, video_id: str):
        """获取视频内容"""
        # 这里可以返回视频的 OCR 文本或语音转文字
        video = self.get_video_by_id(video_id)
        return video.description if video else None

    def get_video_path(self, video_id: str):
        """获取视频路径"""
        video = self.get_video_by_id(video_id)
        return video.file_path if video else None

    def search_videos(self, query: str, limit: int = 10):
        """搜索视频"""
        results = []
        query_lower = query.lower()
        for video in self._videos:
            if (query_lower in video.title.lower() or
                    (video.description and query_lower in video.description.lower())):
                results.append(video)
                if len(results) >= limit:
                    break
        return results

    def get_video_segments(self, video_id: str):
        """获取视频片段"""
        video = self.get_video_by_id(video_id)
        if not video or not video.duration:
            return iter([])

        # 每 30 秒一个片段
        segment_duration = 30.0
        num_segments = int(video.duration // segment_duration)

        for i in range(num_segments):
            yield VideoSegment(
                segment_id=f"{video_id}_seg_{i}",
                video_id=video_id,
                start_time=i * segment_duration,
                end_time=(i + 1) * segment_duration,
                content=f"片段 {i + 1}"
            )


def index_videos():
    """视频索引主流程"""
    print("=" * 50)
    print("视频索引示例")
    print("=" * 50)

    # 1. 初始化组件
    print("\n[1] 初始化组件...")

    # 视频源
    video_source = LocalVideoSource({"base_path": "./sample_videos"})
    print(f"  - 视频源: LocalVideoSource")

    # 视频解析器
    parser = QwenVideoParser()

    # 存储
    print(f"  - 存储: PostgreSQLStorage")
    # 从配置文件读取配置
    storage_config = StorageConfig(storage_type=StorageType.VECTOR)
    config_data = storage_config.config_data.get("storage", {})
    postgresql_config = config_data.get("postgresql", {})
    config = StorageConfig(
        storage_type=StorageType.VECTOR,
        config_data={
            "host": postgresql_config.get("host", "localhost"),
            "port": postgresql_config.get("port", 5432),
            "database": postgresql_config.get("database", "videomatcher"),
            "user": postgresql_config.get("user", "postgres"),
            "password": postgresql_config.get("password", ""),
            "vector_dimension": postgresql_config.get("vector_dimension", 2560),
            "pool_size": postgresql_config.get("pool_size", 5),
            "table_name": postgresql_config.get("table_name", "video_storage"),
            # 添加 API Key 用于 LLM 分析和向量化
            "api_key": os.environ.get("DASHSCOPE_API_KEY", ""),
        }
    )

    # 创建存储实例
    storage = PostgreSQLStorage(config)

    if not storage.connect():
        print("  错误: 存储连接失败")
        return

    # 2. 获取视频列表
    print("\n[2] 获取视频列表...")
    videos = list(video_source.list_videos())
    print(f"  发现 {len(videos)} 个视频")

    # 3. 解析并索引视频
    print("\n[3] 解析并索引视频...")
    for i, video in enumerate(videos, 1):
        print(f"\n  [{i}/{len(videos)}] 处理: {video.title}")

        # 获取视频路径
        video_path = video_source.get_video_path(video.video_id)
        if not video_path:
            print(f"    跳过: 无法获取视频路径")
            continue

        # 解析视频
        try:
            result = parser.parse(video_path)
            print(f"    - 视频ID: {result.video_id}")
            print(f"    - 视频向量维度: {len(result.video_embedding)}")
            print(f"    - 视频内容: {result.description}")
            print(f"    - 视频内容向量维度: {len(result.description_embedding)}")
            print(f"    - 情感: {result.sentiment}")
            print(f"    - 情感向量维度: {len(result.sentiment_embedding)}")
            print(f"    - 场景: {result.scenes}")

            # 存储结果 - 使用独立的向量字段
            storage_data = {
                "video_id": result.video_id,
                "file_path": video_path,
                "title": video.title,
                "description": result.description,
                # 主向量 (用于相似度搜索)
                "vector": result.video_embedding.tolist() if result.video_embedding is not None else None,
                # 描述文本向量
                "description_vector": result.description_embedding.tolist() if result.description_embedding is not None and len(result.description_embedding) > 0 else None,
                # 情感向量
                "sentiment_vector": result.sentiment_embedding.tolist() if result.sentiment_embedding is not None and len(result.sentiment_embedding) > 0 else None,
                # 场景向量
                "scenes_vector": result.scenes_embedding.tolist() if result.scenes_embedding is not None else None,
                # 情感和场景标签
                "sentiment": result.sentiment,
                "scenes": result.scenes,
                # metadata 只保留非向量信息
                "metadata": {
                    **result.metadata,
                    "key_frames_count": len(result.key_frames) if result.key_frames else 0,
                    "audio_text": result.audio_text,
                    "ocr_text": result.ocr_text,
                }
            }

            if storage.save(result.video_id, storage_data):
                print(f"    ✓ 已存储")
            else:
                print(f"    ✗ 存储失败")

        except Exception as e:
            print(f"    ✗ 解析失败: {str(e)}")

    # 4. 显示统计
    print("\n[4] 索引完成")
    keys = list(storage.list_keys())
    print(f"  共索引 {len(keys)} 个视频")

    storage.disconnect()
    print("\n" + "=" * 50)
    print("索引完成!")
    print("=" * 50)


if __name__ == "__main__":
    index_videos()
