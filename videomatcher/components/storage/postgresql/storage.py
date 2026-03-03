"""
PostgreSQL 存储实现
基于 PostgreSQL + pgvector 的视频存储后端

数据库表结构:
    - id: 主键 (SERIAL)
    - video_id: 视频ID (VARCHAR, 唯一键)
    - title: 标题 (VARCHAR)
    - description: 视频内容描述 (TEXT)
    - file_path: 视频文件路径 (TEXT)
    - url: 视频URL (TEXT)
    - duration: 时长 (FLOAT)
    - resolution: 分辨率 (VARCHAR)
    - vector: 向量 (VECTOR) - 视频主向量，用于相似度搜索
    - description_vector: 描述文本向量 (VECTOR)
    - sentiment_vector: 情感向量 (VECTOR)
    - scenes_vector: 场景向量 (VECTOR)
    - sentiment: 情感分析结果 (VARCHAR)
    - scenes: 场景列表 (JSONB)
    - metadata: 额外元数据 (JSONB)
    - source_id: 视频源ID (VARCHAR)
    - source_type: 视频源类型 (VARCHAR)
    - created_at: 创建时间 (TIMESTAMP)
    - updated_at: 更新时间 (TIMESTAMP)
"""

import json
import os
from typing import Iterator, Optional, Dict, Any, List, Union
from datetime import datetime

import numpy as np

try:
    import psycopg2
    from psycopg2 import pool
    from psycopg2.extras import RealDictCursor, Json
    PSYCOPG2_AVAILABLE = True
except ImportError:
    PSYCOPG2_AVAILABLE = False
    pool = None
    RealDictCursor = None
    Json = None

from videomatcher.components.storage.core import (
    StorageInterface,
    StorageConfig,
    StorageMetadata,
    StorageType,
    StorageCapability,
    StorageError,
)
from videomatcher.components.query.llm_analyzer import QwenQueryAnalyzer
from videomatcher.components.embedder.qwen_embedder import QwenMultimodalEmbedder


class PostgreSQLStorage(StorageInterface):
    """
    PostgreSQL 存储实现
    
    支持:
    - 基础 CRUD 操作
    - 向量相似度搜索 (pgvector)
    - JSONB 字段搜索
    - 连接池管理
    
    配置参数:
        - host: 数据库主机
        - port: 数据库端口 (默认 5432)
        - database: 数据库名
        - user: 用户名
        - password: 密码
        - vector_dimension: 向量维度 (默认 512)
        - pool_size: 连接池大小 (默认 5)
        - table_name: 表名 (默认 video_storage)
    """
    
    # 默认表名
    DEFAULT_TABLE_NAME = "video_storage"
    
    def __init__(self, config: Optional[StorageConfig] = None):
        """初始化 PostgreSQL 存储"""
        # 设置默认配置
        if config is None:
            config = StorageConfig(StorageType.VECTOR, {})
        
        # 设置存储类型为向量存储
        if config.storage_type != StorageType.VECTOR:
            config.storage_type = StorageType.VECTOR
        
        # 数据库配置
        storage = config.get("storage", {})
        postgresql_config = storage.get("postgresql", {})
        self.host = postgresql_config.get("host", "localhost")
        self.port = postgresql_config.get("port", 5432)
        self.database = postgresql_config.get("database", "videomatcher")
        self.user = postgresql_config.get("user", "postgres")
        self.password = postgresql_config.get("password", "")
        self.vector_dimension = postgresql_config.get("vector_dimension", 2560)
        self.pool_size = postgresql_config.get("pool_size", 5)
        self.table_name = postgresql_config.get("table_name", self.DEFAULT_TABLE_NAME)
        
        # API 配置
        self.api_key = config.get("api_key", os.environ.get("DASHSCOPE_API_KEY", ""))
        
        # 连接池
        self._connection_pool = None
        self._is_connected = False
        
        # 初始化 LLM 分析器和向量化器
        self._analyzer = None
        self._embedder = None
        self._init_analyzer_and_embedder()
        
        # 调用父类初始化
        super().__init__(config)
    
    def _init_analyzer_and_embedder(self):
        """初始化 LLM 分析器和向量化器"""
        try:
            # 初始化 Qwen 查询分析器
            self._analyzer = QwenQueryAnalyzer(api_key=self.api_key)
            # 初始化 Qwen 向量化器
            self._embedder = QwenMultimodalEmbedder(
                model="qwen3-vl-embedding",
                api_key=self.api_key,
                dimensions=self.vector_dimension
            )
        except Exception as e:
            # 静默失败，在实际使用时检查
            pass
    
    def _initialize(self):
        """初始化存储"""
        # 检查 psycopg2 是否可用
        if not PSYCOPG2_AVAILABLE:
            raise StorageError(
                "psycopg2 is not installed. "
                "Please install it with: pip install psycopg2-binary"
            )
        
        # 尝试连接
        self.connect()
    
    def get_metadata(self) -> StorageMetadata:
        """返回存储元数据"""
        return StorageMetadata(
            storage_name="PostgreSQL Storage",
            storage_type=StorageType.VECTOR,
            capabilities=[
                StorageCapability.READ,
                StorageCapability.WRITE,
                StorageCapability.DELETE,
                StorageCapability.BATCH,
                StorageCapability.LIST,
                StorageCapability.SEARCH,
            ],
            description="PostgreSQL storage with pgvector support for video vectors",
            version="1.0.0",
            author="videomatcher",
        )
    
    def connect(self) -> bool:
        """建立数据库连接"""
        try:
            # 创建连接池
            self._connection_pool = psycopg2.pool.ThreadedConnectionPool(
                minconn=1,
                maxconn=self.pool_size,
                host=self.host,
                port=self.port,
                database=self.database,
                user=self.user,
                password=self.password,
            )
            
            # 测试连接
            conn = self._connection_pool.getconn()
            cursor = conn.cursor()
            cursor.execute("SELECT 1")
            cursor.close()
            self._connection_pool.putconn(conn)
            
            # 创建表（如果不存在）
            self._create_tables()
            
            self._is_connected = True
            return True
            
        except Exception as e:
            self._is_connected = False
            raise StorageError(f"Failed to connect to PostgreSQL: {e}")
    
    def disconnect(self):
        """断开数据库连接"""
        if self._connection_pool:
            self._connection_pool.closeall()
            self._connection_pool = None
        self._is_connected = False
    
    def _get_connection(self):
        """获取数据库连接"""
        if not self._connection_pool:
            raise StorageError("Not connected to database. Call connect() first.")
        return self._connection_pool.getconn()
    
    def _return_connection(self, conn):
        """归还数据库连接"""
        if self._connection_pool:
            self._connection_pool.putconn(conn)
    
    def _create_tables(self):
        """创建数据库表"""
        conn = self._get_connection()
        try:
            cursor = conn.cursor()
            
            # 启用 pgvector 扩展
            cursor.execute("CREATE EXTENSION IF NOT EXISTS vector")
            
            # 创建表 - 包含多个向量字段
            create_table_sql = f"""
            CREATE TABLE IF NOT EXISTS {self.table_name} (
                id SERIAL PRIMARY KEY,
                video_id VARCHAR(255) UNIQUE NOT NULL,
                title VARCHAR(500),
                description TEXT,
                file_path TEXT,
                url TEXT,
                duration FLOAT,
                resolution VARCHAR(50),
                vector vector({self.vector_dimension}),
                description_vector vector({self.vector_dimension}),
                sentiment_vector vector({self.vector_dimension}),
                scenes_vector vector({self.vector_dimension}),
                sentiment VARCHAR(50),
                scenes JSONB,
                metadata JSONB,
                source_id VARCHAR(255),
                source_type VARCHAR(50),
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """
            cursor.execute(create_table_sql)
            
            # 创建索引
            cursor.execute(f"""
                CREATE INDEX IF NOT EXISTS idx_video_id 
                ON {self.table_name}(video_id)
            """)
            
            cursor.execute(f"""
                CREATE INDEX IF NOT EXISTS idx_source_id 
                ON {self.table_name}(source_id)
            """)
            
            conn.commit()
            cursor.close()
            
        except Exception as e:
            conn.rollback()
            raise StorageError(f"Failed to create tables: {e}")
        finally:
            self._return_connection(conn)
    
    def _convert_vector(self, vector) -> Optional[str]:
        """将向量转换为 PostgreSQL vector 格式"""
        if vector is not None:
            # 支持 list, tuple, numpy.ndarray
            if isinstance(vector, np.ndarray):
                vector = vector.tolist()
            
            if isinstance(vector, (list, tuple)):
                # 转换为 PostgreSQL vector 格式
                return f"[{','.join(map(str, vector))}]"
            else:
                return vector
        return None
    
    def _convert_data_to_row(self, key: str, data: Any) -> Dict[str, Any]:
        """
        将数据转换为数据库行
        
        Args:
            key: 视频ID (video_id)
            data: 数据字典，可以包含:
                - title: 标题
                - description: 视频内容描述
                - file_path: 视频文件路径
                - url: 视频URL
                - duration: 时长
                - resolution: 分辨率
                - vector: 视频主向量
                - description_vector: 描述文本向量
                - sentiment_vector: 情感向量
                - scenes_vector: 场景向量
                - sentiment: 情感分析结果
                - scenes: 场景列表
                - metadata: 额外元数据
                - source_id: 视频源ID
                - source_type: 视频源类型
        
        Returns:
            行数据字典
        """
        if isinstance(data, dict):
            row = {
                "video_id": key,
                "title": data.get("title", ""),
                "description": data.get("description", ""),
                "file_path": data.get("file_path", ""),
                "url": data.get("url", ""),
                "duration": data.get("duration"),
                "resolution": data.get("resolution"),
                "sentiment": data.get("sentiment"),
                "scenes": data.get("scenes"),
                "metadata": data.get("metadata"),
                "source_id": data.get("source_id"),
                "source_type": data.get("source_type"),
            }
            
            # 处理主向量
            row["vector"] = self._convert_vector(data.get("vector"))
            # 处理描述向量
            row["description_vector"] = self._convert_vector(data.get("description_vector"))
            # 处理情感向量
            row["sentiment_vector"] = self._convert_vector(data.get("sentiment_vector"))
            # 处理场景向量
            row["scenes_vector"] = self._convert_vector(data.get("scenes_vector"))
            
            return row
        else:
            # 如果不是字典，尝试作为路径处理
            return {
                "video_id": key,
                "title": "",
                "description": "",
                "file_path": str(data),
                "url": "",
                "duration": None,
                "resolution": None,
                "vector": None,
                "description_vector": None,
                "sentiment_vector": None,
                "scenes_vector": None,
                "sentiment": None,
                "scenes": None,
                "metadata": None,
                "source_id": None,
                "source_type": None,
            }
    
    def _convert_vector_from_db(self, vector) -> Optional[List[float]]:
        """从数据库向量字符串转换为 Python 列表"""
        if vector is not None:
            # pgvector 返回的是字符串格式 [1,2,3]
            if isinstance(vector, str) and vector.startswith("["):
                vector_str = vector.strip("[]")
                return [float(x) for x in vector_str.split(",")]
            else:
                return vector
        return None
    
    def _convert_row_to_data(self, row: Dict[str, Any]) -> Dict[str, Any]:
        """
        将数据库行转换为数据
        
        Args:
            row: 数据库行字典
        
        Returns:
            数据字典
        """
        data = {
            "video_id": row.get("video_id"),
            "title": row.get("title"),
            "description": row.get("description"),
            "file_path": row.get("file_path"),
            "url": row.get("url"),
            "duration": row.get("duration"),
            "resolution": row.get("resolution"),
            "sentiment": row.get("sentiment"),
            "scenes": row.get("scenes"),
            "metadata": row.get("metadata"),
            "source_id": row.get("source_id"),
            "source_type": row.get("source_type"),
            "created_at": row.get("created_at"),
        }
        
        # 处理所有向量字段
        data["vector"] = self._convert_vector_from_db(row.get("vector"))
        data["description_vector"] = self._convert_vector_from_db(row.get("description_vector"))
        data["sentiment_vector"] = self._convert_vector_from_db(row.get("sentiment_vector"))
        data["scenes_vector"] = self._convert_vector_from_db(row.get("scenes_vector"))
        
        return data
    
    def save(self, key: str, data: Any, **kwargs) -> bool:
        """
        保存数据
        
        Args:
            key: 视频ID
            data: 数据（字典或任意可序列化对象）
            **kwargs: 额外参数
            
        Returns:
            保存是否成功
        """
        conn = self._get_connection()
        try:
            cursor = conn.cursor()
            
            # 转换数据
            row = self._convert_data_to_row(key, data)
            
            # 构建 SQL - 包含所有向量字段
            sql = f"""
            INSERT INTO {self.table_name} 
                (video_id, title, description, file_path, url, duration, resolution, 
                 vector, description_vector, sentiment_vector, scenes_vector,
                 sentiment, scenes, metadata, source_id, source_type, updated_at)
            VALUES 
                (%(video_id)s, %(title)s, %(description)s, %(file_path)s, %(url)s, 
                 %(duration)s, %(resolution)s, %(vector)s, %(description_vector)s, 
                 %(sentiment_vector)s, %(scenes_vector)s,
                 %(sentiment)s, %(scenes)s, %(metadata)s, %(source_id)s, %(source_type)s, CURRENT_TIMESTAMP)
            ON CONFLICT (video_id) 
            DO UPDATE SET
                title = EXCLUDED.title,
                description = EXCLUDED.description,
                file_path = EXCLUDED.file_path,
                url = EXCLUDED.url,
                duration = EXCLUDED.duration,
                resolution = EXCLUDED.resolution,
                vector = EXCLUDED.vector,
                description_vector = EXCLUDED.description_vector,
                sentiment_vector = EXCLUDED.sentiment_vector,
                scenes_vector = EXCLUDED.scenes_vector,
                sentiment = EXCLUDED.sentiment,
                scenes = EXCLUDED.scenes,
                metadata = EXCLUDED.metadata,
                source_id = EXCLUDED.source_id,
                source_type = EXCLUDED.source_type,
                updated_at = CURRENT_TIMESTAMP
            """
            
            # 处理 JSON 字段
            scenes = row["scenes"]
            if scenes is not None and not isinstance(scenes, str):
                scenes = Json(scenes)
            
            metadata = row["metadata"]
            if metadata is not None and not isinstance(metadata, str):
                metadata = Json(metadata)
            
            cursor.execute(sql, {
                "video_id": row["video_id"],
                "title": row["title"],
                "description": row["description"],
                "file_path": row["file_path"],
                "url": row["url"],
                "duration": row["duration"],
                "resolution": row["resolution"],
                "vector": row["vector"],
                "description_vector": row["description_vector"],
                "sentiment_vector": row["sentiment_vector"],
                "scenes_vector": row["scenes_vector"],
                "sentiment": row["sentiment"],
                "scenes": scenes,
                "metadata": metadata,
                "source_id": row["source_id"],
                "source_type": row["source_type"],
            })
            
            conn.commit()
            cursor.close()
            return True
            
        except Exception as e:
            conn.rollback()
            raise StorageError(f"Failed to save data: {e}")
        finally:
            self._return_connection(conn)
    
    def load(self, key: str, **kwargs) -> Optional[Any]:
        """
        加载数据
        
        Args:
            key: 视频ID
            **kwargs: 额外参数
            
        Returns:
            数据字典，如果不存在返回 None
        """
        conn = self._get_connection()
        try:
            cursor = conn.cursor(cursor_factory=RealDictCursor)
            
            # 查询所有字段，包括新的向量字段
            sql = f"""
            SELECT video_id, title, description, file_path, url, duration, resolution,
                   vector, description_vector, sentiment_vector, scenes_vector,
                   sentiment, scenes, metadata, source_id, source_type, created_at
            FROM {self.table_name}
            WHERE video_id = %s
            """
            
            cursor.execute(sql, (key,))
            row = cursor.fetchone()
            cursor.close()
            
            if row is None:
                return None
            
            return self._convert_row_to_data(dict(row))
            
        except Exception as e:
            raise StorageError(f"Failed to load data: {e}")
        finally:
            self._return_connection(conn)
    
    def delete(self, key: str, **kwargs) -> bool:
        """
        删除数据
        
        Args:
            key: 视频ID
            **kwargs: 额外参数
            
        Returns:
            删除是否成功
        """
        conn = self._get_connection()
        try:
            cursor = conn.cursor()
            
            sql = f"DELETE FROM {self.table_name} WHERE video_id = %s"
            cursor.execute(sql, (key,))
            
            deleted = cursor.rowcount > 0
            conn.commit()
            cursor.close()
            
            return deleted
            
        except Exception as e:
            conn.rollback()
            raise StorageError(f"Failed to delete data: {e}")
        finally:
            self._return_connection(conn)
    
    def exists(self, key: str, **kwargs) -> bool:
        """
        检查数据是否存在
        
        Args:
            key: 视频ID
            **kwargs: 额外参数
            
        Returns:
            是否存在
        """
        conn = self._get_connection()
        try:
            cursor = conn.cursor()
            
            sql = f"SELECT 1 FROM {self.table_name} WHERE video_id = %s LIMIT 1"
            cursor.execute(sql, (key,))
            exists = cursor.fetchone() is not None
            cursor.close()
            
            return exists
            
        except Exception as e:
            raise StorageError(f"Failed to check existence: {e}")
        finally:
            self._return_connection(conn)
    
    def list_keys(self, pattern: Optional[str] = None, **kwargs) -> Iterator[str]:
        """
        列出所有视频ID
        
        Args:
            pattern: 过滤模式（可选）
            **kwargs: 额外参数
            
        Returns:
            视频ID迭代器
        """
        conn = self._get_connection()
        try:
            cursor = conn.cursor()
            
            if pattern:
                sql = f"SELECT video_id FROM {self.table_name} WHERE video_id LIKE %s"
                cursor.execute(sql, (f"%{pattern}%",))
            else:
                sql = f"SELECT video_id FROM {self.table_name}"
                cursor.execute(sql)
            
            for row in cursor:
                yield row[0]
            
            cursor.close()
            
        except Exception as e:
            raise StorageError(f"Failed to list keys: {e}")
        finally:
            self._return_connection(conn)
    
    def search(self, query: Union[str, Dict[str, Any]], **kwargs) -> List[Any]:
        """
        搜索数据
        
        支持:
        - 字符串: 按 title 或 description 模糊搜索
        - 字典: 按字段精确匹配
        
        Args:
            query: 查询条件
            **kwargs: 额外参数
            
        Returns:
            搜索结果列表
        """
        conn = self._get_connection()
        try:
            cursor = conn.cursor(cursor_factory=RealDictCursor)
            
            # 所有可用字段
            fields = ["video_id", "title", "description", "file_path", "url", 
                     "duration", "resolution", "sentiment", "source_id", "source_type"]
            
            if isinstance(query, str):
                # 字符串搜索 - 按 title 或 description 模糊搜索
                sql = f"""
                SELECT video_id, title, description, file_path, url, duration, resolution,
                       vector, sentiment, scenes, metadata, source_id, source_type, created_at
                FROM {self.table_name}
                WHERE title ILIKE %s OR description ILIKE %s
                """
                cursor.execute(sql, (f"%{query}%", f"%{query}%"))
            elif isinstance(query, dict):
                # 字典搜索 - 构建 WHERE 条件
                conditions = []
                params = []
                
                for key, value in query.items():
                    if key in fields:
                        conditions.append(f"{key} = %s")
                        params.append(value)
                    elif key in ("scenes", "metadata"):
                        # JSONB 查询
                        conditions.append(f"{key} @> %s")
                        params.append(Json(value))
                
                if conditions:
                    sql = f"""
                    SELECT video_id, title, description, file_path, url, duration, resolution,
                           vector, sentiment, scenes, metadata, source_id, source_type, created_at
                    FROM {self.table_name}
                    WHERE {' AND '.join(conditions)}
                    """
                    cursor.execute(sql, params)
                else:
                    # 无有效条件，返回所有
                    sql = f"""
                    SELECT video_id, title, description, file_path, url, duration, resolution,
                           vector, sentiment, scenes, metadata, source_id, source_type, created_at
                    FROM {self.table_name}
                    """
                    cursor.execute(sql)
            else:
                return []
            
            results = []
            for row in cursor:
                results.append(self._convert_row_to_data(dict(row)))
            
            cursor.close()
            return results
            
        except Exception as e:
            raise StorageError(f"Failed to search: {e}")
        finally:
            self._return_connection(conn)
    
    def filter(self, condition: Dict[str, Any], **kwargs) -> List[Any]:
        """
        过滤数据
        
        Args:
            condition: 过滤条件
            **kwargs: 额外参数
            
        Returns:
            符合条件的数据列表
        """
        return self.search(condition, **kwargs)
    
    def search_by_similarity(
        self, 
        query_vector: Union[List[float], np.ndarray], 
        top_k: int = 10, 
        **kwargs
    ) -> List[Dict[str, Any]]:
        """
        向量相似度搜索
        
        使用余弦相似度计算
        
        Args:
            query_vector: 查询向量，支持 list, tuple, numpy.ndarray
            top_k: 返回前 k 个结果
            **kwargs: 额外参数
            
        Returns:
            包含相似度分数的结果列表
        """
        conn = self._get_connection()
        try:
            cursor = conn.cursor(cursor_factory=RealDictCursor)
            
            # 支持 numpy 数组
            if isinstance(query_vector, np.ndarray):
                query_vector = query_vector.tolist()
            
            # 转换为 PostgreSQL vector 格式
            vector_str = f"[{','.join(map(str, query_vector))}]"
            
            # 使用余弦距离搜索
            sql = f"""
            SELECT 
                video_id, title, description, file_path, url, duration, resolution,
                vector, sentiment, scenes, metadata, source_id, source_type, created_at,
                1 - (vector <=> %s::vector) as similarity
            FROM {self.table_name}
            WHERE vector IS NOT NULL
            ORDER BY vector <=> %s::vector
            LIMIT %s
            """
            
            cursor.execute(sql, (vector_str, vector_str, top_k))
            
            results = []
            for row in cursor:
                data = self._convert_row_to_data(dict(row))
                results.append({
                    "item": data,
                    "key": data["video_id"],
                    "similarity": float(row["similarity"])
                })
            
            cursor.close()
            return results
            
        except Exception as e:
            raise StorageError(f"Failed to search by similarity: {e}")
        finally:
            self._return_connection(conn)
    
    def search_by_query_text(
        self,
        query_text: str,
        top_k: int = 50,
        **kwargs
    ) -> List[Dict[str, Any]]:
        """
        基于文案文本的智能搜索
        
        通过 LLM 分析文案的【主题】和【情绪】，分别向量化后与数据库中的
        视频向量进行加权相似度计算，返回最匹配的结果。
        
        加权规则:
        - 0.5 * description_vector (文案主题 vs 视频描述向量)
        - 0.3 * vector (文案主题 vs 视频主向量)
        - 0.2 * sentiment_vector (文案情绪 vs 视频情感向量)
        
        Args:
            query_text: 用户查询文案，如 "适合工作汇报的正式场合视频"
            top_k: 返回前 k 个结果，默认 50
            **kwargs: 额外参数
            
        Returns:
            包含相似度分数的结果列表
        """
        # 检查必要组件
        if self._analyzer is None or self._embedder is None:
            raise StorageError(
                "LLM analyzer or embedder not initialized. "
                "Please provide api_key in config."
            )
        
        try:
            # 1. 使用 LLM 分析文案，提取主题和情绪
            analysis_result = self._analyzer.analyze(query_text)
            topic = analysis_result.topic
            sentiment = analysis_result.sentiment
            
            # 2. 向量化主题和情绪
            # 向量化主题（用于与 description_vector 和 vector 对比）
            topic_embedding = self._embedder.encode_text(topic)
            if isinstance(topic_embedding, np.ndarray):
                topic_embedding = topic_embedding.tolist()
            
            # 向量化情绪（用于与 sentiment_vector 对比）
            sentiment_embedding = self._embedder.encode_text(sentiment)
            if isinstance(sentiment_embedding, np.ndarray):
                sentiment_embedding = sentiment_embedding.tolist()
            
            # 3. 从数据库获取所有有向量的视频
            conn = self._get_connection()
            cursor = conn.cursor(cursor_factory=RealDictCursor)
            
            sql = f"""
            SELECT 
                video_id, title, description, file_path, url, duration, resolution,
                vector, description_vector, sentiment_vector,
                sentiment as video_sentiment, scenes, metadata, source_id, source_type, created_at
            FROM {self.table_name}
            WHERE vector IS NOT NULL 
              AND description_vector IS NOT NULL 
              AND sentiment_vector IS NOT NULL
            """
            
            cursor.execute(sql)
            rows = cursor.fetchall()
            cursor.close()
            self._return_connection(conn)
            
            # 4. 计算加权相似度
            results = []
            for row in rows:
                data = self._convert_row_to_data(dict(row))
                
                # 获取视频向量
                video_vector = data.get("vector")
                description_vector = data.get("description_vector")
                sentiment_vector = data.get("sentiment_vector")
                
                if not all([video_vector, description_vector, sentiment_vector]):
                    continue
                
                # 计算各个相似度
                # 文案主题 vs 视频描述向量 (0.5)
                desc_sim = self._cosine_similarity(topic_embedding, description_vector)
                
                # 文案主题 vs 视频主向量 (0.3)
                vector_sim = self._cosine_similarity(topic_embedding, video_vector)
                
                # 文案情绪 vs 视频情感向量 (0.2)
                sentiment_sim = self._cosine_similarity(sentiment_embedding, sentiment_vector)
                
                # 加权计算
                weighted_similarity = 0.5 * desc_sim + 0.3 * vector_sim + 0.2 * sentiment_sim
                
                results.append({
                    "item": data,
                    "key": data["video_id"],
                    "similarity": weighted_similarity,
                    "analysis": {
                        "query_topic": topic,
                        "query_sentiment": sentiment,
                        "description_similarity": desc_sim,
                        "vector_similarity": vector_sim,
                        "sentiment_similarity": sentiment_sim,
                    }
                })
            
            # 5. 排序并返回前 top_k 个结果
            results.sort(key=lambda x: x["similarity"], reverse=True)
            return results[:top_k]
            
        except Exception as e:
            raise StorageError(f"Failed to search by query text: {e}")
    
    def _cosine_similarity(self, vec1: List[float], vec2: List[float]) -> float:
        """
        计算余弦相似度
        
        Args:
            vec1: 向量1
            vec2: 向量2
            
        Returns:
            余弦相似度 (0-1)
        """
        if not vec1 or not vec2:
            return 0.0
        
        vec1 = np.array(vec1)
        vec2 = np.array(vec2)
        
        dot_product = np.dot(vec1, vec2)
        norm1 = np.linalg.norm(vec1)
        norm2 = np.linalg.norm(vec2)
        
        if norm1 == 0 or norm2 == 0:
            return 0.0
        
        return float(dot_product / (norm1 * norm2))
    
    def batch_save(self, data_dict: Dict[str, Any], **kwargs) -> Dict[str, bool]:
        """
        批量保存数据
        
        Args:
            data_dict: 键值对字典
            **kwargs: 额外参数
            
        Returns:
            保存结果字典
        """
        results = {}
        for key, data in data_dict.items():
            try:
                results[key] = self.save(key, data, **kwargs)
            except Exception:
                results[key] = False
        return results
    
    def batch_load(self, keys: List[str], **kwargs) -> Dict[str, Optional[Any]]:
        """
        批量加载数据
        
        Args:
            keys: 键列表
            **kwargs: 额外参数
            
        Returns:
            加载结果字典
        """
        conn = self._get_connection()
        try:
            cursor = conn.cursor(cursor_factory=RealDictCursor)
            
            placeholders = ",".join(["%s"] * len(keys))
            sql = f"""
            SELECT video_id, title, description, file_path, url, duration, resolution,
                   vector, sentiment, scenes, metadata, source_id, source_type, created_at
            FROM {self.table_name}
            WHERE video_id IN ({placeholders})
            """
            
            cursor.execute(sql, keys)
            
            results = {key: None for key in keys}
            for row in cursor:
                data = self._convert_row_to_data(dict(row))
                results[data["video_id"]] = data
            
            cursor.close()
            return results
            
        except Exception as e:
            raise StorageError(f"Failed to batch load: {e}")
        finally:
            self._return_connection(conn)
    
    def get_stats(self) -> Dict[str, Any]:
        """
        获取存储统计信息
        
        Returns:
            统计信息字典
        """
        conn = self._get_connection()
        try:
            cursor = conn.cursor()
            
            # 获取总数
            cursor.execute(f"SELECT COUNT(*) FROM {self.table_name}")
            total = cursor.fetchone()[0]
            
            # 获取有向量的数量
            cursor.execute(f"SELECT COUNT(*) FROM {self.table_name} WHERE vector IS NOT NULL")
            with_vector = cursor.fetchone()[0]
            
            # 获取不同 source_type 的数量
            cursor.execute(f"""
                SELECT source_type, COUNT(*) 
                FROM {self.table_name} 
                WHERE source_type IS NOT NULL 
                GROUP BY source_type
            """)
            source_counts = dict(cursor.fetchall())
            
            cursor.close()
            
            return {
                "storage_type": "postgresql",
                "table_name": self.table_name,
                "is_connected": self._is_connected,
                "total_keys": total,
                "with_vector": with_vector,
                "source_counts": source_counts,
                "database": self.database,
                "host": self.host,
            }
            
        except Exception as e:
            raise StorageError(f"Failed to get stats: {e}")
        finally:
            self._return_connection(conn)
    
    def clear(self, **kwargs) -> bool:
        """
        清空所有数据
        
        Args:
            **kwargs: 额外参数
            
        Returns:
            清空是否成功
        """
        conn = self._get_connection()
        try:
            cursor = conn.cursor()
            
            # 重置序列
            cursor.execute(f"TRUNCATE TABLE {self.table_name} RESTART IDENTITY CASCADE")
            
            conn.commit()
            cursor.close()
            return True
            
        except Exception as e:
            conn.rollback()
            raise StorageError(f"Failed to clear: {e}")
        finally:
            self._return_connection(conn)


def register_postgresql_storage():
    """
    注册 PostgreSQL 存储到 StorageFactory
    
    使用方式:
        from videomatcher.components.storage.postgresql import register_postgresql_storage
        register_postgresql_storage()
        
        storage = StorageFactory.create_storage("postgresql", config)
    """
    from videomatcher.components.storage.core import StorageFactory
    
    StorageFactory.register_storage("postgresql", PostgreSQLStorage)
