"""
PostgreSQL 存储扩展
提供基于 PostgreSQL + pgvector 的视频存储实现

依赖:
    pip install videomatcher[postgresql-storage]
    # 或
    pip install psycopg2-binary

使用:
    from videomatcher.components.storage import StorageFactory, StorageConfig, StorageType
    
    config = StorageConfig(
        storage_type=StorageType.VECTOR,
        config_data={
            "host": "localhost",
            "port": 5432,
            "database": "videomatcher",
            "user": "postgres",
            "password": "password",
            "vector_dimension": 512
        }
    )
    storage = StorageFactory.create_storage("postgresql", config)
"""

from .storage import PostgreSQLStorage, register_postgresql_storage

__all__ = ["PostgreSQLStorage", "register_postgresql_storage"]
