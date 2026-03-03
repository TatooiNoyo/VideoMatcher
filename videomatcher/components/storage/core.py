"""
存储核心接口和数据结构
仅定义用户需要实现的接口，具体实现由用户处理
"""

from abc import ABC, abstractmethod
from typing import Iterator, Optional, Dict, Any, List, Union
from dataclasses import dataclass
from datetime import datetime
from enum import Enum


class StorageError(Exception):
    """存储相关错误"""
    pass


class StorageType(Enum):
    """存储类型枚举"""
    VECTOR = "vector"
    METADATA = "metadata"
    BLOB = "blob"
    CACHE = "cache"
    LOG = "log"


class StorageCapability(Enum):
    """存储能力枚举"""
    READ = "read"
    WRITE = "write"
    DELETE = "delete"
    SEARCH = "search"
    BATCH = "batch"
    STREAM = "stream"
    TRANSACTION = "transaction"
    LIST = "list"


def _load_config_from_file() -> Dict[str, Any]:
    """从当前工作目录的 videomatcher.toml 加载配置
    
    优先级：
    1. 当前工作目录 (os.getcwd()) 的 videomatcher.toml
    2. 项目内置的默认配置
    """
    import os
    
    # 1. 优先从当前工作目录读取
    cwd = os.getcwd()
    config_path = os.path.join(cwd, "videomatcher.toml")
    
    if os.path.exists(config_path):
        try:
            import toml
            return toml.load(config_path)
        except Exception as e:
            print(f"Warning: Failed to load videomatcher.toml from {cwd}: {e}")
    
    # 2. 回退到项目内置配置（从当前文件所在目录向上查找）
    current_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = current_dir
    
    while project_root:
        if os.path.exists(os.path.join(project_root, "pyproject.toml")):
            break
        parent = os.path.dirname(project_root)
        if parent == project_root:
            break
        project_root = parent
    
    builtin_config_path = os.path.join(project_root, "videomatcher.toml")
    
    if os.path.exists(builtin_config_path):
        try:
            import toml
            return toml.load(builtin_config_path)
        except Exception as e:
            print(f"Warning: Failed to load built-in videomatcher.toml: {e}")
    
    return {}


@dataclass
class StorageConfig:
    """存储配置结构"""
    storage_type: StorageType
    config_data: Dict[str, Any] = None
    created_at: datetime = None
    
    def __post_init__(self):
        if self.created_at is None:
            self.created_at = datetime.now()
        
        # 如果 config_data 为 None，从配置文件读取
        if self.config_data is None:
            self.config_data = _load_config_from_file()
    
    def get(self, key: str, default=None):
        """获取配置值"""
        return self.config_data.get(key, default)
    
    def set(self, key: str, value: Any):
        """设置配置值"""
        self.config_data[key] = value


@dataclass
class StorageMetadata:
    """存储元数据结构"""
    storage_name: str
    storage_type: StorageType
    capabilities: List[StorageCapability]
    description: str = ""
    version: str = "1.0.0"
    author: str = ""
    created_at: datetime = None
    
    def __post_init__(self):
        if self.created_at is None:
            self.created_at = datetime.now()
    
    def has_capability(self, capability: StorageCapability) -> bool:
        """检查是否支持特定能力"""
        return capability in self.capabilities


class StorageInterface(ABC):
    """
   存核心接口
    用户需要实现这个接口来提供存储功能
    """
    
    def __init__(self, config: Optional[StorageConfig] = None):
        """初始化存储"""
        self.config = config or StorageConfig(StorageType.METADATA, {})
        self._is_initialized = False
        self._initialize()
    
    def _initialize(self):
        """初始化存储（用户可重写）"""
        self._is_initialized = True
    
    @property
    def is_initialized(self) -> bool:
        """检查是否已初始化"""
        return self._is_initialized
    
    @abstractmethod
    def get_metadata(self) -> StorageMetadata:
        """
        获取存储元数据
        
        Returns:
          存元数据
        """
        pass
    
    @abstractmethod
    def connect(self) -> bool:
        """
       建存储连接
        
        Returns:
          连接是否成功
        """
        pass
    
    @abstractmethod
    def disconnect(self):
        """断开存储连接"""
        pass
    
    @abstractmethod
    def save(self, key: str, data: Any, **kwargs) -> bool:
        """
        保存数据
        
        Args:
            key: 数据键
            data: 数据内容
            **kwargs: 参数
            
        Returns:
            保存是否成功
        """
        pass
    
    @abstractmethod
    def load(self, key: str, **kwargs) -> Optional[Any]:
        """
        加载数据
        
        Args:
            key: 数据键
            **kwargs:参数
            
        Returns:
            数据内容，如果不存在返回None
        """
        pass
    
    @abstractmethod
    def delete(self, key: str, **kwargs) -> bool:
        """
        删除数据
        
        Args:
            key: 数据键
            **kwargs:参数
            
        Returns:
            删除是否成功
        """
        pass
    
    def exists(self, key: str, **kwargs) -> bool:
        """
       检查数据是否存在（可选实现）
        
        Args:
            key: 数据键
            **kwargs:参数
            
        Returns:
            数据是否存在
        """
        try:
            return self.load(key, **kwargs) is not None
        except:
            return False
    
    def list_keys(self, pattern: Optional[str] = None, **kwargs) -> Iterator[str]:
        """
       列出所有键（可选实现）
        
        Args:
            pattern:键匹配模式
            **kwargs:参数
            
        Returns:
          键器
        """
        # 默认实现：返回空迭代器
        return iter([])
    
    def batch_save(self, data_dict: Dict[str, Any], **kwargs) -> Dict[str, bool]:
        """
       批量保存数据（可选实现）
        
        Args:
            data_dict:键值对字典
            **kwargs:参数参数
            
        Returns:
          键的保存结果字典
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
       批量加载数据（可选实现）
        
        Args:
            keys:键列表
            **kwargs:参数
            
        Returns:
           键值对字典
        """
        results = {}
        for key in keys:
            try:
                results[key] = self.load(key, **kwargs)
            except Exception:
                results[key] = None
        return results
    
    def clear(self, **kwargs) -> bool:
        """
       清空所有数据（可选实现）
        
        Args:
            **kwargs:参数
            
        Returns:
          清空是否成功
        """
        try:
            keys = list(self.list_keys(**kwargs))
            success = True
            for key in keys:
                if not self.delete(key, **kwargs):
                    success = False
            return success
        except Exception:
            return False
    
    def get_stats(self) -> Dict[str, Any]:
        """
        获取存储统计信息（可选实现）
        
        Returns:
          统计信息字典
        """
        return {
            "storage_type": self.get_metadata().storage_type.value,
            "is_connected": self.is_initialized,
            "total_keys": len(list(self.list_keys()))
        }
    
    # ===搜索相关方法 ===
    
    def search(self, query: Union[str, Dict[str, Any]], **kwargs) -> List[Any]:
        """
        搜索数据（可选实现）
        仅适用于支持搜索的存储类型
        
        Args:
            query: 查询条件（可以是字符串或查询字典）
            **kwargs: 搜索参数
            
        Returns:
          搜索结果列表
        """
        if not self.get_metadata().has_capability(StorageCapability.SEARCH):
            return []
        
        #用户可以重写此方法以实现搜索功能
        return self._search_impl(query, **kwargs)
    
    def _search_impl(self, query: Union[str, Dict[str, Any]], **kwargs) -> List[Any]:
        """
       搜索实现（默认实现）
        用户应该重写此方法以提供实际的搜索功能
        """
        # 默认实现：遍历所有键并检查匹配
        results = []
        try:
            for key in self.list_keys():
                item = self.load(key)
                if item is not None and self._matches_query(item, query):
                    results.append(item)
        except Exception:
            pass
        
        return results
    
    def _matches_query(self, item: Any, query: Union[str, Dict[str, Any]]) -> bool:
        """
       检查项目是否匹配查询（默认实现）
        用户可以重写此方法以提供自定义匹配逻辑
        """
        if isinstance(query, str):
            #简单字符串匹配
            if isinstance(item, dict):
                return query.lower() in str(item).lower()
            else:
                return query.lower() in str(item).lower()
        elif isinstance(query, dict):
            # 字典匹配 - 检查查询字典的所有键值对是否都在项目中
            if isinstance(item, dict):
                for key, value in query.items():
                    if key not in item:
                        return False
                    if isinstance(value, str):
                        if value.lower() not in str(item[key]).lower():
                            return False
                    else:
                        if item[key] != value:
                            return False
                return True
        return False
    
    def filter(self, condition: Dict[str, Any], **kwargs) -> List[Any]:
        """
       过数据数据（可选实现）
        
        Args:
            condition:过滤条件
            **kwargs:过滤参数
            
        Returns:
          符合条件的数据列表
        """
        results = []
        try:
            for key in self.list_keys():
                item = self.load(key)
                if item is not None and self._matches_condition(item, condition):
                    results.append(item)
        except Exception:
            pass
        
        return results
    
    def _matches_condition(self, item: Any, condition: Dict[str, Any]) -> bool:
        """
       检查项目是否满足条件（默认实现）
        """
        if isinstance(item, dict):
            for key, value in condition.items():
                if key not in item:
                    return False
                if item[key] != value:
                    return False
            return True
        return False
    
    def search_by_similarity(self, query_vector: List[float], top_k: int = 10, **kwargs) -> List[Dict[str, Any]]:
        """
       向相似性搜索（可选实现）
        专门用于向量存储
        
        Args:
            query_vector: 查询向量
            top_k: 返回最相似的前k个结果
            **kwargs:搜索参数
            
        Returns:
          包含相似度分数的结果列表
        """
        if self.get_metadata().storage_type != StorageType.VECTOR:
            return []
        
        #用户可以重写此方法以实现高效的向量相似性搜索
        return self._search_by_similarity_impl(query_vector, top_k, **kwargs)
    
    def _search_by_similarity_impl(self, query_vector: List[float], top_k: int = 10, **kwargs) -> List[Dict[str, Any]]:
        """
       向量相似性搜索实现（默认实现）
        """
        import math
        
        def cosine_similarity(vec1: List[float], vec2: List[float]) -> float:
            """计算余弦相似度"""
            dot_product = sum(a * b for a, b in zip(vec1, vec2))
            magnitude1 = math.sqrt(sum(a * a for a in vec1))
            magnitude2 = math.sqrt(sum(b * b for b in vec2))
            if magnitude1 == 0 or magnitude2 == 0:
                return 0
            return dot_product / (magnitude1 * magnitude2)
        
        results = []
        try:
            for key in self.list_keys():
                item = self.load(key)
                if item and isinstance(item, dict) and 'vector' in item:
                    similarity = cosine_similarity(query_vector, item['vector'])
                    results.append({
                        'item': item,
                        'key': key,
                        'similarity': similarity
                    })
            
            #按相似度排序
            results.sort(key=lambda x: x['similarity'], reverse=True)
            # 返回前top_k个结果
            return results[:top_k]
            
        except Exception:
            return []


class StorageFactory:
    """存储工厂 - 管理用户实现的存储"""
    
    _storage_classes = {}
    
    @classmethod
    def register_storage(cls, name: str, storage_class: type):
        """
        注册存储实现
        
        Args:
            name:存储名称
            storage_class:存类（必须实现StorageInterface）
        """
        if not issubclass(storage_class, StorageInterface):
            raise ValueError("Storage class must implement StorageInterface")
        
        cls._storage_classes[name] = storage_class
    
    @classmethod
    def create_storage(cls, name: str, config: Optional[StorageConfig] = None) -> StorageInterface:
        """
        创建存储实例
        
        Args:
            name:存储名称
            config:存储配置
            
        Returns:
          存储实例
            
        Raises:
            ValueError: 不支持的存储类型
        """
        if name not in cls._storage_classes:
            raise ValueError(f"Unsupported storage: {name}")
        
        storage_class = cls._storage_classes[name]
        return storage_class(config)
    
    @classmethod
    def get_available_storages(cls) -> List[str]:
        """获取可用存储列表"""
        return list(cls._storage_classes.keys())


# 用户实现示例模板
class UserStorageTemplate(StorageInterface):
    """
    用户存储实现模板
    用户需要继承此类并实现所有抽象方法
    """
    
    def __init__(self, config: StorageConfig):
        """
        初始化存储
        
        Args:
            config:存储配置，用户可以定义自己的配置项
                例如: {
                    "storage_backend": "s3",
                    "bucket_name": "my-videos",
                    "region": "us-west-2",
                    "access_key": "xxx"
                }
        """
        #先设置必要的属性，再调用父类初始化
        self.storage_backend = config.get("storage_backend", "default")
        self.custom_parameter = config.get("custom_parameter", "")
        
        #调用父类初始化
        super().__init__(config)
        
        # 用户可以在这里处理自己的配置
        self._initialize_user_storage()
    
    def _initialize_user_storage(self):
        """用户自定义初始化逻辑"""
        #根据不同的存储后端类型进行初始化
        if self.storage_backend == "s3":
            self._init_s3_storage()
        elif self.storage_backend == "database":
            self._init_database_storage()
        elif self.storage_backend == "redis":
            self._init_redis_storage()
        elif self.storage_backend == "custom_api":
            self._init_custom_api_storage()
        # 用户可以添加更多存储类型
    
    def _init_s3_storage(self):
        """初始化S3存储"""
        # 用户实现S3初始化逻辑
        pass
    
    def _init_database_storage(self):
        """初始化数据库存储"""
        # 用户实现数据库初始化逻辑
        pass
    
    def _init_redis_storage(self):
        """初始化Redis存储"""
        # 用户实现Redis初始化逻辑
        pass
    
    def _init_custom_api_storage(self):
        """初始化自定义API存储"""
        # 用户实现API初始化逻辑
        pass
    
    def get_metadata(self) -> StorageMetadata:
        """返回存储元数据"""
        #根据存储类型添加适当的搜索能力
        capabilities = [
            StorageCapability.READ,
            StorageCapability.WRITE,
            StorageCapability.DELETE,
            StorageCapability.BATCH
        ]
        
        # 如果是向量存储，添加搜索能力
        if self.config.storage_type == StorageType.VECTOR:
            capabilities.append(StorageCapability.SEARCH)
        
        # 如果支持列表操作，添加列表能力
        capabilities.append(StorageCapability.LIST)
        
        return StorageMetadata(
            storage_name=f"User Custom Storage ({self.storage_backend})",
            storage_type=self.config.storage_type,
            capabilities=capabilities,
            description=f"User-defined storage using {self.storage_backend}",
            version="1.0.0",
            author="User"
        )
    
    def connect(self) -> bool:
        """用户实现连接逻辑"""
        #根据存储类型执行相应的连接逻辑
        try:
            if self.storage_backend == "s3":
                return self._connect_s3()
            elif self.storage_backend == "database":
                return self._connect_database()
            elif self.storage_backend == "redis":
                return self._connect_redis()
            elif self.storage_backend == "custom_api":
                return self._connect_custom_api()
            else:
                return self._connect_default()
        except Exception:
            return False
    
    def disconnect(self):
        """用户实现断开连接逻辑"""
        # 用户可以在这里添加清理逻辑
        pass
    
    def save(self, key: str, data: Any, **kwargs) -> bool:
        """用户实现数据保存逻辑"""
        try:
            if self.storage_backend == "s3":
                return self._save_s3(key, data, **kwargs)
            elif self.storage_backend == "database":
                return self._save_database(key, data, **kwargs)
            elif self.storage_backend == "redis":
                return self._save_redis(key, data, **kwargs)
            elif self.storage_backend == "custom_api":
                return self._save_custom_api(key, data, **kwargs)
            else:
                return self._save_default(key, data, **kwargs)
        except Exception:
            return False
    
    def load(self, key: str, **kwargs) -> Optional[Any]:
        """用户实现数据加载逻辑"""
        try:
            if self.storage_backend == "s3":
                return self._load_s3(key, **kwargs)
            elif self.storage_backend == "database":
                return self._load_database(key, **kwargs)
            elif self.storage_backend == "redis":
                return self._load_redis(key, **kwargs)
            elif self.storage_backend == "custom_api":
                return self._load_custom_api(key, **kwargs)
            else:
                return self._load_default(key, **kwargs)
        except Exception:
            return None
    
    def delete(self, key: str, **kwargs) -> bool:
        """用户实现数据删除逻辑"""
        try:
            if self.storage_backend == "s3":
                return self._delete_s3(key, **kwargs)
            elif self.storage_backend == "database":
                return self._delete_database(key, **kwargs)
            elif self.storage_backend == "redis":
                return self._delete_redis(key, **kwargs)
            elif self.storage_backend == "custom_api":
                return self._delete_custom_api(key, **kwargs)
            else:
                return self._delete_default(key, **kwargs)
        except Exception:
            return False
    
    # ===具体存储实现方法 ===
    # 用户需要为每种存储后端实现具体的连接、保存、加载、删除方法
    # 以下为示例方法签名，用户需要实现具体内容
    
    def _connect_s3(self) -> bool:
        """连接S3存储"""
        # 用户实现具体的S3连接逻辑
        return True
    
    def _save_s3(self, key: str, data: Any, **kwargs) -> bool:
        """保存到S3"""
        # 用户实现具体的S3保存逻辑
        return True
    
    def _load_s3(self, key: str, **kwargs) -> Optional[Any]:
        """从S3加载"""
        # 用户实现具体的S3加载逻辑
        return None
    
    def _delete_s3(self, key: str, **kwargs) -> bool:
        """从S3删除"""
        # 用户实现具体的S3删除逻辑
        return True
    
    def _connect_database(self) -> bool:
        """连接数据库"""
        # 用户实现具体的数据库连接逻辑
        return True
    
    def _save_database(self, key: str, data: Any, **kwargs) -> bool:
        """保存到数据库"""
        # 用户实现具体的数据库保存逻辑
        return True
    
    def _load_database(self, key: str, **kwargs) -> Optional[Any]:
        """从数据库加载"""
        # 用户实现具体的数据库加载逻辑
        return None
    
    def _delete_database(self, key: str, **kwargs) -> bool:
        """从数据库删除"""
        # 用户实现具体的数据库删除逻辑
        return True
    
    # 用户需要实现更多具体的存储方法...

# 注册示例
def register_builtin_storages():
    """注册内置存储示例"""
    try:
        StorageFactory.register_storage("user_template", UserStorageTemplate)
    except Exception as e:
        print(f"Warning: Failed to register built-in storages: {e}")


# 在模块导入时注册示例
register_builtin_storages()