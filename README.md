# VideoMatcher

<p align="center">
  <img src="https://img.shields.io/badge/version-0.2.0-blue" alt="Version">
  <img src="https://img.shields.io/badge/python-3.13+-green" alt="Python">
  <img src="https://img.shields.io/badge/license-MIT-orange" alt="License">
</p>

VideoMatcher 是一个基于向量检索的**智能视频内容匹配系统**，利用阿里云 Qwen 大模型实现视频内容的深度理解与语义搜索。

## ✨ 核心特性

- **🎥 智能视频解析**: 使用 Qwen-VL 大模型自动分析视频内容，提取描述、情感和场景标签
- **🔍 多向量加权搜索**: 支持视频主向量、描述向量、情感向量、场景向量的智能加权匹配
- **💾 向量存储**: 基于 PostgreSQL + pgvector 的高性能向量存储
- **🔌 插件化架构**: 灵活的视频源和存储接口，支持自定义扩展

## 🏗️ 项目架构

```
videomatcher/
├── components/
│   ├── embedder/           # 嵌入器组件
│   │   ├── base.py        # 嵌入器基类
│   │   └── qwen_embedder.py  # Qwen 多模态嵌入器
│   ├── parser/            # 解析器组件
│   │   ├── base.py       # 解析器基类
│   │   └── qwen_parser.py  # Qwen 视频解析器
│   ├── segmenter/         # 分段器组件
│   │   ├── base.py       # 分段器基类
│   │   └── time_segmenter.py  # 时间分段器
│   ├── storage/          # 存储组件
│   │   ├── core.py       # 存储接口定义
│   │   └── postgresql/   # PostgreSQL 存储实现
│   ├── video_source/     # 视频源组件
│   │   └── core.py       # 视频源接口定义
│   └── query/           # 查询分析组件
│       ├── base.py      # 查询分析器基类
│       └── llm_analyzer.py  # Qwen 查询分析器
├── core/
│   └── models.py        # 核心数据模型
└── examples/
    ├── index_video_example.py   # 视频索引示例
    └── search_video_example.py  # 视频搜索示例
```

## 📋 环境要求

- Python 3.13+
- PostgreSQL 15+ (需启用 pgvector 扩展)
- 阿里云 DashScope API Key

## 🛠️ 安装

```bash
# 克隆项目
git clone <repository-url>
cd videomatcher

# 使用 uv 安装依赖
uv sync

# 安装项目
uv pip install -e .
```

### 安装 PostgreSQL 和 pgvector

```bash
# 1. 安装 PostgreSQL 15
# Ubuntu/Debian
sudo apt install postgresql-15 postgresql-15-pgvector

# 2. 创建数据库
sudo -u postgres psql
CREATE DATABASE videomatcher;
\c videomatcher
CREATE EXTENSION vector;

# 3. 配置环境变量
export DASHSCOPE_API_KEY="your-api-key"
```

## 📖 快速开始

### 1. 配置 videomatcher.toml

在项目根目录创建 `videomatcher.toml` 配置文件：

```toml
[storage]
[storage.postgresql]
host = "localhost"
port = 5432
database = "videomatcher"
user = "postgres"
password = "your-password"
vector_dimension = 2560
table_name = "video_storage"
pool_size = 5
```

### 2. 视频索引示例

```python
#!/usr/bin/env python3
"""视频索引示例"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from videomatcher.components.parser.qwen_parser import QwenVideoParser
from videomatcher.components.storage.postgresql import PostgreSQLStorage
from videomatcher.components.storage.core import StorageConfig, StorageType

# 初始化组件
parser = QwenVideoParser()
config = StorageConfig(storage_type=StorageType.VECTOR)
storage = PostgreSQLStorage(config)

# 连接存储
if not storage.connect():
    print("存储连接失败")
    exit(1)

# 解析并索引视频
video_path = "/path/to/your/video.mp4"
result = parser.parse(video_path)

# 保存到数据库
storage_data = {
    "video_id": result.video_id,
    "title": "视频标题",
    "description": result.description,
    "vector": result.video_embedding.tolist(),
    "description_vector": result.description_embedding.tolist() if result.description_embedding else None,
    "sentiment_vector": result.sentiment_embedding.tolist() if result.sentiment_embedding else None,
    "sentiment": result.sentiment,
    "scenes": result.scenes,
}

storage.save(result.video_id, storage_data)
storage.disconnect()

print(f"索引完成: {result.video_id}")
```

### 3. 视频搜索示例

```python
#!/usr/bin/env python3
"""视频搜索示例 - 多向量加权搜索"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from videomatcher.components.storage.postgresql import PostgreSQLStorage
from videomatcher.components.storage.core import StorageConfig, StorageType

# 初始化存储
config = StorageConfig(storage_type=StorageType.VECTOR)
storage = PostgreSQLStorage(config)

if not storage.connect():
    print("存储连接失败")
    exit(1)

# 智能搜索
query_text = "适合工作汇报的正式场合视频"
results = storage.search_by_query_text(query_text, top_k=50)

# 显示结果
for i, r in enumerate(results[:5], 1):
    item = r['item']
    analysis = r.get('analysis', {})
    print(f"\n结果 {i} (相似度: {r['similarity']:.3f}):")
    print(f"  标题: {item['title']}")
    print(f"  描述: {item['description']}")
    print(f"  情感: {item.get('sentiment')}")
    print(f"  主题匹配: {analysis.get('query_topic')}")

storage.disconnect()
```

## 🔍 搜索算法

VideoMatcher 采用**多向量加权搜索**策略，通过 LLM 分析用户查询文案，提取主题和情绪，分别向量化后与数据库中的视频向量进行加权相似度计算：

| 向量类型 | 权重 | 说明 |
|---------|------|------|
| description_vector | 50% | 文案主题 vs 视频描述向量 |
| vector | 30% | 文案主题 vs 视频主向量 |
| sentiment_vector | 20% | 文案情绪 vs 视频情感向量 |

## 📦 核心组件

### Embedder (嵌入器)

使用阿里云 Qwen3 多模态嵌入模型，支持文本、图像、视频的向量化：

```python
from videomatcher.components.embedder import QwenMultimodalEmbedder

embedder = QwenMultimodalEmbedder(
    model="qwen3-vl-embedding",
    api_key="your-api-key",
    dimensions=2560
)

# 文本嵌入
text_embedding = embedder.encode_text(["视频描述文本"])

# 视频嵌入
video_embedding = embedder.encode([{"video": "/path/to/video.mp4"}])
```

### Parser (解析器)

使用 Qwen-VL 大模型解析视频内容：

```python
from videomatcher.components.parser import QwenVideoParser

parser = QwenVideoParser()
result = parser.parse("/path/to/video.mp4")

# 返回结果包含：
# - video_id: 视频唯一标识 (SHA256)
# - video_embedding: 视频主向量
# - description: 视频内容描述
# - description_embedding: 描述向量
# - sentiment: 情感标签
# - sentiment_embedding: 情感向量
# - scenes: 场景列表
```

### Storage (存储)

基于 PostgreSQL + pgvector 的向量存储实现：

```python
from videomatcher.components.storage.core import StorageConfig, StorageType
from videomatcher.components.storage.postgresql import PostgreSQLStorage

config = StorageConfig(
    storage_type=StorageType.VECTOR,
    config_data={
        "storage": {
            "postgresql": {
                "host": "localhost",
                "port": 5432,
                "database": "videomatcher",
                "user": "postgres",
                "password": "password",
                "vector_dimension": 2560
            }
        },
        "api_key": "your-dashscope-key"
    }
)

storage = PostgreSQLStorage(config)
storage.connect()

# 基础操作
storage.save("video_id", {"title": "视频", "vector": [...]})
data = storage.load("video_id")

# 向量搜索
results = storage.search_by_similarity(query_vector, top_k=10)

# 智能搜索
results = storage.search_by_query_text("查询文案", top_k=50)
```

## 🧪 运行示例

```bash
# 设置环境变量
export DASHSCOPE_API_KEY="your-api-key"

# 运行索引示例
uv run python examples/index_video_example.py

# 运行搜索示例
uv run python examples/search_video_example.py
```

## 📁 数据模型

### VideoMetadata
```python
@dataclass
class VideoMetadata:
    video_id: str           # 视频唯一标识
    title: str             # 标题
    description: Optional[str]  # 描述
    duration: Optional[float]   # 时长(秒)
    file_path: Optional[str]    # 文件路径
    tags: List[str]        # 标签
```

### VideoAnalysisResult
```python
@dataclass
class VideoAnalysisResult:
    video_id: str                    # 视频ID
    video_embedding: np.ndarray     # 主向量 (2560维)
    description: str                 # 内容描述
    description_embedding: np.ndarray  # 描述向量
    sentiment: str                   # 情感 (positive/negative/neutral)
    sentiment_embedding: np.ndarray  # 情感向量
    scenes: List[str]               # 场景列表
```

## 🤝 贡献

欢迎提交 Issue 和 Pull Request！

## 📄 许可证

MIT License

## 🙏 致谢

感谢阿里云 DashScope 提供的 Qwen 大模型支持！
