#!/usr/bin/env python3
"""
视频搜索示例（多向量加权搜索）
展示如何通过文案查询匹配视频素材

新流程（加权搜索）：
用户文案 → LLM 分析主题和情绪 → 向量化 
       → 与数据库视频的 description_vector/vector/sentiment_vector 
       → 加权计算相似度 → 返回前50结果

加权规则:
- 0.5 * description_vector (文案主题 vs 视频描述向量)
- 0.3 * vector (文案主题 vs 视频主向量)  
- 0.2 * sentiment_vector (文案情绪 vs 视频情感向量)
"""

import sys
import os

# 添加项目根目录到 Python 路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

# 导入核心组件
from videomatcher.components.storage.core import StorageConfig, StorageType
from videomatcher.components.storage.postgresql import PostgreSQLStorage


def search_videos():
    """视频搜索主流程"""
    print("=" * 60)
    print("视频搜索示例（多向量加权搜索）")
    print("=" * 60)

    # 1. 初始化组件
    print("\n[1] 初始化组件...")

    # 从配置文件读取存储配置
    storage_config = StorageConfig(storage_type=StorageType.VECTOR)
    config_data = storage_config.config_data.get("storage", {})
    postgresql_config = config_data.get("postgresql", {})
    config = StorageConfig(
        storage_type=StorageType.VECTOR,
    )

    # 创建存储实例
    storage = PostgreSQLStorage(config)

    if not storage.connect():
        print("  错误: 存储连接失败")
        return

    # 2. 示例查询
    print("\n[2] 视频搜索...")

    queries = [
        "手脚麻痹其实是一种很严重的病，只有傻子手脚麻痹才会拖着，忍着，你就抱着万一好转了的心态，把这个中药成分的胶囊买回家试一试，它是手脚麻木的专用药，手脚麻痹吃它，屈伸不利吃它，颈肩僵硬吃它，没有这些毛病的千万不要吃，我怕你吃了浪费。而且你看，你见过哪家能清清楚楚把作用给你写包装上的，一般的产品是不敢这么标的，它写在上面是要负责任的，是不能虚标的。如果你是手脚麻的厉害，关节疼的钻心，颈肩僵的难受，已经到影响生活了，那就试试这个专为手脚湿痹研发的秦川通痹胶囊，要是不信的话，你就帮我找一个症状明显的人，我来帮你改善，你来帮我们宣传就行，按照说明书的剂量服用，一次3粒，一日3次，坚持下去，你就知道人会有多舒服了。有这个手脚麻木，四肢僵硬问题的朋友，不要再拖了。现在厂家活动，所有产品都是仓库直发，没有中间环节赚差价，买起来更划算，赶紧点击下方链接看看吧。",
    ]

    for query in queries:
        print(f"\n{'=' * 60}")
        print(f"查询: {query}")
        print("=" * 60)

        # 2.1 使用新的智能搜索方法
        # 该方法会自动：
        # 1) 使用 LLM 分析文案的"主题"和"情绪"
        # 2) 将主题和情绪分别向量化
        # 3) 与数据库中的视频向量进行加权相似度计算
        # 4) 返回前50个最匹配的视频
        print("\n[2.1] 多向量加权搜索...")
        print("  - 使用 LLM 分析文案主题和情绪")
        print("  - 向量化后与视频的 description_vector, vector, sentiment_vector 加权对比")

        results = storage.search_by_query_text(
            query_text=query,
            top_k=50,
        )

        # 2.2 显示结果
        print("\n[2.2] 搜索结果:")
        if results:
            print(f"  找到 {len(results)} 个匹配视频:")
            # 只显示前5个结果
            for i, r in enumerate(results[:5], 1):
                item = r['item']
                analysis = r.get('analysis', {})
                print(f"\n  结果 {i} (加权相似度: {r['similarity']:.3f}):")
                print(f"    标题: {item['title']}")
                print(f"    描述: {item['description']}")
                print(f"    情感: {item.get('sentiment', 'N/A')}")
                print(f"    - 分析的主题: {analysis.get('query_topic', 'N/A')}")
                print(f"    - 分析的情绪: {analysis.get('query_sentiment', 'N/A')}")
                print(f"    - description 相似度: {analysis.get('description_similarity', 0):.3f}")
                print(f"    - vector 相似度: {analysis.get('vector_similarity', 0):.3f}")
                print(f"    - sentiment 相似度: {analysis.get('sentiment_similarity', 0):.3f}")
        else:
            print("  未找到匹配视频")

    storage.disconnect()
    print("\n" + "=" * 60)
    print("搜索完成!")
    print("=" * 60)


if __name__ == "__main__":
    search_videos()
