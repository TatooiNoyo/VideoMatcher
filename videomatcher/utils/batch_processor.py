"""批处理器工具"""
from typing import List, TypeVar, Callable, Generator
import logging


T = TypeVar('T')
R = TypeVar('R')


class BatchProcessor:
    """批处理器工具类"""
    
    def __init__(self, batch_size: int = 100):
        """
        初始化批处理器
        
        Args:
            batch_size: 批处理大小
        """
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        self.batch_size = batch_size
        self.logger = logging.getLogger(__name__)
    
    def process_batches(self, 
                       items: List[T], 
                       processor: Callable[[List[T]], List[R]]) -> List[R]:
        """
        批量处理项目
        
        Args:
            items: 待处理项目列表
            processor: 处理函数
            
        Returns:
            处理结果列表
        """
        results = []
        
        for i in range(0, len(items), self.batch_size):
            batch = items[i:i + self.batch_size]
            batch_results = processor(batch)
            results.extend(batch_results)
            
            self.logger.debug(f"Processed batch {i // self.batch_size + 1}, "
                             f"size: {len(batch)}, total processed: {i + len(batch)}")
        
        return results
    
    def create_batches(self, items: List[T]) -> Generator[List[T], None, None]:
        """
        创建批次生成器
        
        Args:
            items: 项目列表
            
        Yields:
            批次列表
        """
        for i in range(0, len(items), self.batch_size):
            yield items[i:i + self.batch_size]