"""流水线对象的预算与复用；不创建、缓存或管理 CUDA Graph。"""


class PipelinePool:
    """按配置持有流水线及其双slot，生命周期随后端实例，不提供淘汰/释放。

    预算仅统计流水线显式持有的缓冲。vLLM管理Graph，实例存活期间保留流水线
    引用以保证Stream/Event及缓冲有效；不实现额外的Graph pin/seal或版本键。
    """

    def __init__(self, budget_bytes, max_entries):
        if (
            not isinstance(budget_bytes, int)
            or budget_bytes < 1
            or not isinstance(max_entries, int)
            or max_entries < 1
        ):
            raise ValueError("budget_bytes and max_entries must be positive integers")
        self.budget_bytes, self.max_entries = budget_bytes, max_entries
        self.entries = {}
        self.hits = self.misses = self.high_water = 0

    def acquire(self, key, size, factory):
        if not isinstance(size, int) or size < 0:
            raise ValueError("size must be a nonnegative integer")
        if key in self.entries:
            previous, value = self.entries[key]
            if size != previous:
                raise ValueError("same key requested with different storage size")
            self.hits += 1
            return value
        used = sum(row[0] for row in self.entries.values())
        if len(self.entries) >= self.max_entries or used + size > self.budget_bytes:
            raise MemoryError(
                f"buffer request={size}, used={used}, budget={self.budget_bytes}, entries={len(self.entries)}/{self.max_entries}"
            )
        value = factory()  # Failure leaves accounting and existing ownership intact.
        self.entries[key] = (size, value)
        self.misses += 1
        self.high_water = max(self.high_water, used + size)
        return value

    def describe(self):
        return dict(
            entries=len(self.entries),
            storage_bytes=sum(row[0] for row in self.entries.values()),
            budget_bytes=self.budget_bytes,
            max_entries=self.max_entries,
            high_water_bytes=self.high_water,
            hits=self.hits,
            misses=self.misses,
        )
