from __future__ import annotations

import json
import math
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass

from .document import DocumentChunk


@dataclass(frozen=True)
class SearchResult:
    chunk: DocumentChunk

    # 最终对外返回的排序分数。
    # 纯向量检索时是余弦相似度，
    # 混合检索时是归一化后的RRF分数。
    score: float

    # 原始向量相似度。
    vector_score: float | None = None

    # 原始BM25分数。
    keyword_score: float | None = None

    # vector、keyword或者hybrid。
    retrieval_method: str = "vector"


class BaseVectorStore(ABC):
    """向量存储统一接口。"""

    @abstractmethod
    def add(
            self,
            chunks: list[DocumentChunk],
            vectors: list[list[float]],
    ) -> None:
        """保存文档切片及其向量。"""

    @abstractmethod
    def search(
            self,
            query_vector: list[float],
            top_k: int = 5,
    ) -> list[DocumentChunk]:
        """检索相似文档。"""

    @abstractmethod
    def search_with_scores(
            self,
            query_vector: list[float],
            top_k: int = 5,
            filters: dict | None = None,
    ) -> list[SearchResult]:
        """检索相似文档并返回相似度。"""

    @abstractmethod
    def delete_by_source(
            self,
            source: str,
    ) -> None:
        """删除同一来源产生的全部切片。"""

    @abstractmethod
    def list_chunks(
        self,
        filters: dict | None = None,
    ) -> list[DocumentChunk]:
        """列出用于关键词检索的文档切片。"""

    @abstractmethod
    def __len__(self) -> int:
        """返回当前存储中的切片数量。"""


class InMemoryVectorStore(BaseVectorStore):
    """内存向量存储，主要用于测试。"""

    def __init__(self):
        self._items: list[
            tuple[
                DocumentChunk,
                list[float],
            ]
        ] = []

    def add(
            self,
            chunks: list[DocumentChunk],
            vectors: list[list[float]],
    ) -> None:
        if len(chunks) != len(vectors):
            raise ValueError(
                "chunks 和 vectors 数量不一致"
            )

        if not chunks:
            return

        dimension = len(vectors[0])

        for vector in vectors:
            if len(vector) != dimension:
                raise ValueError(
                    "向量维度不一致"
                )

        self._items.extend(
            zip(chunks, vectors)
        )

    def search(
            self,
            query_vector: list[float],
            top_k: int = 5,
    ) -> list[DocumentChunk]:
        if not query_vector:
            raise ValueError(
                "query_vector 不能为空"
            )

        if top_k <= 0:
            raise ValueError(
                "top_k 必须大于 0"
            )

        results = []

        for chunk, vector in self._items:
            score = self._cosine_similarity(
                query_vector,
                vector,
            )

            results.append(
                (score, chunk)
            )

        results.sort(
            key=lambda item: item[0],
            reverse=True,
        )

        return [
            chunk
            for _, chunk in results[:top_k]
        ]

    def search_with_scores(
        self,
        query_vector: list[float],
        top_k: int = 5,
        filters: dict | None = None,
    ) -> list[SearchResult]:
        if (
            not query_vector
            or top_k <= 0
        ):
            raise ValueError(
                "query_vector 不能为空且 "
                "top_k 必须大于 0"
            )

        candidates = self._items

        if filters:
            candidates = [
                (chunk, vector)
                for chunk, vector
                in self._items
                if all(
                    chunk.metadata.get(
                        key
                    ) == expected_value
                    for (
                        key,
                        expected_value,
                    )
                    in filters.items()
                )
            ]

        ranked = []

        for chunk, vector in candidates:
            score = (
                self._cosine_similarity(
                    query_vector,
                    vector,
                )
            )

            ranked.append(
                SearchResult(
                    chunk=chunk,
                    score=score,
                    vector_score=score,
                )
            )

        return sorted(
            ranked,
            key=lambda item: (
                item.score
            ),
            reverse=True,
        )[:top_k]

    def delete_by_source(
            self,
            source: str,
    ) -> None:
        self._items = [
            item
            for item in self._items
            if item[0].source != source
        ]

    def list_chunks(
        self,
        filters: dict | None = None,
    ) -> list[DocumentChunk]:
        chunks = [
            chunk
            for chunk, _ in self._items
        ]

        if not filters:
            return chunks

        return [
            chunk
            for chunk in chunks
            if all(
                chunk.metadata.get(
                    key
                ) == value
                for key, value
                in filters.items()
            )
        ]

    def clear(self) -> None:
        self._items.clear()

    def __len__(self) -> int:
        return len(self._items)

    @staticmethod
    def _cosine_similarity(
            vector_a: list[float],
            vector_b: list[float],
    ) -> float:
        if len(vector_a) != len(vector_b):
            raise ValueError(
                "向量维度不一致"
            )

        dot_product = sum(
            a * b
            for a, b in zip(
                vector_a,
                vector_b,
            )
        )

        norm_a = math.sqrt(
            sum(
                value * value
                for value in vector_a
            )
        )

        norm_b = math.sqrt(
            sum(
                value * value
                for value in vector_b
            )
        )

        if norm_a == 0 or norm_b == 0:
            return 0.0

        return dot_product / (
                norm_a * norm_b
        )


class QdrantVectorStore(BaseVectorStore):
    """使用本地Qdrant持久化文档切片和向量。"""

    def __init__(
            self,
            path: str,
            collection_name: str = (
                    "corecoder_chunks"
            ),
    ):
        try:
            from qdrant_client import (
                QdrantClient,
            )
        except ImportError as error:
            raise RuntimeError(
                "使用QdrantVectorStore需要"
                "安装qdrant-client"
            ) from error

        self._client = QdrantClient(
            path=path
        )

        self.collection_name = (
            collection_name
        )

    def _collection_exists(self) -> bool:
        return self._client.collection_exists(
            self.collection_name
        )

    def _ensure_collection(
            self,
            dimension: int,
    ) -> None:
        """
        集合不存在时创建集合。

        已经存在时检查向量维度是否一致。
        """
        if self._collection_exists():
            collection = (
                self._client.get_collection(
                    self.collection_name
                )
            )

            configured_size = (
                collection
                .config
                .params
                .vectors
                .size
            )

            if configured_size != dimension:
                raise ValueError(
                    "Embedding向量维度与"
                    "现有Qdrant集合不一致："
                    f"现有={configured_size}，"
                    f"本次={dimension}"
                )

            return

        from qdrant_client import models

        self._client.create_collection(
            collection_name=(
                self.collection_name
            ),
            vectors_config=(
                models.VectorParams(
                    size=dimension,
                    distance=(
                        models.Distance.COSINE
                    ),
                )
            ),
        )

    @staticmethod
    def _safe_metadata(
            metadata: dict,
    ) -> dict:
        """
        将Path等对象转换成Qdrant可以保存的JSON值。
        """
        return json.loads(
            json.dumps(
                metadata,
                ensure_ascii=False,
                default=str,
            )
        )

    @staticmethod
    def _point_id(
            chunk: DocumentChunk,
    ) -> str:
        """
        根据来源和切片元数据生成稳定ID。

        同一个文档切片再次写入时会覆盖旧数据，
        而不是不断产生重复向量。
        """
        raw = json.dumps(
            {
                "source": chunk.source,
                "metadata": chunk.metadata,
            },
            ensure_ascii=False,
            sort_keys=True,
            default=str,
        )

        return str(
            uuid.uuid5(
                uuid.NAMESPACE_URL,
                raw,
            )
        )

    def add(
            self,
            chunks: list[DocumentChunk],
            vectors: list[list[float]],
    ) -> None:
        if len(chunks) != len(vectors):
            raise ValueError(
                "chunks 和 vectors 数量不一致"
            )

        if not chunks:
            return

        dimension = len(vectors[0])

        if dimension == 0:
            raise ValueError(
                "向量不能为空"
            )

        if any(
                len(vector) != dimension
                for vector in vectors
        ):
            raise ValueError(
                "向量维度不一致"
            )

        self._ensure_collection(
            dimension
        )

        from qdrant_client import models

        points = [
            models.PointStruct(
                id=self._point_id(chunk),
                vector=vector,
                payload={
                    "content": chunk.content,
                    "source": chunk.source,
                    "metadata": (
                        self._safe_metadata(
                            chunk.metadata
                        )
                    ),
                },
            )
            for chunk, vector in zip(
                chunks,
                vectors,
            )
        ]

        self._client.upsert(
            collection_name=(
                self.collection_name
            ),
            points=points,
            wait=True,
        )

    def search(
            self,
            query_vector: list[float],
            top_k: int = 5,
    ) -> list[DocumentChunk]:
        results = self.search_with_scores(
            query_vector=query_vector,
            top_k=top_k,
        )

        return [
            result.chunk
            for result in results
        ]

    def search_with_scores(
            self,
            query_vector: list[float],
            top_k: int = 5,
            filters: dict | None = None,
    ) -> list[SearchResult]:
        if not query_vector:
            raise ValueError(
                "query_vector 不能为空"
            )

        if top_k <= 0:
            raise ValueError(
                "top_k 必须大于 0"
            )

        if not self._collection_exists():
            return []

        from qdrant_client import models

        query_filter = None

        if filters:
            query_filter = models.Filter(
                must=[
                    models.FieldCondition(
                        key=(
                            f"metadata.{key}"
                        ),
                        match=(
                            models.MatchValue(
                                value=value
                            )
                        ),
                    )
                    for key, value
                    in filters.items()
                ]
            )

        response = (
            self._client.query_points(
                collection_name=(
                    self.collection_name
                ),
                query=query_vector,
                query_filter=query_filter,
                limit=top_k,
                with_payload=True,
            )
        )
        results = []

        for point in response.points:
            payload = (
                point.payload
                or {}
            )

            score = float(
                point.score
            )

            results.append(
                SearchResult(
                    chunk=DocumentChunk(
                        content=str(
                            payload.get(
                                "content",
                                "",
                            )
                        ),
                        source=str(
                            payload.get(
                                "source",
                                "",
                            )
                        ),
                        metadata=dict(
                            payload.get(
                                "metadata"
                            )
                            or {}
                        ),
                    ),
                    score=score,
                    vector_score=score,
                    retrieval_method=(
                        "vector"
                    ),
                )
            )

        return results

    def delete_by_source(
            self,
            source: str,
    ) -> None:
        if not self._collection_exists():
            return

        from qdrant_client import models

        self._client.delete(
            collection_name=(
                self.collection_name
            ),
            points_selector=(
                models.FilterSelector(
                    filter=models.Filter(
                        must=[
                            models.FieldCondition(
                                key="source",
                                match=(
                                    models.MatchValue(
                                        value=source
                                    )
                                ),
                            )
                        ]
                    )
                )
            ),
            wait=True,
        )

    def clear(self) -> None:
        """删除整个向量集合。"""
        if self._collection_exists():
            self._client.delete_collection(
                self.collection_name
            )

    def list_chunks(
        self,
        filters: dict | None = None,
    ) -> list[DocumentChunk]:
        """从Qdrant分页读取指定知识库的Chunk。"""

        if not self._collection_exists():
            return []

        from qdrant_client import models

        query_filter = None

        if filters:
            query_filter = models.Filter(
                must=[
                    models.FieldCondition(
                        key=(
                            f"metadata.{key}"
                        ),
                        match=(
                            models.MatchValue(
                                value=value
                            )
                        ),
                    )
                    for key, value
                    in filters.items()
                ]
            )

        chunks: list[
            DocumentChunk
        ] = []

        offset = None

        while True:
            points, offset = (
                self._client.scroll(
                    collection_name=(
                        self.collection_name
                    ),
                    scroll_filter=(
                        query_filter
                    ),
                    limit=256,
                    offset=offset,
                    with_payload=True,
                    with_vectors=False,
                )
            )

            for point in points:
                payload = (
                    point.payload
                    or {}
                )

                chunks.append(
                    DocumentChunk(
                        content=str(
                            payload.get(
                                "content",
                                "",
                            )
                        ),
                        source=str(
                            payload.get(
                                "source",
                                "",
                            )
                        ),
                        metadata=dict(
                            payload.get(
                                "metadata"
                            )
                            or {}
                        ),
                    )
                )

            if offset is None:
                break

        return chunks

    def __len__(self) -> int:
        if not self._collection_exists():
            return 0

        result = self._client.count(
            collection_name=(
                self.collection_name
            ),
            exact=True,
        )

        return int(result.count)
