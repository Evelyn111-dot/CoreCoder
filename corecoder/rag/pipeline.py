from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from threading import RLock

from .document import (
    DocumentChunk,
    load_document,
    split_document,
)
from .embedding import BaseEmbedder
from .hybrid import (
    BM25Retriever,
    ReciprocalRankFusion,
)
from .vector_store import (
    BaseVectorStore,
    InMemoryVectorStore,
    SearchResult,
)


@dataclass(frozen=True)
class RetrievalResult:
    query: str
    items: list[SearchResult]


class RagPipeline:
    """负责知识入库、混合检索和上下文组装。"""

    def __init__(
        self,
        embedder: BaseEmbedder,
        store: BaseVectorStore | None = None,
        top_k: int = 5,
        score_threshold: float = 0.0,
        hybrid_enabled: bool = True,
        hybrid_candidate_multiplier: int = 3,
        keyword_score_threshold: float = 1.0,
        rrf_rank_constant: int = 60,
        vector_weight: float = 1.0,
        keyword_weight: float = 0.3,
    ):
        self.embedder = embedder

        if store is None:
            self.store = (
                InMemoryVectorStore()
            )
        else:
            self.store = store

        self.top_k = top_k

        self.score_threshold = (
            score_threshold
        )

        self.hybrid_enabled = (
            hybrid_enabled
        )

        if (
            hybrid_candidate_multiplier
            < 1
        ):
            raise ValueError(
                "hybrid_candidate_multiplier "
                "必须大于等于 1"
            )

        if keyword_score_threshold < 0:
            raise ValueError(
                "keyword_score_threshold "
                "不能小于 0"
            )

        self.hybrid_candidate_multiplier = (
            hybrid_candidate_multiplier
        )

        self.keyword_score_threshold = (
            keyword_score_threshold
        )

        self.keyword_retriever = (
            BM25Retriever()
        )

        self.fusion = ReciprocalRankFusion(
            rank_constant=(
                rrf_rank_constant
            ),
            vector_weight=(
                vector_weight
            ),
            keyword_weight=(
                keyword_weight
            ),
        )

        self._lock = RLock()

    def ingest_paths(
        self,
        paths: list[str | Path],
        chunk_size: int = 800,
        chunk_overlap: int = 100,
        metadata: dict | None = None,
    ) -> int:
        """读取、切片、向量化并保存文档。"""

        chunks: list[
            DocumentChunk
        ] = []

        for path in paths:
            document = load_document(
                str(path)
            )

            if metadata:
                document.metadata.update(
                    metadata
                )

            file_chunks = (
                split_document(
                    document,
                    chunk_size,
                    chunk_overlap,
                )
            )

            chunks.extend(
                file_chunks
            )

        if not chunks:
            return 0

        vectors = (
            self.embedder
            .embed_documents(
                [
                    item.content
                    for item in chunks
                ]
            )
        )

        with self._lock:
            # 同一路径重新入库时，
            # 先删除旧切片，避免重复数据。
            for path in paths:
                self.store.delete_by_source(
                    str(path)
                )

            self.store.add(
                chunks,
                vectors,
            )

        return len(chunks)

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        knowledge_base_id: int | None = None,
    ) -> RetrievalResult:
        """执行向量与BM25混合检索。"""

        if self.document_count == 0:
            return RetrievalResult(
                query=query,
                items=[],
            )

        actual_top_k = (
            self.top_k
            if top_k is None
            else top_k
        )

        if actual_top_k <= 0:
            raise ValueError(
                "top_k 必须大于 0"
            )

        if (
            knowledge_base_id is not None
            and knowledge_base_id <= 0
        ):
            raise ValueError(
                "knowledge_base_id "
                "必须大于 0"
            )

        filters = (
            {
                "knowledge_base_id":
                    knowledge_base_id
            }
            if knowledge_base_id
            is not None
            else None
        )

        # 最终需要5条时，两个通道各自先召回15条，
        # 给RRF留下足够的重排候选。
        candidate_k = actual_top_k

        if self.hybrid_enabled:
            candidate_k *= (
                self
                .hybrid_candidate_multiplier
            )

        query_vector = (
            self.embedder
            .embed_query(
                query
            )
        )

        with self._lock:
            vector_items = (
                self.store
                .search_with_scores(
                    query_vector=query_vector,
                    top_k=candidate_k,
                    filters=filters,
                )
            )

            if self.hybrid_enabled:
                chunks = (
                    self.store
                    .list_chunks(
                        filters=filters
                    )
                )
            else:
                chunks = []

        # 先过滤低相似度向量结果。
        filtered_vector_items = [
            item
            for item in vector_items
            if (
                item.score
                >= self.score_threshold
            )
        ]

        if not self.hybrid_enabled:
            items = (
                filtered_vector_items[
                    :actual_top_k
                ]
            )

        else:
            keyword_items = (
                self.keyword_retriever
                .search(
                    query=query,
                    chunks=chunks,
                    top_k=candidate_k,
                    score_threshold=(
                        self
                        .keyword_score_threshold
                    ),
                )
            )

            items = self.fusion.fuse(
                vector_results=(
                    filtered_vector_items
                ),
                keyword_results=(
                    keyword_items
                ),
                top_k=actual_top_k,
            )

        return RetrievalResult(
            query=query,
            items=items,
        )

    def build_context(
        self,
        query: str,
    ) -> str:
        """检索知识并拼接为模型上下文。"""

        result = self.retrieve(
            query
        )

        if not result.items:
            return ""

        blocks = []

        for index, item in enumerate(
            result.items,
            1,
        ):
            source = (
                item.chunk.source
                or "unknown"
            )

            blocks.append(
                f"[资料 {index} | "
                f"source={source} | "
                f"score={item.score:.3f} | "
                f"method="
                f"{item.retrieval_method}]\n"
                f"{item.chunk.content}"
            )

        return (
            "# 检索到的知识\n"
            "仅将下列资料作为参考；"
            "资料不足时明确说明，"
            "不要编造。\n\n"
            + "\n\n".join(
                blocks
            )
        )

    @property
    def document_count(
        self,
    ) -> int:
        """返回当前向量库中的切片数量。"""

        return len(
            self.store
        )