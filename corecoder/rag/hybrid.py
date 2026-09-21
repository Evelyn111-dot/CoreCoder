"""
中英文分词
BM25关键词打分
向量结果和关键词结果去重
RRF融合排序
"""
from __future__ import annotations

import json
import math
import re
from collections import Counter

from .document import DocumentChunk
from .vector_store import SearchResult


_TOKEN_PATTERN = re.compile(
    r"[a-zA-Z0-9_]+|[\u4e00-\u9fff]+"
)


def tokenize(text: str) -> list[str]:
    """为中英文混合知识库生成轻量词项。"""

    tokens: list[str] = []

    for value in _TOKEN_PATTERN.findall(
        text.lower()
    ):
        if value.isascii():
            tokens.append(value)
            continue

        # 中文没有天然空格，使用二元词切分。
        # 不使用大量中文单字，避免常见单字造成误召回。
        if len(value) == 1:
            tokens.append(value)
        else:
            tokens.extend(
                value[index:index + 2]
                for index in range(
                    len(value) - 1
                )
            )

    return tokens


def chunk_key(
    chunk: DocumentChunk,
) -> str:
    """生成跨召回通道一致的Chunk标识。"""

    return json.dumps(
        {
            "source": chunk.source,
            "metadata": chunk.metadata,
            "content": chunk.content,
        },
        ensure_ascii=False,
        sort_keys=True,
        default=str,
    )


class BM25Retriever:
    """在一组Chunk上执行BM25关键词检索。"""

    def __init__(
        self,
        k1: float = 1.5,
        b: float = 0.75,
    ):
        if k1 <= 0:
            raise ValueError(
                "k1 必须大于 0"
            )

        if not 0 <= b <= 1:
            raise ValueError(
                "b 必须在 0 到 1 之间"
            )

        self.k1 = k1
        self.b = b

    def search(
        self,
        query: str,
        chunks: list[DocumentChunk],
        top_k: int,
        score_threshold: float = 0.0,
    ) -> list[SearchResult]:
        if top_k <= 0:
            raise ValueError(
                "top_k 必须大于 0"
            )

        # 去重但保持原始顺序。
        query_terms = list(
            dict.fromkeys(
                tokenize(query)
            )
        )

        if (
            not query_terms
            or not chunks
        ):
            return []

        documents = [
            tokenize(chunk.content)
            for chunk in chunks
        ]

        average_length = (
            sum(
                map(len, documents)
            )
            / len(documents)
        ) or 1.0

        # 统计每个词出现在多少份Chunk中。
        document_frequency = Counter()

        for tokens in documents:
            document_frequency.update(
                set(tokens)
            )

        total = len(documents)

        # 查询词较多时至少命中两个，
        # 避免只因为一个常见词就返回资料。
        required_matches = (
            1
            if len(query_terms) <= 2
            else 2
        )

        ranked: list[
            SearchResult
        ] = []

        for chunk, tokens in zip(
            chunks,
            documents,
        ):
            frequencies = Counter(
                tokens
            )

            length = len(tokens)
            score = 0.0
            matched_terms = 0

            for term in query_terms:
                frequency = (
                    frequencies.get(
                        term,
                        0,
                    )
                )

                if frequency == 0:
                    continue

                matched_terms += 1

                frequency_in_docs = (
                    document_frequency[
                        term
                    ]
                )

                inverse_document_frequency = (
                    math.log(
                        1.0
                        + (
                            total
                            - frequency_in_docs
                            + 0.5
                        )
                        / (
                            frequency_in_docs
                            + 0.5
                        )
                    )
                )

                denominator = (
                    frequency
                    + self.k1
                    * (
                        1.0
                        - self.b
                        + self.b
                        * length
                        / average_length
                    )
                )

                score += (
                    inverse_document_frequency
                    * (
                        frequency
                        * (self.k1 + 1.0)
                    )
                    / denominator
                )

            if (
                matched_terms
                >= required_matches
                and score
                >= score_threshold
                and score > 0
            ):
                ranked.append(
                    SearchResult(
                        chunk=chunk,
                        score=score,
                        keyword_score=score,
                        retrieval_method=(
                            "keyword"
                        ),
                    )
                )

        return sorted(
            ranked,
            key=lambda item: (
                item.score
            ),
            reverse=True,
        )[:top_k]


class ReciprocalRankFusion:
    """使用RRF合并向量排序和关键词排序。"""

    def __init__(
        self,
        rank_constant: int = 60,
        vector_weight: float = 1.0,
        keyword_weight: float = 1.0,
    ):
        if rank_constant <= 0:
            raise ValueError(
                "rank_constant 必须大于 0"
            )

        if (
            vector_weight < 0
            or keyword_weight < 0
        ):
            raise ValueError(
                "融合权重不能小于 0"
            )

        if (
            vector_weight
            + keyword_weight
            == 0
        ):
            raise ValueError(
                "至少一个融合权重必须大于 0"
            )

        self.rank_constant = (
            rank_constant
        )

        self.vector_weight = (
            vector_weight
        )

        self.keyword_weight = (
            keyword_weight
        )

    def fuse(
        self,
        vector_results: list[
            SearchResult
        ],
        keyword_results: list[
            SearchResult
        ],
        top_k: int,
    ) -> list[SearchResult]:
        if top_k <= 0:
            raise ValueError(
                "top_k 必须大于 0"
            )

        scores: dict[
            str,
            float,
        ] = {}

        chunks: dict[
            str,
            DocumentChunk,
        ] = {}

        vector_scores: dict[
            str,
            float,
        ] = {}

        keyword_scores: dict[
            str,
            float,
        ] = {}

        self._accumulate(
            vector_results,
            self.vector_weight,
            scores,
            chunks,
            vector_scores,
        )

        self._accumulate(
            keyword_results,
            self.keyword_weight,
            scores,
            chunks,
            keyword_scores,
        )

        # 理论最大RRF分数，用于归一化到0~1。
        maximum = (
            self.vector_weight
            + self.keyword_weight
        ) / (
            self.rank_constant + 1
        )

        ranked = sorted(
            scores,
            key=lambda key: (
                scores[key]
            ),
            reverse=True,
        )[:top_k]

        results = []

        for key in ranked:
            in_vector = (
                key in vector_scores
            )

            in_keyword = (
                key in keyword_scores
            )

            if (
                in_vector
                and in_keyword
            ):
                method = "hybrid"

            elif in_vector:
                method = "vector"

            else:
                method = "keyword"

            results.append(
                SearchResult(
                    chunk=chunks[key],
                    score=(
                        scores[key]
                        / maximum
                    ),
                    vector_score=(
                        vector_scores.get(
                            key
                        )
                    ),
                    keyword_score=(
                        keyword_scores.get(
                            key
                        )
                    ),
                    retrieval_method=(
                        method
                    ),
                )
            )

        return results

    def _accumulate(
        self,
        results: list[
            SearchResult
        ],
        weight: float,
        scores: dict[str, float],
        chunks: dict[
            str,
            DocumentChunk,
        ],
        channel_scores: dict[
            str,
            float,
        ],
    ) -> None:
        if weight == 0:
            return

        for rank, result in enumerate(
            results,
            1,
        ):
            key = chunk_key(
                result.chunk
            )

            chunks[key] = (
                result.chunk
            )

            channel_scores[key] = (
                result.score
            )

            scores[key] = (
                scores.get(
                    key,
                    0.0,
                )
                + weight
                / (
                    self.rank_constant
                    + rank
                )
            )