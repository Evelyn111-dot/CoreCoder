from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Sequence

from .vector_store import SearchResult


_CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")


@dataclass(frozen=True)
class BuiltContext:
    """一次RAG上下文构建的结果与统计信息。"""

    content: str
    source_count: int
    estimated_tokens: int
    truncated: bool
    skipped_duplicates: int


class ContextBuilder:
    """将排好序的检索结果整理为可交给LLM的上下文。"""

    HEADER = (
        "# 检索到的知识\n"
        "只能根据下列资料回答；资料不足时明确说明，"
        "不要编造知识库中不存在的规则。"
    )

    def __init__(
        self,
        max_tokens: int = 4_000,
        max_chunks: int = 10,
    ):
        if max_tokens < 100:
            raise ValueError("max_tokens必须大于等于100")

        if max_chunks <= 0:
            raise ValueError("max_chunks必须大于0")

        self.max_tokens = max_tokens
        self.max_chunks = max_chunks

    def build(
        self,
        results: Sequence[SearchResult],
    ) -> BuiltContext:
        if not results:
            return BuiltContext(
                content="",
                source_count=0,
                estimated_tokens=0,
                truncated=False,
                skipped_duplicates=0,
            )

        parts = [self.HEADER]
        used_tokens = self.estimate_tokens(self.HEADER)

        seen: set[str] = set()
        source_count = 0
        skipped_duplicates = 0
        truncated = False

        for item in results:
            key = self._dedupe_key(item)

            if key in seen:
                skipped_duplicates += 1
                continue

            seen.add(key)

            if source_count >= self.max_chunks:
                truncated = True
                break

            block = self._format_block(
                source_count + 1,
                item,
            )

            block_tokens = self.estimate_tokens(block)
            separator_tokens = self.estimate_tokens("\n\n")

            remaining = (
                self.max_tokens
                - used_tokens
                - separator_tokens
            )

            if block_tokens > remaining:
                truncated = True

                # 最高排名资料即使很长也应该保留，
                # 不能直接得到空上下文。
                if source_count == 0 and remaining > 20:
                    block = self._fit_to_budget(
                        block,
                        remaining,
                    )

                    if block:
                        parts.append(block)
                        source_count += 1

                        used_tokens += (
                            separator_tokens
                            + self.estimate_tokens(block)
                        )

                break

            parts.append(block)
            source_count += 1
            used_tokens += separator_tokens + block_tokens

        content = (
            "\n\n".join(parts)
            if source_count
            else ""
        )

        return BuiltContext(
            content=content,
            source_count=source_count,
            estimated_tokens=self.estimate_tokens(content),
            truncated=truncated,
            skipped_duplicates=skipped_duplicates,
        )

    @staticmethod
    def _dedupe_key(
        item: SearchResult,
    ) -> str:
        metadata = item.chunk.metadata or {}

        document_id = metadata.get("document_id")
        chunk_index = metadata.get("chunk_index")

        if (
            document_id is not None
            and chunk_index is not None
        ):
            return (
                f"document:{document_id}:"
                f"chunk:{chunk_index}"
            )

        normalized = " ".join(
            item.chunk.content.split()
        ).lower()

        return (
            f"source:{item.chunk.source}|"
            f"content:{normalized}"
        )

    @staticmethod
    def _format_block(
        index: int,
        item: SearchResult,
    ) -> str:
        metadata = item.chunk.metadata or {}

        source = (
            metadata.get("file_name")
            or item.chunk.source
            or "unknown"
        )

        section = (
            metadata.get("section")
            or "未标注章节"
        )

        document_id = metadata.get(
            "document_id",
            "unknown",
        )

        return (
            f"[资料 {index}]\n"
            f"来源：{source}\n"
            f"章节：{section}\n"
            f"文档ID：{document_id}\n"
            f"检索方式：{item.retrieval_method}\n"
            f"相关分数：{item.score:.4f}\n"
            f"内容：\n{item.chunk.content}"
        )

    @staticmethod
    def estimate_tokens(
        text: str,
    ) -> int:
        """近似估算Token，用于预算保护。"""

        if not text:
            return 0

        cjk_count = len(
            _CJK_RE.findall(text)
        )

        other_count = len(text) - cjk_count

        return (
            math.ceil(cjk_count / 1.5)
            + math.ceil(other_count / 3.4)
        )

    def _fit_to_budget(
        self,
        text: str,
        token_budget: int,
    ) -> str:
        suffix = "\n……[内容因Token预算被截断]"
        suffix_tokens = self.estimate_tokens(suffix)

        if token_budget <= suffix_tokens:
            return ""

        low = 0
        high = len(text)

        while low < high:
            middle = (low + high + 1) // 2
            candidate = text[:middle] + suffix

            if (
                self.estimate_tokens(candidate)
                <= token_budget
            ):
                low = middle
            else:
                high = middle - 1

        return text[:low].rstrip() + suffix