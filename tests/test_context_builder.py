from corecoder.rag import (
    ContextBuilder,
    DocumentChunk,
    SearchResult,
)


def make_result(
    content: str,
    source: str,
    document_id: int,
    chunk_index: int,
    score: float = 0.9,
) -> SearchResult:
    """构造测试需要的检索结果。"""

    return SearchResult(
        chunk=DocumentChunk(
            content=content,
            source=source,
            metadata={
                "document_id": document_id,
                "chunk_index": chunk_index,
                "file_name": source,
                "section": "测试章节",
            },
        ),
        score=score,
        retrieval_method="hybrid",
    )


def test_empty_results_return_empty_context():
    """没有检索结果时应返回空上下文。"""

    context = ContextBuilder().build([])

    assert context.content == ""
    assert context.source_count == 0
    assert context.estimated_tokens == 0
    assert context.truncated is False


def test_duplicate_chunk_is_only_included_once():
    """同一个Chunk被多路召回时只能进入上下文一次。"""

    item = make_result(
        content="同一条规则",
        source="rules.md",
        document_id=1,
        chunk_index=0,
    )

    context = ContextBuilder().build(
        [item, item]
    )

    assert context.source_count == 1
    assert context.skipped_duplicates == 1
    assert context.content.count("同一条规则") == 1


def test_max_chunks_keeps_highest_ranked_results():
    """超过数量限制时应保留排名更靠前的资料。"""

    items = [
        make_result(
            "第一名",
            "one.md",
            1,
            0,
        ),
        make_result(
            "第二名",
            "two.md",
            2,
            0,
        ),
        make_result(
            "第三名",
            "three.md",
            3,
            0,
        ),
    ]

    context = ContextBuilder(
        max_chunks=2
    ).build(items)

    assert context.source_count == 2
    assert "第一名" in context.content
    assert "第二名" in context.content
    assert "第三名" not in context.content
    assert context.truncated is True


def test_token_budget_truncates_oversized_first_chunk():
    """第一名资料过长时应截断，而不是直接删除。"""

    item = make_result(
        content="规则内容" * 2_000,
        source="long.md",
        document_id=1,
        chunk_index=0,
    )

    builder = ContextBuilder(
        max_tokens=200
    )

    context = builder.build([item])

    assert context.source_count == 1
    assert context.estimated_tokens <= 200
    assert context.truncated is True
    assert "Token预算被截断" in context.content


def test_context_preserves_source_metadata():
    """进入模型的上下文应保留资料来源。"""

    context = ContextBuilder().build(
        [
            make_result(
                content="具体规则",
                source="policy.pdf",
                document_id=8,
                chunk_index=3,
            )
        ]
    )

    assert "来源：policy.pdf" in context.content
    assert "章节：测试章节" in context.content
    assert "文档ID：8" in context.content
    assert "检索方式：hybrid" in context.content