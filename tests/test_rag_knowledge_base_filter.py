from corecoder.rag import DocumentChunk, InMemoryVectorStore


def test_search_only_returns_selected_knowledge_base():
    store = InMemoryVectorStore()
    store.add(
        chunks=[
            DocumentChunk(
                content="航空知识：特惠票免费行李为0千克",
                source="airline.md",
                metadata={"knowledge_base_id": 1},
            ),
            DocumentChunk(
                content="研发规范：日志禁止记录密码",
                source="engineering.md",
                metadata={"knowledge_base_id": 2},
            ),
        ],
        vectors=[
            [1.0, 0.0],
            [1.0, 0.0],
        ],
    )

    results = store.search_with_scores(
        query_vector=[1.0, 0.0],
        top_k=5,
        filters={"knowledge_base_id": 1},
    )

    assert len(results) == 1
    assert results[0].chunk.source == "airline.md"
    assert results[0].chunk.metadata["knowledge_base_id"] == 1


def test_search_returns_empty_for_unmatched_knowledge_base():
    store = InMemoryVectorStore()
    store.add(
        chunks=[
            DocumentChunk(
                content="只属于知识库1",
                source="one.md",
                metadata={"knowledge_base_id": 1},
            )
        ],
        vectors=[[1.0, 0.0]],
    )

    results = store.search_with_scores(
        query_vector=[1.0, 0.0],
        top_k=5,
        filters={"knowledge_base_id": 2},
    )

    assert results == []