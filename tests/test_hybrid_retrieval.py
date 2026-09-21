from corecoder.rag import (
    BM25Retriever,
    DocumentChunk,
    InMemoryVectorStore,
    RagPipeline,
    ReciprocalRankFusion,
    SearchResult,
)


class ConstantEmbedder:
    def embed_documents(
        self,
        texts,
    ):
        return [
            [1.0, 0.0]
            for _ in texts
        ]

    def embed_query(
        self,
        text,
    ):
        return [1.0, 0.0]


def test_bm25_prioritizes_exact_engineering_terms():
    retriever = BM25Retriever()

    chunks = [
        DocumentChunk(
            (
                "Critical vulnerabilities "
                "must be fixed within "
                "24 hours."
            ),
            "security.md",
        ),
        DocumentChunk(
            (
                "Normal releases require "
                "an approval record."
            ),
            "release.md",
        ),
    ]

    results = retriever.search(
        (
            "Critical vulnerabilities "
            "24 hours"
        ),
        chunks,
        top_k=2,
        score_threshold=0.1,
    )

    assert (
        results[0].chunk.source
        == "security.md"
    )

    assert (
        results[0].keyword_score
        is not None
    )


def test_rrf_promotes_chunk_found_by_both_channels():
    shared = DocumentChunk(
        "dependency scan",
        "security.md",
    )

    vector_only = DocumentChunk(
        "release window",
        "release.md",
    )

    fusion = ReciprocalRankFusion(
        rank_constant=60
    )

    results = fusion.fuse(
        vector_results=[
            SearchResult(
                shared,
                0.8,
                vector_score=0.8,
            ),
            SearchResult(
                vector_only,
                0.7,
                vector_score=0.7,
            ),
        ],
        keyword_results=[
            SearchResult(
                shared,
                3.0,
                keyword_score=3.0,
                retrieval_method=(
                    "keyword"
                ),
            )
        ],
        top_k=2,
    )

    assert (
        results[0].chunk.source
        == "security.md"
    )

    assert (
        results[0].retrieval_method
        == "hybrid"
    )

    assert (
        0
        < results[0].score
        <= 1
    )


def test_pipeline_keyword_channel_respects_knowledge_base_filter():
    store = InMemoryVectorStore()

    store.add(
        chunks=[
            DocumentChunk(
                (
                    "every pull request "
                    "runs dependency scanning"
                ),
                "engineering.md",
                {
                    "knowledge_base_id": 2
                },
            ),
            DocumentChunk(
                (
                    "every pull request "
                    "earns travel points"
                ),
                "airline.md",
                {
                    "knowledge_base_id": 1
                },
            ),
        ],
        vectors=[
            [1.0, 0.0],
            [1.0, 0.0],
        ],
    )

    pipeline = RagPipeline(
        ConstantEmbedder(),
        store,
        # 故意过滤掉全部向量结果，
        # 验证BM25可以独立召回。
        score_threshold=1.1,
        keyword_score_threshold=0.1,
    )

    result = pipeline.retrieve(
        (
            "dependency scanning "
            "every pull request"
        ),
        top_k=5,
        knowledge_base_id=2,
    )

    assert [
        item.chunk.source
        for item in result.items
    ] == [
        "engineering.md"
    ]

    assert (
        result.items[0]
        .retrieval_method
        == "keyword"
    )