"""
Integration tests for the Retriever: indexes documents into Milvus Lite,
then queries via the actual hybrid_search pipeline.
"""

from unittest.mock import MagicMock, patch

import pytest
import torch
from conftest import CHUNKED_CORPUS, CHUNKED_SAMPLE_DOCS, FakeSparseEmbedding
from langchain_community.embeddings import FakeEmbeddings
from langchain_core.documents import Document
from pymilvus import MilvusClient

from mmore.index.indexer import Indexer
from mmore.rag.model import DenseModelConfig, SparseModelConfig
from mmore.rag.retriever import Retriever

_COLLECTION = "test_col"


@pytest.fixture(scope="module")
def populated_db(tmp_path_factory):
    """Initial Milvus database population."""
    db_path = str(tmp_path_factory.mktemp("retriever_db") / "test.db")

    with patch(
        "mmore.index.indexer.SparseModel.from_config",
        return_value=FakeSparseEmbedding(),
    ):
        client = MilvusClient(db_path, enable_sparse=True)
        indexer = Indexer(
            dense_model_config=DenseModelConfig(model_name="debug"),
            sparse_model_config=SparseModelConfig(
                model_name="naver/splade-cocondenser-selfdistil"
            ),
            client=client,
        )
        indexer.index_documents(CHUNKED_SAMPLE_DOCS, collection_name=_COLLECTION)

    return db_path


@pytest.fixture(scope="module")
def retriever(populated_db):
    """Retriever pointing at the populated DB."""
    client = MilvusClient(populated_db, enable_sparse=True)
    return Retriever(
        dense_model=FakeEmbeddings(size=2048),
        sparse_model=FakeSparseEmbedding(),
        client=client,
        hybrid_search_weight=0.5,
        k=2,
        use_web=False,
        reranker_model=None,
        reranker_tokenizer=None,
    )


@pytest.fixture
def small_batch_retriever(retriever, monkeypatch):
    """Same retriever, with the Milvus row iterator set below the number of chunks
    so that listing the files has to span several batches."""
    monkeypatch.setattr("mmore.rag.retriever._MILVUS_QUERY_MAX_ROWS", 2)
    return retriever


# ---------------------------------------------------------------------------
# retrieve()
# ---------------------------------------------------------------------------


def test_retrieve_hybrid_returns_results(retriever):
    results = retriever.retrieve("capital of France", collection_name=_COLLECTION, k=2)
    assert 1 <= len(results) <= 2
    assert all("text" in r["entity"] for r in results)
    assert all("distance" in r for r in results)


def test_retrieve_dense_only(retriever):
    results = retriever.retrieve(
        "Eiffel Tower", collection_name=_COLLECTION, k=2, search_type="dense"
    )
    assert 1 <= len(results) <= 2


def test_retrieve_sparse_only(retriever):
    results = retriever.retrieve(
        "vector database", collection_name=_COLLECTION, k=2, search_type="sparse"
    )
    assert 1 <= len(results) <= 2


def _query_vectors(retriever, query):
    """A dense query vector equal to a stored chunk's own vector, so the
    dense-only top 1 is known, and that chunk is not the sparse-only top 1."""
    sparse = [retriever.sparse_model.embed_query(query)]
    sparse_top = retriever.client.search(
        collection_name=_COLLECTION,
        data=sparse,
        anns_field="sparse_embedding",
        search_params={"metric_type": "IP"},
        limit=1,
    )[0][0]["id"]
    rows = retriever.client.query(
        collection_name=_COLLECTION,
        filter=f'id != "{sparse_top}"',
        output_fields=["dense_embedding"],
        limit=1,
    )
    return rows[0]["id"], sparse_top, [rows[0]["dense_embedding"]], sparse


@pytest.mark.parametrize("search_type", ["dense", "sparse"])
def test_single_search_type_ranks_by_its_own_model(retriever, search_type):
    dense_top, sparse_top, dense, sparse = _query_vectors(
        retriever, "capital of France"
    )
    with patch.object(
        Retriever, "compute_query_embeddings", return_value=(dense, sparse)
    ):
        results = retriever.retrieve(
            "capital of France",
            collection_name=_COLLECTION,
            k=1,
            search_type=search_type,
        )
    assert results[0]["id"] == (dense_top if search_type == "dense" else sparse_top)


def test_rrf_hybrid_scores_are_reciprocal_ranks(retriever, monkeypatch):
    _, _, dense, sparse = _query_vectors(retriever, "capital of France")
    k = 3

    def ranks(data, field, metric):
        hits = retriever.client.search(
            collection_name=_COLLECTION,
            data=data,
            anns_field=field,
            search_params={"metric_type": metric},
            limit=k,
        )[0]
        return {h["id"]: r for r, h in enumerate(hits, start=1)}

    dense_ranks = ranks(dense, "dense_embedding", "COSINE")
    sparse_ranks = ranks(sparse, "sparse_embedding", "IP")
    expected = {
        i: sum(1 / (60 + r[i]) for r in (dense_ranks, sparse_ranks) if i in r)
        for i in set(dense_ranks) | set(sparse_ranks)
    }

    monkeypatch.setattr(retriever, "hybrid_ranker", "rrf")
    with patch.object(
        Retriever, "compute_query_embeddings", return_value=(dense, sparse)
    ):
        results = retriever.retrieve(
            "capital of France", collection_name=_COLLECTION, k=k
        )
    assert [r["distance"] for r in results] == pytest.approx(
        sorted(expected.values(), reverse=True)[:k]
    )
    for r in results:
        assert r["distance"] == pytest.approx(expected[r["id"]])


def test_weighted_is_the_default_hybrid_ranker(retriever):
    assert retriever.hybrid_ranker == "weighted"
    assert retriever.rrf_k == 60


def test_retrieve_k_zero_returns_empty(retriever):
    results = retriever.retrieve("anything", collection_name=_COLLECTION, k=0)
    assert results == []


def test_retrieve_min_score_filters_all(retriever):
    # FakeEmbeddings cosine scores are well below 2.0
    results = retriever.retrieve(
        "capital", collection_name=_COLLECTION, k=3, min_score=2.0
    )
    assert results == []


def test_retrieve_result_ids_are_known_docs(retriever):
    known_ids = {d.id for d in CHUNKED_SAMPLE_DOCS}
    results = retriever.retrieve("Paris", collection_name=_COLLECTION, k=3)
    for r in results:
        assert r["id"] in known_ids


# ---------------------------------------------------------------------------
# batch_retrieve()
# ---------------------------------------------------------------------------


def test_batch_retrieve_returns_one_list_per_query(retriever):
    queries = ["Paris", "Eiffel Tower", "open-source"]
    results = retriever.batch_retrieve(queries, collection_name=_COLLECTION, k=2)
    assert len(results) == len(queries)
    assert all(isinstance(r, list) for r in results)


def test_batch_retrieve_empty_queries(retriever):
    results = retriever.batch_retrieve([], collection_name=_COLLECTION, k=2)
    assert results == []


# ---------------------------------------------------------------------------
# get_documents_by_ids()
# ---------------------------------------------------------------------------


def test_get_documents_by_ids_returns_correct_docs(retriever):
    docs = retriever.get_documents_by_ids(
        ["doc-paris+1", "doc-milvus+0"], collection_name=_COLLECTION
    )
    assert len(docs) == 2
    returned_ids = {d.metadata["id"] for d in docs}
    assert returned_ids == {"doc-paris+1", "doc-milvus+0"}
    assert all(isinstance(d, Document) for d in docs)


def test_get_documents_by_ids_empty_input(retriever):
    docs = retriever.get_documents_by_ids([], collection_name=_COLLECTION)
    assert docs == []


def test_get_documents_by_ids_unknown_id(retriever):
    docs = retriever.get_documents_by_ids(
        ["nonexistent-id"], collection_name=_COLLECTION
    )
    assert docs == []


# ---------------------------------------------------------------------------
# list_files()
# ---------------------------------------------------------------------------


def test_list_files_returns_all_documents(retriever):
    files = retriever.list_files(collection_name=_COLLECTION)
    returned_ids = {f["id"] for f in files}
    expected_ids = {d.document_id for d in CHUNKED_SAMPLE_DOCS}
    assert returned_ids == expected_ids


@pytest.mark.parametrize("limit", range(1, len(CHUNKED_CORPUS) + 1))
def test_list_files_limit_counts_files(small_batch_retriever, limit):
    """The limit counts distinct files, not chunks."""
    files = small_batch_retriever.list_files(collection_name=_COLLECTION, limit=limit)
    ids = [f["id"] for f in files]

    assert len(ids) == limit
    assert len(set(ids)) == limit
    assert set(ids) <= set(CHUNKED_CORPUS)
    assert ids == sorted(ids)


def test_list_files_is_sorted_by_id(small_batch_retriever):
    files = small_batch_retriever.list_files(collection_name=_COLLECTION)

    assert [f["id"] for f in files] == sorted(f["id"] for f in files)


def test_list_files_returns_all_files_across_batches(small_batch_retriever):
    files = small_batch_retriever.list_files(collection_name=_COLLECTION)

    assert {f["id"]: f["filename"] for f in files} == {
        document_id: f"{document_id}.txt" for document_id in CHUNKED_CORPUS
    }


# ---------------------------------------------------------------------------
# _get_relevant_documents()
# ---------------------------------------------------------------------------


def test_get_relevant_documents_returns_documents(retriever):
    docs = retriever._get_relevant_documents(
        "France", run_manager=MagicMock(), collection_name=_COLLECTION, k=2
    )
    assert all(isinstance(d, Document) for d in docs)
    assert len(docs) <= 2


def test_get_relevant_documents_dict_input(retriever):
    docs = retriever._get_relevant_documents(
        {"input": "Eiffel Tower", "collection_name": _COLLECTION},
        run_manager=MagicMock(),
        k=2,
    )
    assert all(isinstance(d, Document) for d in docs)


def test_get_relevant_documents_k_zero(retriever):
    docs = retriever._get_relevant_documents(
        "anything", run_manager=MagicMock(), collection_name=_COLLECTION, k=0
    )
    assert docs == []


def test_get_relevant_documents_missing_input_key(retriever):
    with pytest.raises(ValueError, match="Missing query input"):
        retriever._get_relevant_documents(
            {"collection_name": _COLLECTION},
            run_manager=MagicMock(),
        )


# ---------------------------------------------------------------------------
# rerank_candidates, Qwen3-Reranker, query_instruction
# ---------------------------------------------------------------------------


def _with_reranker(retriever, **update):
    return retriever.model_copy(
        update={"reranker_model": MagicMock(), "reranker_tokenizer": MagicMock()}
        | update
    )


@pytest.mark.parametrize("candidates, retrieved", [(None, 2), (4, 4), (1, 2)])
def test_rerank_candidates_widens_retrieval_and_keeps_k(
    retriever, candidates, retrieved
):
    r = _with_reranker(retriever, rerank_candidates=candidates)
    with (
        patch.object(Retriever, "retrieve", wraps=r.retrieve) as spy,
        patch.object(Retriever, "rerank", side_effect=lambda q, d: d[::-1]),
    ):
        docs = r._get_relevant_documents(
            "France", run_manager=MagicMock(), collection_name=_COLLECTION, k=2
        )
    assert spy.call_args.kwargs["k"] == retrieved
    assert len(docs) == 2


def test_rerank_candidates_with_web_keeps_web_results_and_k_chunks(retriever):
    web = [
        Document(page_content=f"web {i}", metadata={"source": "duckduckgo"})
        for i in range(2)
    ]
    r = _with_reranker(retriever, rerank_candidates=4, use_web=True)
    with (
        patch.object(Retriever, "_get_web_documents", return_value=web),
        # the reranker puts both web results last
        patch.object(Retriever, "rerank", side_effect=lambda q, d: d[::-1]),
    ):
        docs = r._get_relevant_documents(
            "France", run_manager=MagicMock(), collection_name=_COLLECTION, k=2
        )
    chunks = [d for d in docs if d.metadata.get("source") != "duckduckgo"]
    assert len(chunks) == 2
    assert [d.page_content for d in docs[2:]] == ["web 1", "web 0"]


def test_rerank_candidates_ignored_without_reranker(retriever):
    r = retriever.model_copy(update={"rerank_candidates": 4})
    with patch.object(Retriever, "retrieve", wraps=r.retrieve) as spy:
        r._get_relevant_documents(
            "France", run_manager=MagicMock(), collection_name=_COLLECTION, k=2
        )
    assert spy.call_args.kwargs["k"] == 2


class _CharTokenizer:
    """One token per character; "yes" and "no" are tokens 1 and 2."""

    def encode(self, text, add_special_tokens=False):
        return [ord(c) for c in text]

    def convert_tokens_to_ids(self, token):
        return {"yes": 1, "no": 2}[token]

    def pad(self, batch, padding, return_tensors):
        from transformers import BatchEncoding

        width = max(map(len, batch["input_ids"]))
        rows = [[0] * (width - len(r)) + r for r in batch["input_ids"]]
        return BatchEncoding(
            {
                "input_ids": torch.tensor(rows),
                "attention_mask": (torch.tensor(rows) != 0).long(),
            }
        )


class _CountA:
    """Logit of "yes" at the last position: the number of "A" in the input."""

    device = "cpu"

    def __call__(self, input_ids, attention_mask, logits_to_keep=0):
        assert (
            logits_to_keep == 1
        )  # the full logits tensor would not fit for real models
        self.inputs = input_ids
        logits = torch.zeros(*input_ids.shape, 3)
        logits[:, -1, 1] = (input_ids == ord("A")).sum(-1).float()
        return MagicMock(logits=logits)


def test_qwen3_reranker_scores_with_its_prompt(retriever):
    model = _CountA()
    r = retriever.model_copy(
        update={
            "reranker_model": model,
            "reranker_tokenizer": _CharTokenizer(),
            "reranker_type": "qwen3",
            "reranker_instruction": "Find law",
        }
    )
    docs = [Document(page_content=t, metadata={}) for t in ("b", "AAA", "A")]
    ranked = r.rerank("q?", docs)
    assert [d.page_content for d in ranked] == ["AAA", "A", "b"]
    assert all(d.metadata["rerank_score"] <= 0 for d in ranked)  # log P(yes)
    text = "".join(map(chr, model.inputs[0][model.inputs[0] != 0].tolist()))
    assert text.startswith("<|im_start|>system\nJudge whether")
    assert "<Instruct>: Find law\n<Query>: q?\n<Document>: " in text
    assert text.endswith("<think>\n\n</think>\n\n")


def test_qwen3_reranker_truncates_the_document(retriever):
    model = _CountA()
    r = retriever.model_copy(
        update={
            "reranker_model": model,
            "reranker_tokenizer": _CharTokenizer(),
            "reranker_type": "qwen3",
            "reranker_max_length": 400,
        }
    )
    r.rerank("q?", [Document(page_content="A" * 5000, metadata={})])
    assert model.inputs.shape[1] == 400


def test_qwen3_reranker_rejects_a_budget_smaller_than_its_prompt(retriever):
    from mmore.rag.retriever import _qwen3_room

    r = retriever.model_copy(
        update={
            "reranker_model": _CountA(),
            "reranker_tokenizer": _CharTokenizer(),
            "reranker_type": "qwen3",
            "reranker_max_length": 50,  # the fixed prompt alone is longer
        }
    )
    with pytest.raises(ValueError, match="use at least"):
        r.rerank("q?", [Document(page_content="A" * 5000, metadata={})])
    assert _qwen3_room(400, 399) == 1
    with pytest.raises(ValueError):
        _qwen3_room(399, 399)


def test_query_instruction_and_dtype_reach_sentence_transformers():
    from mmore.rag.model import DenseModel

    with patch("mmore.rag.model.dense.base.HuggingFaceEmbeddings") as hf:
        DenseModel.from_config(
            DenseModelConfig(model_name="some/model", query_instruction="Find law")
        )
        assert hf.call_args.kwargs["query_encode_kwargs"] == {
            "prompt": "Instruct: Find law\nQuery:"
        }
        DenseModel.from_config(DenseModelConfig(model_name="some/model"))
        assert hf.call_args.kwargs["query_encode_kwargs"] == {}
    with patch("mmore.rag.model.dense.base.HuggingFaceEmbeddings") as hf:
        DenseModel.from_config(
            DenseModelConfig(model_name="some/model", dtype="bfloat16")
        )
        assert hf.call_args.kwargs["model_kwargs"]["model_kwargs"] == {
            "torch_dtype": torch.bfloat16
        }
        DenseModel.from_config(DenseModelConfig(model_name="some/model"))
        assert "model_kwargs" not in hf.call_args.kwargs["model_kwargs"]
    with pytest.raises(ValueError, match="dtype"):
        DenseModel.from_config(
            DenseModelConfig(model_name="text-embedding-3-small", dtype="bfloat16")
        )
    with pytest.raises(ValueError, match="query_instruction"):
        DenseModel.from_config(
            DenseModelConfig(
                model_name="text-embedding-3-small", query_instruction="Find law"
            )
        )


def test_query_instruction_is_stored_in_the_index(tmp_path, populated_db):
    from mmore.index.indexer import get_model_from_index

    old = MilvusClient(populated_db, enable_sparse=True)
    assert get_model_from_index(old, "dense_embedding", _COLLECTION) == (
        DenseModelConfig(model_name="debug")
    )
    with patch(
        "mmore.index.indexer.SparseModel.from_config",
        return_value=FakeSparseEmbedding(),
    ):
        client = MilvusClient(str(tmp_path / "inst.db"), enable_sparse=True)
        indexer = Indexer(
            dense_model_config=DenseModelConfig(model_name="debug"),
            sparse_model_config=SparseModelConfig(
                model_name="naver/splade-cocondenser-selfdistil"
            ),
            client=client,
        )
        # "debug" is not a Hugging Face model, so set the instruction after loading
        indexer.dense_model_config.query_instruction = "Find law"
        indexer.dense_model_config.dtype = "bfloat16"
        indexer.index_documents(CHUNKED_SAMPLE_DOCS, collection_name=_COLLECTION)
    stored = get_model_from_index(client, "dense_embedding", _COLLECTION)
    assert isinstance(stored, DenseModelConfig)
    assert stored.query_instruction == "Find law"
    assert stored.dtype == "bfloat16"
