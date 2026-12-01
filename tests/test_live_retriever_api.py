"""
Integration tests for the live retrieval API using a Milvus DB:
  - Retriever HTTP API  (run_retriever.py)    → GET /list_files, POST /v1/retrieve
  - Indexer HTTP API    (run_index_api.py)    → POST/PUT/DELETE/GET /v1/files
"""

import json
import threading
import time
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import pytest
import yaml
from conftest import (
    CHUNKED_CORPUS,
    CHUNKED_SAMPLE_DOCS,
    OTHER_CHUNKED_CORPUS,
    OTHER_CHUNKED_SAMPLE_DOCS,
    FakeSparseEmbedding,
)
from fastapi import FastAPI
from fastapi.testclient import TestClient
from langchain_core.embeddings import DeterministicFakeEmbedding
from pymilvus import MilvusClient

from mmore.index.indexer import Indexer
from mmore.rag.model import DenseModelConfig, SparseModelConfig
from mmore.run_index_api import (
    _apply_uploaded_file_metadata,
)
from mmore.run_index_api import (
    make_router as make_index_router,
)
from mmore.run_retriever import make_router, save_results
from mmore.type import DocumentMetadata, MultimodalSample

_COLLECTION = "my_docs"
_OTHER_COLLECTION = "other_col"
# Indexed with other models than _COLLECTION, the dense one with another dimension
_HETERO_COLLECTION = "hetero_col"
_HETERO_DENSE = DenseModelConfig(model_name="fake-dense-8")
_HETERO_SPARSE = SparseModelConfig(model_name="fake-sparse-other")
_HETERO_DIM = 8


# ---------------------------------------------------------------------------
# Retriever API fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def db_path(tmp_path_factory):
    """Populates a Milvus Lite DB once, shared across the module."""
    path = str(tmp_path_factory.mktemp("retriever_api_db") / "test.db")
    with patch(
        "mmore.index.indexer.SparseModel.from_config",
        return_value=FakeSparseEmbedding(),
    ):
        client = MilvusClient(path, enable_sparse=True)
        indexer = Indexer(
            dense_model_config=DenseModelConfig(model_name="debug"),
            sparse_model_config=SparseModelConfig(
                model_name="naver/splade-cocondenser-selfdistil"
            ),
            client=client,
        )
        indexer.index_documents(CHUNKED_SAMPLE_DOCS, collection_name=_COLLECTION)
        indexer.index_documents(
            OTHER_CHUNKED_SAMPLE_DOCS, collection_name=_OTHER_COLLECTION
        )
        with patch(
            "mmore.index.indexer.DenseModel.from_config",
            return_value=DeterministicFakeEmbedding(size=_HETERO_DIM),
        ):
            hetero_indexer = Indexer(
                dense_model_config=_HETERO_DENSE,
                sparse_model_config=_HETERO_SPARSE,
                client=client,
            )
        hetero_indexer.index_documents(
            OTHER_CHUNKED_SAMPLE_DOCS, collection_name=_HETERO_COLLECTION
        )
    return path


@pytest.fixture(scope="module")
def config_path(tmp_path_factory, db_path):
    """Writes RetrieverConfig YAML pointing at the populated DB."""
    cfg = {
        "db": {"uri": db_path, "name": "my_db"},
        "hybrid_search_weight": 0.5,
        "k": 2,
        "collection_name": _COLLECTION,
        "use_web": False,
        "reranker_model_name": None,
    }
    path = tmp_path_factory.mktemp("cfg") / "retriever.yaml"
    with open(path, "w") as f:
        yaml.dump(cfg, f)
    return str(path)


@pytest.fixture(scope="module")
def client(config_path):
    """Builds the FastAPI app via make_router() and returns a TestClient."""
    with patch(
        "mmore.rag.retriever.SparseModel.from_config",
        return_value=FakeSparseEmbedding(),
    ):
        router = make_router(config_path)

    app = FastAPI()
    app.include_router(router)
    return TestClient(app)


# ---------------------------------------------------------------------------
# GET /list_files
# ---------------------------------------------------------------------------


def test_list_files_returns_all_documents(client):
    response = client.get("/list_files", params={"collectionName": _COLLECTION})
    assert response.status_code == 200
    ids = {f["id"] for f in response.json()}
    assert ids == {"doc-paris", "doc-eiffel", "doc-milvus"}


def test_list_files_defaults_to_configured_collection(client):
    response = client.get("/list_files")
    assert response.status_code == 200
    assert {f["id"] for f in response.json()} == set(CHUNKED_CORPUS)


def test_list_files_in_other_collection(client):
    response = client.get("/list_files", params={"collectionName": _OTHER_COLLECTION})
    assert response.status_code == 200
    assert {f["id"] for f in response.json()} == set(OTHER_CHUNKED_CORPUS)


def test_list_files_missing_collection_returns_empty(client):
    response = client.get("/list_files", params={"collectionName": "missing_col"})
    assert response.status_code == 200
    assert response.json() == []


def test_list_files_limit_in_other_collection(client):
    response = client.get(
        "/list_files", params={"collectionName": _OTHER_COLLECTION, "limit": 1}
    )
    assert response.status_code == 200
    assert [f["id"] for f in response.json()] == [min(OTHER_CHUNKED_CORPUS)]


# ---------------------------------------------------------------------------
# POST /v1/retrieve
# ---------------------------------------------------------------------------


def test_retrieve_returns_results(client):
    payload = {
        "fileIds": [],
        "maxMatches": 2,
        "minSimilarity": -1.0,
        "query": "capital of France",
    }
    response = client.post("/v1/retrieve", json=payload)
    assert response.status_code == 200
    results = response.json()
    assert isinstance(results, list)
    assert len(results) <= 2
    assert all("content" in r for r in results)
    assert all("similarity" in r for r in results)
    assert all("fileId" in r for r in results)


def test_retrieve_response_shape(client):
    payload = {
        "fileIds": [],
        "maxMatches": 1,
        "minSimilarity": -1.0,
        "query": "vector database",
    }
    response = client.post("/v1/retrieve", json=payload)
    assert response.status_code == 200
    result = response.json()[0]
    assert "fileId" in result
    assert "content" in result
    assert "similarity" in result


def test_retrieve_with_file_ids_filter(client):
    payload = {
        "fileIds": ["doc-paris"],
        "maxMatches": 3,
        "minSimilarity": -1.0,
        "query": "France",
    }
    response = client.post("/v1/retrieve", json=payload)
    assert response.status_code == 200
    results = response.json()
    returned_ids = {r["fileId"] for r in results}
    assert returned_ids <= {"doc-paris"}


def test_retrieve_max_matches_respected(client):
    payload = {
        "fileIds": [],
        "maxMatches": 1,
        "minSimilarity": -1.0,
        "query": "anything",
    }
    response = client.post("/v1/retrieve", json=payload)
    assert response.status_code == 200
    assert len(response.json()) <= 1


def test_retrieve_high_min_similarity_returns_empty(client):
    payload = {
        "fileIds": [],
        "maxMatches": 3,
        "minSimilarity": 0.999,
        "query": "France",
    }
    response = client.post("/v1/retrieve", json=payload)
    assert response.status_code == 200
    assert response.json() == []


def test_retrieve_missing_query_returns_422(client):
    payload = {"fileIds": [], "maxMatches": 2, "minSimilarity": -1.0}
    response = client.post("/v1/retrieve", json=payload)
    assert response.status_code == 422


def test_retrieve_missing_max_matches_returns_422(client):
    payload = {"fileIds": [], "minSimilarity": -1.0, "query": "test"}
    response = client.post("/v1/retrieve", json=payload)
    assert response.status_code == 422


def test_retrieve_invalid_max_matches_returns_422(client):
    """maxMatches has ge=1 constraint."""
    payload = {"fileIds": [], "maxMatches": 0, "minSimilarity": -1.0, "query": "test"}
    response = client.post("/v1/retrieve", json=payload)
    assert response.status_code == 422


def test_retrieve_invalid_min_similarity_returns_422(client):
    """minSimilarity must be between -1.0 and 1.0."""
    payload = {
        "fileIds": [],
        "maxMatches": 2,
        "minSimilarity": 5.0,
        "query": "test",
    }
    response = client.post("/v1/retrieve", json=payload)
    assert response.status_code == 422


# ---------------------------------------------------------------------------
# Per-request collection (collectionName) on the retriever API
# ---------------------------------------------------------------------------


def test_retrieve_in_other_collection(client):
    payload = {
        "fileIds": [],
        "maxMatches": 10,
        "minSimilarity": -1.0,
        "query": "capital",
        "collectionName": _OTHER_COLLECTION,
    }
    response = client.post("/v1/retrieve", json=payload)
    assert response.status_code == 200
    assert {r["fileId"] for r in response.json()} == set(OTHER_CHUNKED_CORPUS)


def test_retrieve_in_collection_with_same_models_loads_none(client):
    payload = {
        "fileIds": [],
        "maxMatches": 10,
        "minSimilarity": -1.0,
        "query": "capital",
        "collectionName": _OTHER_COLLECTION,
    }
    with (
        patch("mmore.rag.retriever.DenseModel.from_config") as dense_from_config,
        patch("mmore.rag.retriever.SparseModel.from_config") as sparse_from_config,
    ):
        response = client.post("/v1/retrieve", json=payload)

    assert response.status_code == 200
    # Same models as the configured collection: retriever is reused
    dense_from_config.assert_not_called()
    sparse_from_config.assert_not_called()


def test_retrieve_in_collection_with_other_models(client):
    payload = {
        "fileIds": [],
        "maxMatches": 10,
        "minSimilarity": -1.0,
        "query": "capital",
        "collectionName": _HETERO_COLLECTION,
    }
    with (
        patch(
            "mmore.rag.retriever.DenseModel.from_config",
            return_value=DeterministicFakeEmbedding(size=_HETERO_DIM),
        ) as dense_from_config,
        patch(
            "mmore.rag.retriever.SparseModel.from_config",
            return_value=FakeSparseEmbedding(),
        ) as sparse_from_config,
    ):
        # The configured dense model embeds in another dimension, so the
        # search only succeeds with the collection's own models
        for _ in range(2):
            response = client.post("/v1/retrieve", json=payload)
            assert response.status_code == 200
            assert {r["fileId"] for r in response.json()} == set(OTHER_CHUNKED_CORPUS)

    # Models read from the collection's index metadata, loaded once and cached
    dense_from_config.assert_called_once_with(_HETERO_DENSE)
    sparse_from_config.assert_called_once_with(_HETERO_SPARSE)


def test_retrieve_defaults_to_configured_collection(client):
    payload = {
        "fileIds": [],
        "maxMatches": 10,
        "minSimilarity": -1.0,
        "query": "capital",
    }
    response = client.post("/v1/retrieve", json=payload)
    assert response.status_code == 200
    assert {r["fileId"] for r in response.json()} == set(CHUNKED_CORPUS)


def test_retrieve_file_ids_of_other_collection_returns_empty(client):
    payload = {
        "fileIds": ["doc-rome"],
        "maxMatches": 10,
        "minSimilarity": -1.0,
        "query": "capital",
    }
    response = client.post("/v1/retrieve", json=payload)
    assert response.status_code == 200
    assert response.json() == []


def test_retrieve_missing_collection_returns_empty(client):
    payload = {
        "fileIds": [],
        "maxMatches": 10,
        "minSimilarity": -1.0,
        "query": "capital",
        "collectionName": "missing_col",
    }
    response = client.post("/v1/retrieve", json=payload)
    assert response.status_code == 200
    assert response.json() == []


def test_get_chunk_in_other_collection(client):
    response = client.get(
        "/v1/chunks/doc-rome/0", params={"collectionName": _OTHER_COLLECTION}
    )
    assert response.status_code == 200
    assert response.json()["content"] == "Rome is the capital of Italy."


def test_get_chunk_of_other_collection_returns_404(client):
    response = client.get("/v1/chunks/doc-rome/0")
    assert response.status_code == 404
    assert _COLLECTION in response.json()["detail"]


def test_get_chunk_missing_collection_returns_404(client):
    response = client.get(
        "/v1/chunks/doc-paris/0", params={"collectionName": "missing_col"}
    )
    assert response.status_code == 404


# ---------------------------------------------------------------------------
# Utility function: save_results
# ---------------------------------------------------------------------------


def test_save_results_writes_valid_json(tmp_path):
    from langchain_core.documents import Document

    queries = ["What is Paris?"]
    docs = [
        Document(
            page_content="Paris is the capital.",
            metadata=DocumentMetadata(
                file_path="paris.txt",
                extra={
                    "rank": 1,
                    "similarity": 0.9,
                    "id": "1",
                    "page_numbers": [],
                    "paragraph_numbers": [],
                },
            ).to_dict(),
        )
    ]
    results = [docs]
    output_file = tmp_path / "results.json"

    save_results(results, queries, output_file)

    assert output_file.exists()
    data = json.loads(output_file.read_text())
    assert len(data) == 1
    assert data[0]["query"] == "What is Paris?"
    assert len(data[0]["context"]) == 1
    assert data[0]["context"][0]["page_content"] == "Paris is the capital."


def test_save_results_multiple_queries(tmp_path):
    from langchain_core.documents import Document

    queries = ["query 1", "query 2"]
    results = [
        [
            Document(
                page_content="doc A",
                metadata=DocumentMetadata(
                    file_path="doc-a.txt",
                    extra={
                        "rank": 1,
                        "similarity": 0.8,
                        "id": "a",
                        "page_numbers": [],
                        "paragraph_numbers": [],
                    },
                ).to_dict(),
            )
        ],
        [
            Document(
                page_content="doc B",
                metadata=DocumentMetadata(
                    file_path="doc-b.txt",
                    extra={
                        "rank": 1,
                        "similarity": 0.7,
                        "id": "b",
                        "page_numbers": [],
                        "paragraph_numbers": [],
                    },
                ).to_dict(),
            )
        ],
    ]
    output_file = tmp_path / "results.json"
    save_results(results, queries, output_file)

    data = json.loads(output_file.read_text())
    assert len(data) == 2
    assert data[0]["query"] == "query 1"
    assert data[1]["query"] == "query 2"


# ---------------------------------------------------------------------------
# Indexer API (run_index_api.py) fixtures
#
# process_files_default is patched to avoid running the full processor pipeline.
# get_indexer is patched to return a Milvus Lite-backed Indexer.
# UPLOAD_DIR is redirected to a tmp directory.
# register_all_processors is patched to skip preloading heavy models.
# ---------------------------------------------------------------------------


def _fake_doc(file_path: str, document_id: str = "doc") -> MultimodalSample:
    """Returns a single fake MultimodalSample with the given file_path in metadata."""
    return MultimodalSample(
        id=f"{document_id}+0",
        document_id=document_id,
        text="Test document content.",
        modalities=[],
        metadata=DocumentMetadata(file_path=file_path),
    )


def _wait_job(tc, job_id: str, timeout: float = 15.0) -> dict:
    """Poll the job status endpoint until the background job is terminal."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        resp = tc.get(f"/v1/jobs/{job_id}")
        if resp.status_code == 200 and resp.json()["status"] in ("done", "failed"):
            return resp.json()
        time.sleep(0.02)
    raise AssertionError(f"job {job_id} did not finish in time")


def test_apply_uploaded_file_metadata_preserves_chunk_suffix():
    doc = _fake_doc("/tmp/original-name.txt", document_id="default-doc")
    doc.id = "processor-generated-id+7"

    _apply_uploaded_file_metadata([doc], "client-doc", "original-name.txt")

    assert doc.document_id == "client-doc"
    assert doc.id == "client-doc+7"
    assert doc.metadata.extra["filename"] == "original-name.txt"


@pytest.fixture(scope="module")
def indexer_db_path(tmp_path_factory):
    """Path of the Milvus Lite database shared by the indexer API tests."""
    return str(tmp_path_factory.mktemp("idx_db") / "test.db")


@pytest.fixture(scope="module")
def milvus_indexer(indexer_db_path):
    """Milvus Lite-backed Indexer served by the indexer API."""
    with patch(
        "mmore.index.indexer.SparseModel.from_config",
        return_value=FakeSparseEmbedding(),
    ):
        milvus_client = MilvusClient(indexer_db_path, enable_sparse=True)
        return Indexer(
            dense_model_config=DenseModelConfig(model_name="debug"),
            sparse_model_config=SparseModelConfig(
                model_name="naver/splade-cocondenser-selfdistil"
            ),
            client=milvus_client,
        )


@pytest.fixture(scope="module")
def indexer_client(tmp_path_factory, indexer_db_path, milvus_indexer):
    """Builds the indexer FastAPI app."""
    upload_dir = str(tmp_path_factory.mktemp("idx_uploads"))
    config_file = str(tmp_path_factory.mktemp("idx_cfg") / "config.yaml")

    cfg = {
        "db": {"uri": indexer_db_path, "name": "my_db"},
        "hybrid_search_weight": 0.5,
        "k": 2,
        "collection_name": _COLLECTION,
        "use_web": False,
        "reranker_model_name": None,
    }
    with open(config_file, "w") as f:
        yaml.dump(cfg, f)

    # Pre-create files for delete/download/update tests
    pre_id = "pre-existing-doc"
    for doc_id in (pre_id, "update-doc"):
        pre_file = Path(upload_dir) / doc_id
        pre_file.write_bytes(b"Pre-existing file content.")
        milvus_indexer.index_documents(
            [_fake_doc(str(pre_file), document_id=doc_id)],
            collection_name=_COLLECTION,
        )
    # Second collection
    for other_id in (
        "other-download-doc",
        "other-delete-doc",
        "other-guarded-doc",
        "other-update-doc",
        "other-db-failure-doc",
    ):
        other_file = Path(upload_dir) / other_id
        other_file.write_bytes(b"Other collection content.")
        milvus_indexer.index_documents(
            [_fake_doc(str(other_file), document_id=other_id)],
            collection_name=_OTHER_COLLECTION,
        )

    stack = ExitStack()
    stack.enter_context(patch("mmore.run_index_api.UPLOAD_DIR", upload_dir))
    stack.enter_context(patch("mmore.run_index_api.register_all_processors"))
    stack.enter_context(
        patch("mmore.run_index_api.get_indexer", return_value=milvus_indexer)
    )

    router = make_index_router(config_file)
    app = FastAPI()
    app.include_router(router)
    tc = TestClient(app, raise_server_exceptions=False)

    yield tc, upload_dir, pre_id

    stack.close()


# ---------------------------------------------------------------------------
# GET /
# ---------------------------------------------------------------------------


def test_index_root(indexer_client):
    tc, *_ = indexer_client
    response = tc.get("/")
    assert response.status_code == 200


# ---------------------------------------------------------------------------
# POST /v1/files
# ---------------------------------------------------------------------------


def test_upload_file_success(indexer_client):
    tc, upload_dir, _ = indexer_client
    fake_path = str(Path(upload_dir) / "new-doc.txt")

    with patch(
        "mmore.run_index_api._process_files",
        return_value=[_fake_doc(fake_path)],
    ):
        response = tc.post(
            "/v1/files",
            data={"fileId": "new-doc"},
            files={"file": ("new-doc.txt", b"Hello world", "text/plain")},
        )
        assert response.status_code == 202
        job_id = response.json()["jobId"]
        job = _wait_job(tc, job_id)

    assert job["status"] == "done"
    assert Path(upload_dir, "new-doc").exists()


@pytest.mark.parametrize(
    ("configured", "expected"),
    [(None, "PDFPyMuPDF4LLMProcessor"), ("PDFProcessor", "PDFProcessor")],
)
def test_index_api_passes_pdf_processor_to_job(
    configured, expected, tmp_path, indexer_db_path, milvus_indexer
):
    config = {
        "db": {"uri": indexer_db_path, "name": "my_db"},
        "collection_name": _COLLECTION,
    }
    if configured:
        config["pdf_processor"] = configured
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config))
    with (
        patch("mmore.run_index_api.UPLOAD_DIR", str(tmp_path)),
        patch("mmore.run_index_api.register_all_processors") as register_processors,
        patch("mmore.run_index_api.get_indexer", return_value=milvus_indexer),
        patch(
            "mmore.run_index_api._process_files", return_value=[_fake_doc("test.pdf")]
        ) as process,
    ):
        app = FastAPI()
        app.include_router(make_index_router(str(config_path)))
        register_processors.assert_called_once_with(preload=False)
        with TestClient(app) as client:
            response = client.post(
                "/v1/files",
                data={"fileId": f"processor-{expected}"},
                files={"file": ("test.pdf", b"test", "application/pdf")},
            )
            assert response.status_code == 202
            assert _wait_job(client, response.json()["jobId"])["status"] == "done"
            assert process.call_args.args[-1] == expected


def test_upload_unprocessable_file_fails_the_job(indexer_client):
    tc, upload_dir, _ = indexer_client

    with patch(
        "mmore.run_index_api._process_files",
        side_effect=RuntimeError(
            "Failed to load document (PDFium: Data format error)."
        ),
    ):
        response = tc.post(
            "/v1/files",
            data={"fileId": "broken-doc"},
            files={"file": ("random.pdf", b"\x00not a pdf", "application/pdf")},
        )
        assert response.status_code == 202
        job = _wait_job(tc, response.json()["jobId"])

    assert job["status"] == "failed"
    assert job["result"] is None
    assert "PDFium: Data format error" in job["error"]

    assert not Path(upload_dir, "broken-doc").exists()


def test_uploaded_file_has_filename_in_list_files(tmp_path):
    upload_dir = tmp_path / "uploads"
    upload_dir.mkdir()
    db_path = str(tmp_path / "uploaded_list_files.db")
    config_file = tmp_path / "config.yaml"
    cfg = {
        "db": {"uri": db_path, "name": "my_db"},
        "hybrid_search_weight": 0.5,
        "k": 2,
        "collection_name": _COLLECTION,
        "use_web": False,
        "reranker_model_name": None,
    }
    with open(config_file, "w") as f:
        yaml.dump(cfg, f)

    with ExitStack() as stack:
        stack.enter_context(
            patch(
                "mmore.index.indexer.SparseModel.from_config",
                return_value=FakeSparseEmbedding(),
            )
        )
        milvus_client = MilvusClient(db_path, enable_sparse=True)
        the_indexer = Indexer(
            dense_model_config=DenseModelConfig(model_name="debug"),
            sparse_model_config=SparseModelConfig(
                model_name="naver/splade-cocondenser-selfdistil"
            ),
            client=milvus_client,
        )
        stack.enter_context(patch("mmore.run_index_api.UPLOAD_DIR", str(upload_dir)))
        stack.enter_context(patch("mmore.run_index_api.register_all_processors"))
        stack.enter_context(
            patch("mmore.run_index_api.get_indexer", return_value=the_indexer)
        )

        index_app = FastAPI()
        index_app.include_router(make_index_router(str(config_file)))
        index_client = TestClient(index_app, raise_server_exceptions=False)

        uploaded_path = str(upload_dir / "listed-doc.txt")
        stack.enter_context(
            patch(
                "mmore.run_index_api._process_files",
                return_value=[_fake_doc(uploaded_path)],
            )
        )
        response = index_client.post(
            "/v1/files",
            data={"fileId": "listed-doc"},
            files={"file": ("listed-doc.txt", b"Hello list files", "text/plain")},
        )
        assert response.status_code == 202
        assert _wait_job(index_client, response.json()["jobId"])["status"] == "done"

        stack.enter_context(
            patch(
                "mmore.rag.retriever.SparseModel.from_config",
                return_value=FakeSparseEmbedding(),
            )
        )
        retriever_app = FastAPI()
        retriever_app.include_router(make_router(str(config_file)))
        retriever_client = TestClient(retriever_app)

        response = retriever_client.get(
            "/list_files", params={"collectionName": _COLLECTION}
        )

    assert response.status_code == 200
    files_by_id = {file["id"]: file["filename"] for file in response.json()}
    assert files_by_id["listed-doc"] == "listed-doc.txt"
    assert files_by_id["listed-doc"] != "Unknown"


def test_upload_duplicate_file_returns_400(indexer_client):
    tc, upload_dir, _ = indexer_client
    duplicate_id = "duplicate-doc"
    Path(upload_dir, duplicate_id).write_bytes(b"Existing content.")
    with patch("mmore.run_index_api._process_files", return_value=[]):
        response = tc.post(
            "/v1/files",
            data={"fileId": duplicate_id},
            files={"file": ("duplicate-doc.txt", b"Hello again", "text/plain")},
        )
    assert response.status_code == 409
    assert "already exists" in response.json()["detail"]


def test_upload_failed_processing_does_not_consume_id(indexer_client):
    tc, upload_dir, _ = indexer_client
    file_id = "id"

    # Processing now fails in the background, the upload still returns 202
    with patch("mmore.run_index_api._process_files", side_effect=KeyError("xyz")):
        response = tc.post(
            "/v1/files",
            data={"fileId": file_id},
            files={"file": ("file.xyz", b"bad", "application/octet-stream")},
        )
        assert response.status_code == 202
        job = _wait_job(tc, response.json()["jobId"])
    assert job["status"] == "failed"
    assert not Path(upload_dir, file_id).exists()

    # A failed job releases the id, so it can be reused
    fake_path = str(Path(upload_dir) / "good.txt")
    with patch(
        "mmore.run_index_api._process_files",
        return_value=[_fake_doc(fake_path, file_id)],
    ):
        response = tc.post(
            "/v1/files",
            data={"fileId": file_id},
            files={"file": ("file.txt", b"good", "text/plain")},
        )
        assert response.status_code == 202
        assert _wait_job(tc, response.json()["jobId"])["status"] == "done"
    assert Path(upload_dir, file_id).read_bytes() == b"good"


# ---------------------------------------------------------------------------
# POST /v1/files/bulk
# ---------------------------------------------------------------------------


def test_upload_bulk_files_success(indexer_client):
    tc, *_ = indexer_client

    def fake_process(
        pool, input_dir, collection_name, extensions, device, output_path, pdf_processor
    ):
        # Each job processes a single file
        path = next(p for p in Path(input_dir).iterdir() if p.is_file())
        count = 2 if path.name.startswith("bulk-1") else 1
        return [_fake_doc(str(path)) for _ in range(count)]

    with patch(
        "mmore.run_index_api._process_files",
        side_effect=fake_process,
    ):
        response = tc.post(
            "/v1/files/bulk",
            data={"listIds": "bulk-1,bulk-2"},
            files=[
                ("files", ("bulk-1.txt", b"Bulk content 1", "text/plain")),
                ("files", ("bulk-2.txt", b"Bulk content 2", "text/plain")),
            ],
        )
        assert response.status_code == 202
        jobs_by_id = {j["fileId"]: j for j in response.json()["jobs"]}
        assert set(jobs_by_id) == {"bulk-1", "bulk-2"}
        results = {fid: _wait_job(tc, job["jobId"]) for fid, job in jobs_by_id.items()}

    assert results["bulk-1"]["status"] == "done"
    assert results["bulk-1"]["result"]["chunks"] == 2
    assert results["bulk-2"]["status"] == "done"
    assert results["bulk-2"]["result"]["chunks"] == 1


def test_upload_bulk_files_allows_duplicate_uploaded_filenames(indexer_client):
    tc, upload_dir, _ = indexer_client

    def fake_process(
        pool, input_dir, collection_name, extensions, device, output_path, pdf_processor
    ):
        path = next(p for p in Path(input_dir).iterdir() if p.is_file())
        return [_fake_doc(str(path))]

    with patch(
        "mmore.run_index_api._process_files",
        side_effect=fake_process,
    ):
        response = tc.post(
            "/v1/files/bulk",
            data={"listIds": "same-name-1,same-name-2"},
            files=[
                ("files", ("same.txt", b"First content", "text/plain")),
                ("files", ("same.txt", b"Second content", "text/plain")),
            ],
        )
        assert response.status_code == 202
        jobs_by_id = {j["fileId"]: j for j in response.json()["jobs"]}
        assert set(jobs_by_id) == {"same-name-1", "same-name-2"}
        for job in jobs_by_id.values():
            assert _wait_job(tc, job["jobId"])["status"] == "done"

    assert Path(upload_dir, "same-name-1").exists()
    assert Path(upload_dir, "same-name-2").exists()


def test_upload_bulk_mismatched_ids_returns_400(indexer_client):
    tc, *_ = indexer_client
    with patch("mmore.run_index_api._process_files", return_value=[]):
        response = tc.post(
            "/v1/files/bulk",
            data={"listIds": "only-one-id"},
            files=[
                ("files", ("a.txt", b"Content A", "text/plain")),
                ("files", ("b.txt", b"Content B", "text/plain")),
            ],
        )
    assert response.status_code == 400
    assert "doesn't match" in response.json()["detail"]


def test_upload_bulk_failed_processing_does_not_consume_ids(indexer_client):
    tc, upload_dir, _ = indexer_client
    ids = ["id-1", "id-2"]

    with patch("mmore.run_index_api._process_files", side_effect=KeyError("xyz")):
        response = tc.post(
            "/v1/files/bulk",
            data={"listIds": ",".join(ids)},
            files=[
                ("files", ("file.xyz", b"bad A", "application/octet-stream")),
                ("files", ("file.xyz", b"bad B", "application/octet-stream")),
            ],
        )
        assert response.status_code == 202
        for job in response.json()["jobs"]:
            assert _wait_job(tc, job["jobId"])["status"] == "failed"
    for file_id in ids:
        assert not Path(upload_dir, file_id).exists()

    def fake_process(
        pool, input_dir, collection_name, extensions, device, output_path, pdf_processor
    ):
        path = next(p for p in Path(input_dir).iterdir() if p.is_file())
        return [_fake_doc(str(path))]

    with patch(
        "mmore.run_index_api._process_files",
        side_effect=fake_process,
    ):
        response = tc.post(
            "/v1/files/bulk",
            data={"listIds": ",".join(ids)},
            files=[
                ("files", ("file.txt", b"good A", "text/plain")),
                ("files", ("file.txt", b"good B", "text/plain")),
            ],
        )
        assert response.status_code == 202
        for job in response.json()["jobs"]:
            assert _wait_job(tc, job["jobId"])["status"] == "done"
    assert Path(upload_dir, ids[0]).read_bytes() == b"good A"
    assert Path(upload_dir, ids[1]).read_bytes() == b"good B"


# ---------------------------------------------------------------------------
# PUT /v1/files/{fileId}
# ---------------------------------------------------------------------------


def test_update_existing_file_success(indexer_client):
    tc, upload_dir, _ = indexer_client
    update_id = "update-doc"

    fake_path = str(Path(upload_dir) / "update-doc.txt")
    with patch(
        "mmore.run_index_api._process_files",
        return_value=[_fake_doc(fake_path, update_id)],
    ):
        response = tc.put(
            f"/v1/files/{update_id}",
            files={"file": ("update-doc.txt", b"Updated content.", "text/plain")},
        )
        assert response.status_code == 202
        assert response.json()["fileId"] == update_id
        assert _wait_job(tc, response.json()["jobId"])["status"] == "done"

    assert Path(upload_dir, update_id).read_bytes() == b"Updated content."


def test_update_nonexistent_file_returns_404(indexer_client):
    tc, *_ = indexer_client
    with patch("mmore.run_index_api._process_files", return_value=[]):
        response = tc.put(
            "/v1/files/does-not-exist",
            files={"file": ("x.txt", b"content", "text/plain")},
        )
    assert response.status_code == 404


# ---------------------------------------------------------------------------
# DELETE /v1/files/{fileId}
# ---------------------------------------------------------------------------


def test_delete_existing_file_success(indexer_client):
    tc, upload_dir, pre_id = indexer_client
    response = tc.delete(f"/v1/files/{pre_id}")
    assert response.status_code == 200
    assert not Path(upload_dir, pre_id).exists()


def test_delete_nonexistent_file_returns_404(indexer_client):
    tc, *_ = indexer_client
    response = tc.delete("/v1/files/does-not-exist")
    assert response.status_code == 404


# ---------------------------------------------------------------------------
# GET /v1/files/{fileId}
# ---------------------------------------------------------------------------


def test_download_existing_file_success(indexer_client):
    tc, upload_dir, _ = indexer_client
    Path(upload_dir, "new-doc").write_bytes(b"Downloadable content.")
    response = tc.get("/v1/files/new-doc")
    assert response.status_code == 200


def test_download_nonexistent_file_returns_404(indexer_client):
    tc, *_ = indexer_client
    response = tc.get("/v1/files/does-not-exist")
    assert response.status_code == 404


# ---------------------------------------------------------------------------
# GET /v1/jobs/{jobId} and /v1/jobs/{jobId}/events
# ---------------------------------------------------------------------------


def test_get_unknown_job_returns_404(indexer_client):
    tc, *_ = indexer_client
    response = tc.get("/v1/jobs/does-not-exist")
    assert response.status_code == 404


def test_job_events_stream_reaches_done(indexer_client):
    tc, upload_dir, _ = indexer_client
    fake_path = str(Path(upload_dir) / "sse-doc.txt")
    with patch(
        "mmore.run_index_api._process_files",
        return_value=[_fake_doc(fake_path)],
    ):
        response = tc.post(
            "/v1/files",
            data={"fileId": "sse-doc"},
            files={"file": ("sse-doc.txt", b"stream me", "text/plain")},
        )
        job_id = response.json()["jobId"]
        with tc.stream("GET", f"/v1/jobs/{job_id}/events") as stream:
            body = "".join(stream.iter_text())

    # The stream stays open until the job is terminal, so "done" is always sent
    assert "data:" in body
    assert "done" in body


# ---------------------------------------------------------------------------
# Per-request collection (collectionName)
# ---------------------------------------------------------------------------


def test_upload_file_into_other_collection(indexer_client):
    tc, upload_dir, _ = indexer_client
    file_id = "other-upload-doc"
    fake_path = str(Path(upload_dir) / "other.txt")

    with patch(
        "mmore.run_index_api._process_files",
        return_value=[_fake_doc(fake_path, document_id=file_id)],
    ) as process:
        response = tc.post(
            "/v1/files",
            data={"fileId": file_id, "collectionName": _OTHER_COLLECTION},
            files={"file": ("other.txt", b"other collection", "text/plain")},
        )
        assert response.status_code == 202
        assert _wait_job(tc, response.json()["jobId"])["status"] == "done"

    assert process.call_args.args[2] == _OTHER_COLLECTION
    # Indexed in the requested collection
    response = tc.get(
        f"/v1/files/{file_id}", params={"collectionName": _OTHER_COLLECTION}
    )
    assert response.status_code == 200


def test_upload_bulk_into_other_collection(indexer_client):
    tc, upload_dir, _ = indexer_client
    file_id = "other-bulk-doc"
    fake_path = str(Path(upload_dir) / "bulk.txt")

    with patch(
        "mmore.run_index_api._process_files",
        return_value=[_fake_doc(fake_path, document_id=file_id)],
    ) as process:
        response = tc.post(
            "/v1/files/bulk",
            data={"listIds": file_id, "collectionName": _OTHER_COLLECTION},
            files=[("files", ("bulk.txt", b"bulk", "text/plain"))],
        )
        assert response.status_code == 202
        [job] = response.json()["jobs"]
        assert _wait_job(tc, job["jobId"])["status"] == "done"

    assert process.call_args.args[2] == _OTHER_COLLECTION
    # Indexed in the requested collection
    response = tc.get(
        f"/v1/files/{file_id}", params={"collectionName": _OTHER_COLLECTION}
    )
    assert response.status_code == 200


def test_download_file_from_other_collection(indexer_client):
    tc, *_ = indexer_client
    response = tc.get(
        "/v1/files/other-download-doc", params={"collectionName": _OTHER_COLLECTION}
    )
    assert response.status_code == 200
    assert response.content == b"Other collection content."


def test_delete_file_from_other_collection(indexer_client):
    tc, upload_dir, _ = indexer_client
    response = tc.delete(
        "/v1/files/other-delete-doc", params={"collectionName": _OTHER_COLLECTION}
    )
    assert response.status_code == 200
    assert not Path(upload_dir, "other-delete-doc").exists()


def test_update_file_in_other_collection(indexer_client, milvus_indexer):
    tc, upload_dir, _ = indexer_client
    file_id = "other-update-doc"
    new_doc = _fake_doc(str(Path(upload_dir) / "u.txt"), document_id=file_id)
    new_doc.text = "Updated other collection content."
    new_doc.id = f"{file_id}+1"

    with patch("mmore.run_index_api._process_files", return_value=[new_doc]) as process:
        response = tc.put(
            f"/v1/files/{file_id}",
            data={"collectionName": _OTHER_COLLECTION},
            files={"file": ("u.txt", b"Updated other bytes.", "text/plain")},
        )
        assert response.status_code == 202
        assert _wait_job(tc, response.json()["jobId"])["status"] == "done"

    assert process.call_args.args[2] == _OTHER_COLLECTION
    # The old vectors are replaced by the new ones in the requested collection
    rows = milvus_indexer.client.query(
        collection_name=_OTHER_COLLECTION,
        filter=f'document_id == "{file_id}"',
        output_fields=["text"],
    )
    assert [row["text"] for row in rows] == ["Updated other collection content."]
    # Nothing leaks into the configured collection
    assert not milvus_indexer.client.query(
        collection_name=_COLLECTION,
        filter=f'document_id == "{file_id}"',
        output_fields=["document_id"],
    )
    assert Path(upload_dir, file_id).read_bytes() == b"Updated other bytes."


def test_delete_file_db_failure_keeps_local_copy(indexer_client, milvus_indexer):
    tc, upload_dir, _ = indexer_client
    file_id = "other-db-failure-doc"

    with patch.object(
        milvus_indexer.client, "delete", side_effect=RuntimeError("milvus down")
    ):
        response = tc.delete(
            f"/v1/files/{file_id}", params={"collectionName": _OTHER_COLLECTION}
        )

    assert response.status_code == 500
    # The local copy and the vectors are both left in place
    assert Path(upload_dir, file_id).read_bytes() == b"Other collection content."
    assert milvus_indexer.client.query(
        collection_name=_OTHER_COLLECTION,
        filter=f'document_id == "{file_id}"',
        output_fields=["document_id"],
    )


def test_upload_file_into_missing_collection_creates_it(indexer_client, milvus_indexer):
    tc, upload_dir, _ = indexer_client
    file_id = "new-collection-doc"
    fake_path = str(Path(upload_dir) / "n.txt")
    # The collection does not exist before the upload
    assert not milvus_indexer.client.has_collection("created_single")

    with patch(
        "mmore.run_index_api._process_files",
        return_value=[_fake_doc(fake_path, document_id=file_id)],
    ):
        response = tc.post(
            "/v1/files",
            data={"fileId": file_id, "collectionName": "created_single"},
            files={"file": ("n.txt", b"x", "text/plain")},
        )
        assert response.status_code == 202
        assert _wait_job(tc, response.json()["jobId"])["status"] == "done"

    # The collection now exists and holds the file
    assert milvus_indexer.client.has_collection("created_single")
    response = tc.get(
        f"/v1/files/{file_id}", params={"collectionName": "created_single"}
    )
    assert response.status_code == 200


def test_upload_bulk_into_missing_collection_creates_it(indexer_client, milvus_indexer):
    tc, upload_dir, _ = indexer_client
    file_id = "new-collection-bulk-doc"
    fake_path = str(Path(upload_dir) / "nb.txt")
    # The collection does not exist before the upload
    assert not milvus_indexer.client.has_collection("created_bulk")

    with patch(
        "mmore.run_index_api._process_files",
        return_value=[_fake_doc(fake_path, document_id=file_id)],
    ):
        response = tc.post(
            "/v1/files/bulk",
            data={"listIds": file_id, "collectionName": "created_bulk"},
            files=[("files", ("nb.txt", b"x", "text/plain"))],
        )
        assert response.status_code == 202
        [job] = response.json()["jobs"]
        assert _wait_job(tc, job["jobId"])["status"] == "done"

    # The collection now exists and holds the file
    assert milvus_indexer.client.has_collection("created_bulk")
    response = tc.get(f"/v1/files/{file_id}", params={"collectionName": "created_bulk"})
    assert response.status_code == 200


def test_download_file_from_missing_collection_returns_404(indexer_client):
    tc, upload_dir, _ = indexer_client
    Path(upload_dir, "missing-download-doc").write_bytes(b"x")

    response = tc.get(
        "/v1/files/missing-download-doc", params={"collectionName": "missing"}
    )

    assert response.status_code == 404


def test_delete_file_from_missing_collection_returns_404(indexer_client):
    tc, upload_dir, _ = indexer_client
    Path(upload_dir, "missing-delete-doc").write_bytes(b"keep me")

    response = tc.delete(
        "/v1/files/missing-delete-doc", params={"collectionName": "missing"}
    )

    assert response.status_code == 404
    # Nothing is deleted when the collection does not exist
    assert Path(upload_dir, "missing-delete-doc").exists()


def test_update_file_in_missing_collection_returns_404(indexer_client):
    tc, upload_dir, _ = indexer_client
    Path(upload_dir, "missing-update-doc").write_bytes(b"x")

    response = tc.put(
        "/v1/files/missing-update-doc",
        data={"collectionName": "missing"},
        files={"file": ("m.txt", b"new", "text/plain")},
    )

    assert response.status_code == 404


# ---------------------------------------------------------------------------
# File indexed in another collection
# ---------------------------------------------------------------------------


def test_download_file_from_wrong_collection_returns_404(indexer_client):
    tc, *_ = indexer_client
    # "other-guarded-doc" is indexed in _OTHER_COLLECTION, not in _COLLECTION
    response = tc.get(
        "/v1/files/other-guarded-doc", params={"collectionName": _COLLECTION}
    )

    assert response.status_code == 404


def test_delete_file_from_wrong_collection_returns_404(indexer_client):
    tc, upload_dir, _ = indexer_client
    response = tc.delete(
        "/v1/files/other-guarded-doc", params={"collectionName": _COLLECTION}
    )

    assert response.status_code == 404
    # The file of the other collection is left intact
    assert Path(upload_dir, "other-guarded-doc").read_bytes() == (
        b"Other collection content."
    )


def test_update_file_in_wrong_collection_returns_404(indexer_client):
    tc, upload_dir, _ = indexer_client
    with patch("mmore.run_index_api._process_files") as process:
        response = tc.put(
            "/v1/files/other-guarded-doc",
            data={"collectionName": _COLLECTION},
            files={"file": ("g.txt", b"new", "text/plain")},
        )

    assert response.status_code == 404
    process.assert_not_called()
    # The file of the other collection is left intact
    assert Path(upload_dir, "other-guarded-doc").read_bytes() == (
        b"Other collection content."
    )


# ---------------------------------------------------------------------------
# POST /v1/files/{fileId}/move
# ---------------------------------------------------------------------------


def _rows(milvus_indexer, collection: str, file_id: str) -> list[dict]:
    return milvus_indexer.client.query(
        collection_name=collection,
        filter=f'document_id == "{file_id}"',
        output_fields=["text"],
    )


def test_move_file_to_other_collection(indexer_client, milvus_indexer):
    tc, upload_dir, _ = indexer_client
    file_id = "move-doc"
    milvus_indexer.index_documents(
        [_fake_doc(str(Path(upload_dir) / file_id), document_id=file_id)],
        collection_name=_COLLECTION,
    )

    response = tc.post(
        f"/v1/files/{file_id}/move",
        data={"targetCollectionName": _OTHER_COLLECTION},
    )

    assert response.status_code == 200
    assert response.json() == {
        "fileId": file_id,
        "collectionName": _COLLECTION,
        "targetCollectionName": _OTHER_COLLECTION,
        "chunks": 1,
    }
    # The chunks left the source and landed in the target unchanged
    assert not _rows(milvus_indexer, _COLLECTION, file_id)
    assert [
        row["text"] for row in _rows(milvus_indexer, _OTHER_COLLECTION, file_id)
    ] == ["Test document content."]


def test_move_file_to_same_collection_returns_400(indexer_client):
    tc, _, pre_id = indexer_client
    response = tc.post(
        f"/v1/files/{pre_id}/move",
        data={"targetCollectionName": _COLLECTION, "collectionName": _COLLECTION},
    )
    assert response.status_code == 400


def test_move_file_to_missing_collection_returns_404(indexer_client, milvus_indexer):
    tc, upload_dir, _ = indexer_client
    file_id = "move-missing-target-doc"
    milvus_indexer.index_documents(
        [_fake_doc(str(Path(upload_dir) / file_id), document_id=file_id)],
        collection_name=_COLLECTION,
    )

    response = tc.post(
        f"/v1/files/{file_id}/move", data={"targetCollectionName": "missing"}
    )

    assert response.status_code == 404
    # The file stays in the source collection
    assert _rows(milvus_indexer, _COLLECTION, file_id)


def test_move_missing_file_returns_404(indexer_client):
    tc, *_ = indexer_client
    response = tc.post(
        "/v1/files/never-indexed-doc/move",
        data={"targetCollectionName": _OTHER_COLLECTION},
    )
    assert response.status_code == 404


def test_move_file_while_job_in_flight_returns_409(indexer_client):
    tc, upload_dir, _ = indexer_client
    file_id = "move-busy-doc"
    release = threading.Event()

    def blocked_processing(*args, **kwargs):
        release.wait(timeout=10)
        return [_fake_doc(str(Path(upload_dir) / file_id), document_id=file_id)]

    with patch("mmore.run_index_api._process_files", side_effect=blocked_processing):
        upload = tc.post(
            "/v1/files",
            data={"fileId": file_id},
            files={"file": ("busy.txt", b"busy", "text/plain")},
        )
        assert upload.status_code == 202

        # The upload holds the file id until its job finishes
        response = tc.post(
            f"/v1/files/{file_id}/move",
            data={"targetCollectionName": _OTHER_COLLECTION},
        )

        release.set()
        assert _wait_job(tc, upload.json()["jobId"])["status"] == "done"

    assert response.status_code == 409
    assert "already being processed" in response.json()["detail"]


def test_move_file_between_different_models_returns_422(indexer_client, milvus_indexer):
    tc, upload_dir, _ = indexer_client
    file_id = "move-hetero-doc"
    hetero_collection = "move_hetero_col"
    with (
        patch(
            "mmore.index.indexer.DenseModel.from_config",
            return_value=DeterministicFakeEmbedding(size=_HETERO_DIM),
        ),
        patch(
            "mmore.index.indexer.SparseModel.from_config",
            return_value=FakeSparseEmbedding(),
        ),
    ):
        Indexer(
            dense_model_config=_HETERO_DENSE,
            sparse_model_config=_HETERO_SPARSE,
            client=milvus_indexer.client,
        ).index_documents(
            [_fake_doc(str(Path(upload_dir) / "hetero"), document_id="hetero")],
            collection_name=hetero_collection,
        )
    milvus_indexer.index_documents(
        [_fake_doc(str(Path(upload_dir) / file_id), document_id=file_id)],
        collection_name=_COLLECTION,
    )

    response = tc.post(
        f"/v1/files/{file_id}/move",
        data={"targetCollectionName": hetero_collection},
    )

    assert response.status_code == 422
    assert _rows(milvus_indexer, _COLLECTION, file_id)
    assert not _rows(milvus_indexer, hetero_collection, file_id)


def test_move_failure_allows_retry(indexer_client, milvus_indexer):
    tc, upload_dir, _ = indexer_client
    file_id = "move-retry-doc"
    milvus_indexer.index_documents(
        [_fake_doc(str(Path(upload_dir) / file_id), document_id=file_id)],
        collection_name=_COLLECTION,
    )
    client = milvus_indexer.client
    real_insert = client.insert

    def insert_then_fail(*args, **kwargs):
        real_insert(*args, **kwargs)  # the batch lands, then the call errors
        raise RuntimeError("milvus timeout")

    with patch.object(client, "insert", side_effect=insert_then_fail):
        response = tc.post(
            f"/v1/files/{file_id}/move",
            data={"targetCollectionName": _OTHER_COLLECTION},
        )
    assert response.status_code == 500
    # The source is untouched; the partial copy is removed on retry.
    assert _rows(milvus_indexer, _OTHER_COLLECTION, file_id)
    assert _rows(milvus_indexer, _COLLECTION, file_id)

    retry = tc.post(
        f"/v1/files/{file_id}/move",
        data={"targetCollectionName": _OTHER_COLLECTION},
    )
    assert retry.status_code == 200
    assert _rows(milvus_indexer, _OTHER_COLLECTION, file_id)


def test_move_file_with_unreadable_model_returns_422(indexer_client, milvus_indexer):
    tc, upload_dir, _ = indexer_client
    file_id = "move-no-model-doc"
    milvus_indexer.index_documents(
        [_fake_doc(str(Path(upload_dir) / file_id), document_id=file_id)],
        collection_name=_COLLECTION,
    )

    with patch(
        "mmore.run_index_api.get_model_from_index", side_effect=KeyError("model_name")
    ):
        response = tc.post(
            f"/v1/files/{file_id}/move",
            data={"targetCollectionName": _OTHER_COLLECTION},
        )

    assert response.status_code == 422
    assert _rows(milvus_indexer, _COLLECTION, file_id)


def test_move_model_database_failure_returns_500(indexer_client, milvus_indexer):
    tc, upload_dir, _ = indexer_client
    file_id = "move-model-failure-doc"
    milvus_indexer.index_documents(
        [_fake_doc(str(Path(upload_dir) / file_id), document_id=file_id)],
        collection_name=_COLLECTION,
    )
    with patch(
        "mmore.run_index_api.get_model_from_index", side_effect=RuntimeError("offline")
    ):
        response = tc.post(
            f"/v1/files/{file_id}/move",
            data={"targetCollectionName": _OTHER_COLLECTION},
        )
    assert response.status_code == 500
    assert _rows(milvus_indexer, _COLLECTION, file_id)


def test_move_retries_after_partial_copy(indexer_client, milvus_indexer):
    tc, upload_dir, _ = indexer_client
    file_id = "move-multi-batch-doc"
    file_path = Path(upload_dir) / file_id
    file_path.write_bytes(b"original")
    documents = []
    for i in range(257):
        doc = _fake_doc(str(file_path), document_id=file_id)
        doc.id = f"{file_id}+{i:03}"
        doc.metadata.extra["marker"] = f"metadata-{i}"
        documents.append(doc)
    milvus_indexer.index_documents(documents, collection_name=_COLLECTION)

    def rows(collection):
        return sorted(
            milvus_indexer.client.query(
                collection_name=collection,
                filter=f'document_id == "{file_id}"',
                output_fields=[
                    "id",
                    "document_id",
                    "text",
                    "file_path",
                    "marker",
                    "dense_embedding",
                    "sparse_embedding",
                ],
                limit=1000,
            ),
            key=lambda row: row["id"],
        )

    original_rows = rows(_COLLECTION)
    insert = milvus_indexer.client.insert
    calls = 0

    def fail_second_insert(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("simulated copy failure")
        return insert(*args, **kwargs)

    with patch.object(milvus_indexer.client, "insert", side_effect=fail_second_insert):
        response = tc.post(
            f"/v1/files/{file_id}/move",
            data={"targetCollectionName": _OTHER_COLLECTION},
        )
    assert response.status_code == 500
    assert calls == 2
    assert rows(_COLLECTION) == original_rows
    assert len(rows(_OTHER_COLLECTION)) == 256
    assert (
        tc.put(
            f"/v1/files/{file_id}",
            files={"file": ("replacement.txt", b"replacement", "text/plain")},
        ).status_code
        == 409
    )

    response = tc.post(
        f"/v1/files/{file_id}/move", data={"targetCollectionName": _OTHER_COLLECTION}
    )
    assert response.status_code == 200
    assert response.json()["chunks"] == 257
    assert not rows(_COLLECTION)
    assert rows(_OTHER_COLLECTION) == original_rows
    assert file_path.read_bytes() == b"original"


def test_move_retries_after_source_deletion(indexer_client, milvus_indexer):
    tc, upload_dir, _ = indexer_client
    file_id = "move-deleted-doc"
    milvus_indexer.index_documents(
        [_fake_doc(str(Path(upload_dir) / file_id), document_id=file_id)],
        collection_name=_COLLECTION,
    )
    flush = milvus_indexer.client.flush

    def fail_source_flush(collection_name, *args, **kwargs):
        if collection_name == _COLLECTION:
            raise RuntimeError("simulated interruption after delete")
        return flush(collection_name, *args, **kwargs)

    with patch.object(milvus_indexer.client, "flush", side_effect=fail_source_flush):
        response = tc.post(
            f"/v1/files/{file_id}/move",
            data={"targetCollectionName": _OTHER_COLLECTION},
        )
    assert response.status_code == 500
    assert _rows(milvus_indexer, _OTHER_COLLECTION, file_id)

    response = tc.post(
        f"/v1/files/{file_id}/move", data={"targetCollectionName": _OTHER_COLLECTION}
    )
    assert response.status_code == 200
    assert response.json()["chunks"] == 1
    assert not _rows(milvus_indexer, _COLLECTION, file_id)
    assert len(_rows(milvus_indexer, _OTHER_COLLECTION, file_id)) == 1


def test_update_does_not_recreate_file_moved_before_submit(
    indexer_client, milvus_indexer
):
    from mmore.job_queue import JobQueue

    tc, upload_dir, _ = indexer_client
    file_id = "move-before-update-submit"
    file_path = Path(upload_dir) / file_id
    file_path.write_bytes(b"original")
    milvus_indexer.index_documents(
        [_fake_doc(str(file_path), document_id=file_id)],
        collection_name=_COLLECTION,
    )
    submit = JobQueue.submit

    def move_then_submit(queue, *args, **kwargs):
        response = tc.post(
            f"/v1/files/{file_id}/move",
            data={"targetCollectionName": _OTHER_COLLECTION},
        )
        assert response.status_code == 200
        return submit(queue, *args, **kwargs)

    with patch.object(JobQueue, "submit", autospec=True, side_effect=move_then_submit):
        response = tc.put(
            f"/v1/files/{file_id}",
            files={"file": ("replacement.txt", b"replacement", "text/plain")},
        )
    assert response.status_code == 202
    assert _wait_job(tc, response.json()["jobId"])["status"] == "failed"
    assert not _rows(milvus_indexer, _COLLECTION, file_id)
    assert _rows(milvus_indexer, _OTHER_COLLECTION, file_id)
    assert file_path.read_bytes() == b"original"


def test_delete_file_while_job_in_flight_returns_409(indexer_client):
    tc, upload_dir, _ = indexer_client
    file_id = "delete-busy-doc"
    release = threading.Event()

    def blocked_processing(*args, **kwargs):
        release.wait(timeout=10)
        return [_fake_doc(str(Path(upload_dir) / file_id), document_id=file_id)]

    with patch("mmore.run_index_api._process_files", side_effect=blocked_processing):
        upload = tc.post(
            "/v1/files",
            data={"fileId": file_id},
            files={"file": ("busy.txt", b"busy", "text/plain")},
        )
        assert upload.status_code == 202

        # Same reservation as a move: delete must wait its turn
        response = tc.delete(f"/v1/files/{file_id}")

        release.set()
        assert _wait_job(tc, upload.json()["jobId"])["status"] == "done"

    assert response.status_code == 409
    assert Path(upload_dir, file_id).exists()


def test_delete_cancels_unfinished_move_to_dropped_collection(
    indexer_client, milvus_indexer
):
    tc, upload_dir, _ = indexer_client
    file_id = "move-cancel-doc"
    target = "move_cancel_target"
    client = milvus_indexer.client
    file_path = Path(upload_dir) / file_id
    file_path.write_bytes(b"original")
    milvus_indexer.index_documents(
        [_fake_doc(str(file_path), document_id=file_id)], collection_name=_COLLECTION
    )
    milvus_indexer.index_documents(
        [_fake_doc(str(Path(upload_dir) / "seed"), document_id="seed")],
        collection_name=target,
    )

    with patch.object(client, "insert", side_effect=RuntimeError("copy failure")):
        response = tc.post(
            f"/v1/files/{file_id}/move", data={"targetCollectionName": target}
        )
    assert response.status_code == 500
    client.drop_collection(target)
    # The move can never finish now
    retry = tc.post(f"/v1/files/{file_id}/move", data={"targetCollectionName": target})
    assert retry.status_code == 404

    response = tc.delete(f"/v1/files/{file_id}")

    assert response.status_code == 200
    assert not _rows(milvus_indexer, _COLLECTION, file_id)
    assert not file_path.exists()
    # The file id is free again
    assert tc.delete(f"/v1/files/{file_id}").status_code == 404


@pytest.mark.parametrize("copied", [False, True])
def test_interrupted_move_cancellation_must_finish_deleting(
    indexer_client, milvus_indexer, copied
):
    tc, upload_dir, _ = indexer_client
    file_id = f"move-interrupted-cancel-{copied}"
    file_path = Path(upload_dir) / file_id
    file_path.write_bytes(b"original")
    client = milvus_indexer.client
    milvus_indexer.index_documents(
        [_fake_doc(str(file_path), document_id=file_id)], collection_name=_COLLECTION
    )
    flush = client.flush

    def fail_source_flush(collection, *args, **kwargs):
        if collection == _COLLECTION:
            raise RuntimeError("interrupted after copy")
        return flush(collection, *args, **kwargs)

    failure = (
        patch.object(client, "flush", side_effect=fail_source_flush)
        if copied
        else patch.object(client, "insert", side_effect=RuntimeError("copy failure"))
    )
    with failure:
        response = tc.post(
            f"/v1/files/{file_id}/move",
            data={"targetCollectionName": _OTHER_COLLECTION},
        )
    assert response.status_code == 500
    assert (
        tc.delete(
            f"/v1/files/{file_id}", params={"collectionName": "wrong_collection"}
        ).status_code
        == 404
    )
    assert _rows(milvus_indexer, _OTHER_COLLECTION if copied else _COLLECTION, file_id)

    def fail_target_flush(collection, *args, **kwargs):
        if collection == _OTHER_COLLECTION:
            raise RuntimeError("interrupted cancellation")
        return flush(collection, *args, **kwargs)

    with patch.object(client, "flush", side_effect=fail_target_flush):
        response = tc.delete(f"/v1/files/{file_id}")
    assert response.status_code == 500
    retry_move = tc.post(
        f"/v1/files/{file_id}/move",
        data={"targetCollectionName": _OTHER_COLLECTION},
    )
    assert retry_move.status_code == 409
    assert tc.delete(f"/v1/files/{file_id}").status_code == 200
    assert not file_path.exists()


def test_move_lite_does_not_probe_partitions(indexer_client, milvus_indexer):
    tc, upload_dir, _ = indexer_client
    file_id = "move-lite-no-partition-probe"
    milvus_indexer.index_documents(
        [_fake_doc(str(Path(upload_dir) / file_id), document_id=file_id)],
        collection_name=_COLLECTION,
    )
    with patch.object(milvus_indexer.client, "list_partitions") as list_partitions:
        response = tc.post(
            f"/v1/files/{file_id}/move",
            data={"targetCollectionName": _OTHER_COLLECTION},
        )
    assert response.status_code == 200
    list_partitions.assert_not_called()
    assert not _rows(milvus_indexer, _COLLECTION, file_id)
    assert _rows(milvus_indexer, _OTHER_COLLECTION, file_id)
