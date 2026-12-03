"""The caches that share loaded models across collections (the retriever API and the
indexer API) must not reuse a model loaded with other settings."""

from unittest.mock import patch

from mmore import utils
from mmore.rag.model import DenseModelConfig, SparseModelConfig
from mmore.run_retriever import _models_key

QWEN = "Qwen/Qwen3-Embedding-4B"


def test_models_key_includes_every_dense_setting():
    sparse = SparseModelConfig(model_name="splade")
    plain = DenseModelConfig(model_name=QWEN)
    assert utils.models_key(plain, sparse) == utils.models_key(
        DenseModelConfig(model_name=QWEN), sparse
    )
    for other in (
        DenseModelConfig(model_name=QWEN, query_instruction="Find IHL rules"),
        DenseModelConfig(model_name=QWEN, dtype="bfloat16"),
    ):
        assert utils.models_key(other, sparse) != utils.models_key(plain, sparse)
        assert _models_key(other, sparse) != _models_key(plain, sparse)


def test_shared_indexer_is_not_reused_across_settings(monkeypatch):
    monkeypatch.setattr(utils, "indexers", {})
    sparse = SparseModelConfig(model_name="splade")
    with patch(
        "mmore.index.indexer.Indexer", side_effect=lambda **kw: object()
    ) as indexer:
        a = utils._get_shared_indexer(
            (DenseModelConfig(model_name=QWEN), sparse),
            "uri",
            "db",
            None,
            client=object(),
        )
        b = utils._get_shared_indexer(
            (
                DenseModelConfig(model_name=QWEN, query_instruction="Find IHL rules"),
                sparse,
            ),
            "uri",
            "db",
            None,
            client=object(),
        )
        again = utils._get_shared_indexer(
            (DenseModelConfig(model_name=QWEN), sparse),
            "uri",
            "db",
            None,
            client=object(),
        )
    assert a is not b and again is a and indexer.call_count == 2
