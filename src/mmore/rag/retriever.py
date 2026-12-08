"""
Vector database retriever using Milvus for efficient similarity search.
Works in conjunction with the Indexer class for document retrieval.
"""

import logging
import time
from dataclasses import dataclass, field
from itertools import chain
from typing import Any, Callable, Dict, List, Literal, Optional, Tuple, cast, get_args

import torch
from langchain_community.utilities import DuckDuckGoSearchAPIWrapper
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.retrievers import BaseRetriever
from langchain_milvus.utils.sparse import BaseSparseEmbedding
from pymilvus import AnnSearchRequest, MilvusClient, RRFRanker, WeightedRanker
from transformers import (
    AutoModelForCausalLM,
    AutoModelForSequenceClassification,
    AutoTokenizer,
)
from transformers.modeling_utils import PreTrainedModel
from transformers.tokenization_utils_base import PreTrainedTokenizerBase

from ..index.indexer import DBConfig, get_model_from_index
from ..utils import load_config
from ..ux import loading_model
from .model.dense.base import DenseModel, DenseModelConfig
from .model.sparse.base import SparseModel, SparseModelConfig

logger = logging.getLogger(__name__)

# https://milvus.io/docs/fr/limitations.md
_MILVUS_QUERY_MAX_ROWS = 16384

RerankerType = Literal["cross_encoder", "qwen3"]

# Qwen3-Reranker's prompt (https://huggingface.co/Qwen/Qwen3-Reranker-4B): the
# score of a document is log P("yes") against "no" as the next token.
_QWEN3_RERANKER_PREFIX = (
    "<|im_start|>system\nJudge whether the Document meets the requirements based on "
    'the Query and the Instruct provided. Note that the answer can only be "yes" or '
    '"no".<|im_end|>\n<|im_start|>user\n'
)
_QWEN3_RERANKER_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
_QWEN3_RERANKER_DEFAULT_INSTRUCTION = (
    "Given a web search query, retrieve relevant passages that answer the query"
)


@dataclass
class RetrieverConfig:
    db: DBConfig = field(default_factory=DBConfig)
    hybrid_search_weight: float = 0.5
    # How hybrid search fuses the dense and sparse results. "weighted" sums
    # Milvus's normalized scores (hybrid_search_weight for dense); "rrf" sums
    # reciprocal ranks 1 / (rrf_k + rank), so models whose scores live on
    # different scales (e.g. SPLADE vs cosine) count equally. With "rrf",
    # scores (and so min_score) are at most 2 / (rrf_k + 1).
    hybrid_ranker: Literal["weighted", "rrf"] = "weighted"
    rrf_k: int = 60
    k: int = 1
    collection_name: str = "my_docs"
    use_web: bool = False
    reranker_model_name: Optional[str] = "BAAI/bge-reranker-base"
    # "cross_encoder": a sequence classification model scoring (query, document)
    # pairs, e.g. BAAI/bge-reranker-*. "qwen3": Qwen/Qwen3-Reranker-*, a causal
    # LM scored by its "yes" token, with reranker_instruction as the task.
    reranker_type: RerankerType = "cross_encoder"
    reranker_instruction: str = _QWEN3_RERANKER_DEFAULT_INSTRUCTION
    # qwen3 only: cap on the prompt length in tokens. The cross-encoder
    # truncates at its tokenizer's model_max_length (512 for bge-reranker).
    reranker_max_length: int = 1024
    # Number of chunks retrieved for the reranker, of which the k best are kept.
    # None: the reranker reorders the k retrieved chunks only.
    rerank_candidates: Optional[int] = None
    jobs_per_gpu: int = 1
    # None below gives by default a queue size of num_gpu * jobs_per_gpu * 10
    max_queue_size: Optional[int] = None
    pdf_processor: str = "PDFPyMuPDF4LLMProcessor"


def _qwen3_prompt_ids(tok: Any) -> Tuple[List[int], List[int]]:
    """Token ids of the fixed Qwen3-Reranker prompt parts (prefix, suffix)."""
    return (
        tok.encode(_QWEN3_RERANKER_PREFIX, add_special_tokens=False),
        tok.encode(_QWEN3_RERANKER_SUFFIX, add_special_tokens=False),
    )


def _qwen3_room(max_length: int, fixed: int) -> int:
    """Tokens left for instruction, query and document once the fixed prompt
    parts (`fixed` tokens) are counted; reject a budget that leaves none (a
    negative slice would cut from the end instead of truncating)."""
    room = max_length - fixed
    if room <= 0:
        raise ValueError(
            f"reranker_max_length={max_length} leaves no room for the document: the "
            f"Qwen3-Reranker prompt alone takes {fixed} tokens; use at least {fixed + 1}"
        )
    return room


class Retriever(BaseRetriever):
    """Handles similarity-based document retrieval from Milvus."""

    dense_model: Embeddings
    sparse_model: BaseSparseEmbedding
    client: MilvusClient
    hybrid_search_weight: float
    k: int
    use_web: bool
    reranker_model: Optional[PreTrainedModel]
    reranker_tokenizer: Optional[PreTrainedTokenizerBase]
    hybrid_ranker: Literal["weighted", "rrf"] = "weighted"
    rrf_k: int = 60
    reranker_type: RerankerType = "cross_encoder"
    reranker_instruction: str = _QWEN3_RERANKER_DEFAULT_INSTRUCTION
    # qwen3 only: cap on the prompt length in tokens. The cross-encoder
    # truncates at its tokenizer's model_max_length (512 for bge-reranker).
    reranker_max_length: int = 1024
    rerank_candidates: Optional[int] = None

    _search_types = Literal["dense", "sparse", "hybrid"]

    _retrieve_seconds: float = 0.0
    _rerank_seconds: float = 0.0

    # To retrieve the current step within the Retriever (retrieve, rerank or generation)
    _stage_callback: Optional[Callable[[str], None]] = None

    def set_stage_callback(self, callback: Optional[Callable[[str], None]]) -> None:
        self._stage_callback = callback

    def _emit_stage(self, stage: str) -> None:
        if self._stage_callback is not None:
            self._stage_callback(stage)

    def pop_timings(self) -> Tuple[float, float]:
        """Return (retrieve_seconds, rerank_seconds) accumulated so far and reset."""
        retrieve, rerank = self._retrieve_seconds, self._rerank_seconds
        self._retrieve_seconds = 0.0
        self._rerank_seconds = 0.0
        return retrieve, rerank

    @classmethod
    def from_config(cls, config: str | RetrieverConfig):
        if isinstance(config, str):
            config = load_config(config, RetrieverConfig)

        # Init the client
        client = MilvusClient(uri=config.db.uri, db_name=config.db.name)

        if not client.has_collection(config.collection_name):
            raise ValueError(
                f"The Milvus database has not been initialized yet / does not have a collection {config.collection_name}. "
                "Ensure the path is valid with a database that was already populated with the indexer."
            )

        # Init models
        dense_model_config = cast(
            DenseModelConfig,
            get_model_from_index(client, "dense_embedding", config.collection_name),
        )
        dense_model = DenseModel.from_config(dense_model_config)
        logger.debug(f"Loaded dense model: {dense_model_config}")

        sparse_model_config = cast(
            SparseModelConfig,
            get_model_from_index(client, "sparse_embedding", config.collection_name),
        )
        sparse_model = SparseModel.from_config(sparse_model_config)
        logger.debug(f"Loaded sparse model: {sparse_model_config}")

        # Load reranker from Hugging Face
        if config.reranker_model_name:
            device = (
                "cuda"
                if torch.cuda.is_available()
                else "mps"
                if torch.backends.mps.is_available()
                else "cpu"
            )
            with loading_model(f"the reranker model ({config.reranker_model_name})"):
                if config.reranker_type == "qwen3":
                    reranker_tokenizer = AutoTokenizer.from_pretrained(
                        config.reranker_model_name, padding_side="left"
                    )
                    # fail at start-up, not on the first query
                    _qwen3_room(
                        config.reranker_max_length,
                        sum(map(len, _qwen3_prompt_ids(reranker_tokenizer))),
                    )
                    # cast: transformers' typing of .to() on causal LMs rejects a device
                    reranker_model = cast(
                        Any,
                        AutoModelForCausalLM.from_pretrained(
                            config.reranker_model_name,
                            torch_dtype=torch.bfloat16 if device == "cuda" else None,
                        ),
                    ).to(device)
                else:
                    reranker_tokenizer = AutoTokenizer.from_pretrained(
                        config.reranker_model_name
                    )
                    reranker_model = AutoModelForSequenceClassification.from_pretrained(
                        config.reranker_model_name
                    ).to(device)

            logger.debug(f"Loaded reranker model: {config.reranker_model_name}")
        else:
            reranker_model = reranker_tokenizer = None

        return cls(
            dense_model=dense_model,
            sparse_model=sparse_model,
            client=client,
            hybrid_search_weight=config.hybrid_search_weight,
            hybrid_ranker=config.hybrid_ranker,
            rrf_k=config.rrf_k,
            k=config.k,
            use_web=config.use_web,
            reranker_model=reranker_model,
            reranker_tokenizer=reranker_tokenizer,
            reranker_type=config.reranker_type,
            reranker_instruction=config.reranker_instruction,
            reranker_max_length=config.reranker_max_length,
            rerank_candidates=config.rerank_candidates,
        )

    def with_models(
        self,
        dense_model_config: DenseModelConfig,
        sparse_model_config: SparseModelConfig,
    ) -> "Retriever":
        """Copy of this retriever embedding queries with other models.

        The Milvus client and the reranker are shared with this retriever.
        """
        return self.model_copy(
            update={
                "dense_model": DenseModel.from_config(dense_model_config),
                "sparse_model": SparseModel.from_config(sparse_model_config),
            }
        )

    def compute_query_embeddings(
        self, query: str
    ) -> Tuple[List[List[float]], List[Dict[int, float]]]:
        """Compute both dense and sparse embeddings for the query."""
        dense_embedding = [self.dense_model.embed_query(query)]
        sparse_embedding = [self.sparse_model.embed_query(query)]

        return dense_embedding, sparse_embedding

    def retrieve(
        self,
        query: str,
        collection_name: str = "my_docs",
        partition_names: Optional[List[str]] = None,
        min_score: float = -1.0,  # -1.0 is the minimum possible score anyway
        k: int = 1,
        output_fields: List[str] = [
            "text",
            "paragraph_positions",
            "file_path",
        ],
        search_type: str = "hybrid",  # Options: "dense", "sparse", "hybrid"
        document_ids: List[str] = [],  # Optional: candidate doc IDs to restrict search
    ) -> List[Dict[str, Any]]:
        """
        Retrieve top-k similar documents for a given query.

        This method computes dense and sparse query embeddings and builds two separate search requests (one for dense and one for sparse). If candidate document IDs are provided, a filter expression is attacked to both search requests to restrict the search to those documents only.

        Args:
            query: Search query string
            collection_name: the Milvus collection to search in
            partition_names: Specific partitions within the collection
            min_score: Minimal similarity score
            k: Number of documents to retrieve
            output_fields: Fields to return in results
            search_type: Type of search to perform ("dense", "sparse", or "hybrid")
            document_ids: Candidate document Ids to filter the search

        Returns:
            The raw search results (a nested list of dictionaries) returned by Milvus
        """
        if k == 0:
            return []

        assert search_type in get_args(self._search_types), (
            f"Invalid search_type: {search_type}. Must be 'dense', 'sparse', or 'hybrid'"
        )

        # Combute both dense and sparse embeddings for the query
        dense_embedding, sparse_embedding = self.compute_query_embeddings(query)

        # Build a filter expression if candidate document IDs are provided.
        # The expression will restrict the search to documents with Ids in the given list
        if document_ids:
            # Create a comme-seperated string of quoted document IDs
            ids_str = ",".join(f'"{d}"' for d in document_ids)
            expr = f"document_id in [{ids_str}]"
        else:
            # No filtering if doc_ids is not provided
            expr = None

        # Prepare the search request for the dense embeddings
        # This request searches within the "dense_embedding" field using cosine similarity
        search_param_1 = {
            "data": dense_embedding,  # Query vector
            "anns_field": "dense_embedding",  # Field to search in
            "param": {
                "metric_type": "COSINE",  # This parameter value must be identical to the one used in the collection schema
                "params": {"nprobe": 10},
            },
            "limit": k,
            "expr": expr,
        }

        # Attach the filtering expression if available
        if expr is not None:
            search_param_1["expr"] = expr

        # Prepare the search request for the sparse embeddings.
        # This request searches within the "sparse_embedding" field using the inner product (IP)
        search_param_2 = {
            "data": sparse_embedding,  # Query vector
            "anns_field": "sparse_embedding",  # Field to search in
            "param": {
                "metric_type": "IP",  # This parameter value must be identical to the one used in the collection schema
                "params": {"nprobe": 10},
            },
            "limit": k,
            "expr": expr,
        }

        # Attach the filtering expression if available
        if expr is not None:
            search_param_2["expr"] = expr

        if search_type in ("dense", "sparse"):
            # A single search on the one field. Fusing with the other field at
            # weight 0 would still rank its hits, and the weight is the dense one.
            single = search_param_1 if search_type == "dense" else search_param_2
            res = self.client.search(
                collection_name=collection_name,
                data=single["data"],
                anns_field=single["anns_field"],
                search_params=single["param"],
                filter=expr or "",
                limit=k,
                output_fields=output_fields,
                partition_names=partition_names,
            )
        else:
            # Create AnnSearchRequest objects from the parameter dictionaries
            request_1 = AnnSearchRequest(**search_param_1)
            request_2 = AnnSearchRequest(**search_param_2)

            # Call the Milvus hybrid_search to perform both searches and fuse
            # the results (see RetrieverConfig.hybrid_ranker)
            if self.hybrid_ranker == "rrf":
                ranker = RRFRanker(self.rrf_k)
            else:
                ranker = WeightedRanker(
                    self.hybrid_search_weight, 1 - self.hybrid_search_weight
                )
            res = self.client.hybrid_search(
                reqs=[request_1, request_2],  # List of AnnSearchRequests
                ranker=ranker,
                limit=k,
                output_fields=output_fields,
                collection_name=collection_name,
                partition_names=partition_names,
            )

        # Apply the threshold of min_score
        return list(
            filter(lambda x: x["distance"] >= min_score, res[0])
        )  # 0 because there is only one query

    def batch_retrieve(
        self,
        queries: List[str],
        collection_name: str = "my_docs",
        partition_names: List[str] = [],
        min_score: float = -1.0,  # -1.0 is the minimum possible score anyway
        k: int = 1,
        output_fields: List[str] = [
            "text",
            "paragraph_positions",
            "file_path",
        ],
        search_type: str = "hybrid",
    ) -> List[List[Dict[str, Any]]]:
        """
        Batch retrieve documents for multiple queries.

        Args:
            queries: List of search query strings
            collection_name: Name of the collection in which the research has to be done
            partition_names: Names of the partitions in which the research has to be done
            min_score: Minimal score of the documents to retrieve
            k: Number of documents to retrieve per query
            output_fields: Fields to return in results
            search_type: Type of search to perform

        Returns:
            List of results for each query
        """
        all_results = []
        for query in queries:
            results = self.retrieve(
                query=query,
                collection_name=collection_name,
                partition_names=partition_names,
                min_score=min_score,
                k=k,
                output_fields=output_fields,
                search_type=search_type,
            )
            all_results.append(results)
        return all_results

    @torch.no_grad()
    def _cross_encoder_scores(self, query: str, texts: List[str]) -> torch.Tensor:
        assert self.reranker_tokenizer is not None
        assert self.reranker_model is not None
        inputs = self.reranker_tokenizer(
            [query] * len(texts),
            texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
        ).to(self.reranker_model.device)
        return self.reranker_model(**inputs).logits.squeeze(-1)  # shape: (batch,)

    @torch.no_grad()
    def _qwen3_scores(self, query: str, texts: List[str]) -> torch.Tensor:
        """log P("yes") of Qwen3-Reranker for each document, the document
        truncated so that the prompt fits in reranker_max_length tokens."""
        tok, model = self.reranker_tokenizer, self.reranker_model
        assert tok is not None and model is not None
        prefix, suffix = _qwen3_prompt_ids(tok)
        room = _qwen3_room(self.reranker_max_length, len(prefix) + len(suffix))
        ids = [
            prefix
            + tok.encode(
                f"<Instruct>: {self.reranker_instruction}\n<Query>: {query}\n<Document>: {text}",
                add_special_tokens=False,
            )[:room]
            + suffix
            for text in texts
        ]
        inputs = tok.pad({"input_ids": ids}, padding=True, return_tensors="pt").to(
            model.device
        )
        # Only the last position's logits (padding is on the left): the full
        # (batch, length, vocabulary) tensor is ~11 GiB for 32 x 1024 tokens.
        last = model(**inputs, logits_to_keep=1).logits[:, -1, :]
        yes = tok.convert_tokens_to_ids("yes")
        no = tok.convert_tokens_to_ids("no")
        pair = torch.stack([last[:, no], last[:, yes]], dim=1).float()
        return torch.log_softmax(pair, dim=1)[:, 1]

    def rerank(
        self, query: str, docs: List[Document], batch_size: int = 32
    ) -> List[Document]:
        """Re-rank documents using the reranker model in efficient batches."""
        assert self.reranker_tokenizer is not None
        assert self.reranker_model is not None

        if not docs:
            return []

        scores = []

        # Process documents in batches
        for i in range(0, len(docs), batch_size):
            batch_docs = docs[i : i + batch_size]
            texts = [doc.page_content for doc in batch_docs]
            if self.reranker_type == "qwen3":
                logits = self._qwen3_scores(query, texts)
            else:
                logits = self._cross_encoder_scores(query, texts)

            # Collect scores for this batch
            scores.extend((doc, score.item()) for doc, score in zip(batch_docs, logits))

        # Sort by reranker score and persist scores for the judge / metrics
        sorted_pairs = sorted(scores, key=lambda x: x[1], reverse=True)
        reranked: List[Document] = []
        for rank_i, (doc, score) in enumerate(sorted_pairs, start=1):
            doc.metadata["rerank_score"] = score
            doc.metadata["rank"] = rank_i
            reranked.append(doc)
        return reranked

    def _get_relevant_documents(
        self,
        query: str | Dict[str, Any],
        *,
        run_manager: CallbackManagerForRetrieverRun,
        **kwargs: Any,
    ) -> List[Document]:
        """Retrieve relevant documents from Milvus. This is necessary for compatibility with LangChain."""

        if isinstance(query, str):
            query_input: str = query
            collection_name: str = kwargs.get("collection_name", "my_docs")
            document_ids: List[str] = kwargs.get("document_ids", [])
        else:
            if "input" not in query:
                raise ValueError("Missing query input")

            query_input: str = query["input"]
            collection_name: str = query.get("collection_name", "my_docs")
            document_ids: List[str] = query.get("document_ids", [])

        partition_names: Optional[List[str]] = kwargs.get("partition_names", None)
        min_score: float = kwargs.get("min_score", -1.0)
        k: int = kwargs.get("k", self.k)

        if k == 0:
            return []

        # With rerank_candidates, retrieve more chunks than k for the reranker
        # to choose from, and keep its k best below.
        widen = bool(self.reranker_model and self.rerank_candidates)
        n_retrieve = max(k, cast(int, self.rerank_candidates)) if widen else k

        self._emit_stage("retrieve")
        time_start = time.perf_counter()
        results = self.retrieve(
            query=query_input,
            collection_name=collection_name,
            partition_names=partition_names,
            min_score=min_score,
            k=n_retrieve,
            document_ids=document_ids,
        )
        retrieve_elapsed = time.perf_counter() - time_start

        def parse_result(result: Dict[str, Any], i: int, offset: int = 0) -> Document:
            return Document(
                page_content=result["entity"]["text"],
                metadata={
                    "id": result["id"],
                    "rank": offset + i + 1,
                    "similarity": result["distance"],
                    "paragraph_positions": result["entity"].get(
                        "paragraph_positions", []
                    ),
                    "file_path": result["entity"].get("file_path", ""),
                },
            )

        def parse_results(
            results: List[Dict[str, Any]], offset: int = 0
        ) -> List[Document]:
            return [parse_result(result, i, offset) for i, result in enumerate(results)]

        web_docs: List[Document] = []
        if self.use_web:
            web_docs = self._get_web_documents(query_input, max_results=self.k)
            milvus_docs = parse_results(results, len(web_docs))
            docs = web_docs + milvus_docs
        else:
            docs = parse_results(results)

        # Apply reranker
        rerank_elapsed = 0.0
        if self.reranker_model:
            self._emit_stage("rerank")
            time_start = time.perf_counter()
            docs = self.rerank(query_input, docs)
            rerank_elapsed = time.perf_counter() - time_start
            if widen:
                # Keep the k best chunks; web results are kept as without
                # rerank_candidates (up to k of them, on top of the k chunks).
                web_ids = {id(d) for d in web_docs}
                chunks = [d for d in docs if id(d) not in web_ids][:k]
                kept = web_ids | {id(d) for d in chunks}
                docs = [d for d in docs if id(d) in kept]

        self._retrieve_seconds += retrieve_elapsed
        self._rerank_seconds += rerank_elapsed

        return docs

    def _get_web_documents(self, query: str, max_results: int = 5) -> List[Document]:
        """Fetch additional context from the web via DuckDuckGo."""
        logger.debug("Performing web search...")
        try:
            wrapper = DuckDuckGoSearchAPIWrapper()
            results = wrapper.results(query, max_results=max_results)
            return [
                Document(
                    page_content=result["snippet"],
                    metadata={
                        "source": "duckduckgo",
                        "url": result["link"],
                        "title": result["title"],
                        "rank": i + 1,
                    },
                )
                for i, result in enumerate(results)
            ]
        except Exception as e:
            logger.warning(f"Langchain-DuckDuckGo search failed: {e}")
            return []

    def get_documents_by_ids(
        self, doc_ids: list[str], collection_name: str = "my_docs"
    ) -> list[Document]:
        """
        Fetch documents with the specified IDs from Milvus (if they exist).
        """

        # If no document IDs are provided, return empty list
        if not doc_ids:
            return []

        # Build a comma-seperated string of document IDs, each wrapped in double quotes
        # example: if doc_ids = ["doc1", "doc2"],
        # ids_str becomes '"doc1", "doc2"'
        # This format is required for querying the "id" PK field in Milvus which is a VARCHAR
        ids_str = ",".join(f'"{d}"' for d in doc_ids)
        expr = f"id in [{ids_str}]"

        logger.info(f"Querying Milvus by expr: {expr}")

        results = self.client.query(collection_name, expr, ["id", "text"])

        # If the query returned no results, log a warning
        if not results:
            logger.warning(f"Warning: No documents found for the given IDs: {doc_ids}")
        else:
            # Extract IDs of retrieved documents.
            found_ids = {row["id"] for row in results}
            # Determine which requested IDs were not found (if any)
            missing_ids = [doc_id for doc_id in doc_ids if doc_id not in found_ids]
            if missing_ids:
                logger.warning(
                    f"Warning: The following IDs were not found: {missing_ids}"
                )

        # Convert the returned rows into Document objects
        # Each document contains the text and metadata
        return [
            Document(page_content=row["text"], metadata={"id": row["id"]})
            for row in results
        ]

    def list_files(
        self, collection_name: str, limit: Optional[int] = None
    ) -> List[Dict[str, Any]]:
        """
        List up to ``limit`` unique files currently stored in the database, sorted
        by file id.

        Args:
            collection_name: Name of the Milvus collection to query.
            limit: Maximum number of *files* to return. The Milvus iterator
                scans records in the order of the collection's primary key,
                defined by the ``id`` field in ``Indexer._create_collection_with_schema``
                (``mmore/index/indexer.py``). Iteration stops as soon as
                ``limit`` distinct files have been seen. ``None`` (the default)
                returns every file in the collection.
        """

        id_to_filename: Dict[str, str] = {}

        try:
            iterator = self.client.query_iterator(
                collection_name=collection_name,
                filter='document_id != ""',
                output_fields=["document_id", "filename"],
                batch_size=_MILVUS_QUERY_MAX_ROWS,
            )
            try:
                # Stream rows lazily
                for res in chain.from_iterable(iter(iterator.next, [])):
                    doc_id = res.get("document_id") or res.get("entity", {}).get(
                        "document_id"
                    )
                    if doc_id and doc_id not in id_to_filename:
                        fname = res.get("filename") or res.get("entity", {}).get(
                            "filename", "Unknown"
                        )
                        id_to_filename[doc_id] = fname
                        if limit is not None and len(id_to_filename) >= limit:
                            break
            finally:
                iterator.close()

        except Exception as e:
            logger.error(f"Error listing files: {e}")
            raise e

        return [
            {"id": doc_id, "filename": id_to_filename[doc_id]}
            for doc_id in sorted(id_to_filename)
        ]
