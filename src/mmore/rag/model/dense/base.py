from dataclasses import dataclass
from typing import Literal, Optional

from langchain_aws import BedrockEmbeddings
from langchain_cohere import CohereEmbeddings
from langchain_community.embeddings import FakeEmbeddings
from langchain_core.embeddings import Embeddings
from langchain_huggingface.embeddings import HuggingFaceEmbeddings
from langchain_mistralai import MistralAIEmbeddings
from langchain_openai import OpenAIEmbeddings

from ....ux import loading_model
from .multimodal import MultimodalEmbeddings

_OPENAI_MODELS = [
    "text-embedding-3-small",
    "text-embedding-3-large",
    "text-embedding-ada-002",
]

_GOOGLE_MODELS = ["textembedding-gecko@001"]

_COHERE_MODELS = [
    "embed-english-light-v2.0",
    "embed-english-v2.0",
    "embed-multilingual-v2.0",
]

_MISTRAL_MODELS = ["mistral-textembedding-7B-v1", "mistral-textembedding-13B-v1"]

_AWS_MODELS = ["amazon-titan-embedding-xlarge", "amazon-titan-embedding-light"]


# HF is handled in from_config (it takes a device), the rest are remote APIs.
loaders = {
    "OPENAI": OpenAIEmbeddings,
    # 'GOOGLE': VertexAIEmbeddings,
    "COHERE": CohereEmbeddings,
    "MISTRAL": MistralAIEmbeddings,
    "AWS": BedrockEmbeddings,
    "FAKE": lambda **kwargs: FakeEmbeddings(
        size=2048
    ),  # For testing purposes, don't use in production
}


@dataclass
class DenseModelConfig:
    model_name: str
    is_multimodal: bool = False
    # Task description put before each query (not the documents), for models
    # trained with one, e.g. Qwen3-Embedding: "Instruct: {query_instruction}\nQuery:{query}".
    # Stored in the index, so the retriever embeds queries the same way.
    # Hugging Face text models only.
    query_instruction: Optional[str] = None
    # Weights' dtype, e.g. "bfloat16" for multi-billion-parameter models (half
    # the memory of the float32 default; a 4B model in float32 can run out of
    # GPU memory on batches of long chunks). Stored in the index too.
    # Hugging Face text models only.
    dtype: Optional[Literal["float32", "float16", "bfloat16"]] = None

    @property
    def organization(self) -> str:
        if self.model_name in _OPENAI_MODELS:
            return "OPENAI"
        elif self.model_name in _GOOGLE_MODELS:
            return "GOOGLE"
        elif self.model_name in _COHERE_MODELS:
            return "COHERE"
        elif self.model_name in _MISTRAL_MODELS:
            return "MISTRAL"
        elif self.model_name in _AWS_MODELS:
            return "AWS"
        elif self.model_name == "debug":
            return "FAKE"  # For testing purposes
        else:
            return "HF"


class DenseModel(Embeddings):
    @classmethod
    def from_config(
        cls, config: DenseModelConfig, device: str | None = None
    ) -> Embeddings:
        for option in ("query_instruction", "dtype"):
            if getattr(config, option) and (
                config.organization != "HF" or config.is_multimodal
            ):
                raise ValueError(
                    f"{option} is only supported for Hugging Face text models"
                )
        if config.organization != "HF":
            return loaders[config.organization](model=config.model_name)
        with loading_model(f"the embedding model ({config.model_name})"):
            if config.is_multimodal:
                return MultimodalEmbeddings(model_name=config.model_name)
            model_kwargs: dict = {"trust_remote_code": True}
            if device:
                model_kwargs["device"] = str(device)
            if config.dtype:
                import torch

                # passed on to transformers' from_pretrained
                model_kwargs["model_kwargs"] = {
                    "torch_dtype": getattr(torch, config.dtype)
                }
            query_encode_kwargs: dict = {}
            if config.query_instruction:
                # sentence-transformers prepends the prompt to each query
                query_encode_kwargs["prompt"] = (
                    f"Instruct: {config.query_instruction}\nQuery:"
                )
            return HuggingFaceEmbeddings(
                model_name=config.model_name,
                model_kwargs=model_kwargs,
                query_encode_kwargs=query_encode_kwargs,
            )
