import logging

import pytest

from mmore.process.crawler import DispatcherReadyResult
from mmore.process.dispatcher import Dispatcher, DispatcherConfig
from mmore.process.processors.base import AutoProcessor, ProcessorRegistry
from mmore.process.processors.url_processor import URLProcessor
from mmore.type import FileDescriptor, URLDescriptor

# ---------------------------------------------------------------------------
# Definition of dummy processors: ProcessorA, ProcessorB, IncompatibleProcessor
# ---------------------------------------------------------------------------


class ProcessorA:
    @classmethod
    def accepts(cls, file):
        return file.file_extension == ".dummy"


class ProcessorB:
    @classmethod
    def accepts(cls, file):
        return file.file_extension == ".dummy"


class IncompatibleProcessor:
    @classmethod
    def accepts(cls, file):
        return file.file_extension == ".other"


# ---------------------------------------------------------------------------
# Helper function used to instantiate dummy files without creating real files
# ---------------------------------------------------------------------------


def make_file_descriptor(file_name, file_extension):
    return FileDescriptor(
        file_path=file_name,
        file_name=file_name,
        file_size=0,
        created_at="",
        modified_at="",
        file_extension=file_extension,
    )


# ---------------------------------------------------------------------------
# Preferred processor selection when multiple processors accept the file
# ---------------------------------------------------------------------------


def test_preferred_processor_is_selected(monkeypatch):
    dummy_file = make_file_descriptor("test.dummy", ".dummy")

    monkeypatch.setattr(
        ProcessorRegistry,
        "_registry",
        [ProcessorA, ProcessorB],
    )

    selected_processor = AutoProcessor.from_file(
        dummy_file,
        preferred_processor="ProcessorB",
    )

    assert selected_processor is ProcessorB


# ---------------------------------------------------------------------------
# Default selection when no preferred processor is configured
# ---------------------------------------------------------------------------


def test_first_compatible_processor_is_selected_without_preference(monkeypatch):
    dummy_file = make_file_descriptor("test.dummy", ".dummy")

    monkeypatch.setattr(
        ProcessorRegistry,
        "_registry",
        [ProcessorA, ProcessorB],
    )

    selected_processor = AutoProcessor.from_file(dummy_file)

    assert selected_processor is ProcessorA


# ---------------------------------------------------------------------------
# No processor selection when none of the registered processors accept the file
# ---------------------------------------------------------------------------


def test_no_processor_is_selected_when_none_accepts(monkeypatch, caplog):
    unsupported_file = make_file_descriptor("test.unsupported", ".unsupported")

    monkeypatch.setattr(
        ProcessorRegistry,
        "_registry",
        [ProcessorA, ProcessorB],
    )

    with caplog.at_level(logging.WARNING):
        selected_processor = AutoProcessor.from_file(unsupported_file)

    assert selected_processor is None
    assert "No registered processor found" in caplog.text


# ---------------------------------------------------------------------------
# No fallback when the preferred processor does not accept the file
# ---------------------------------------------------------------------------


def test_incompatible_preferred_processor_does_not_fallback(monkeypatch):
    dummy_file = make_file_descriptor("test.dummy", ".dummy")

    monkeypatch.setattr(
        ProcessorRegistry,
        "_registry",
        [ProcessorA, IncompatibleProcessor],
    )

    selected_processor = AutoProcessor.from_file(
        dummy_file,
        preferred_processor="IncompatibleProcessor",
    )

    assert selected_processor is None


# ---------------------------------------------------------------------------
# Dispatcher selection with multiple files, including an unsupported file
# ---------------------------------------------------------------------------


def test_dispatcher_buckets_multiple_files_and_ignores_unsupported(
    monkeypatch, tmp_path
):
    first_dummy_file = make_file_descriptor("first.dummy", ".dummy")
    unsupported_file = make_file_descriptor("test.unsupported", ".unsupported")
    second_dummy_file = make_file_descriptor("second.dummy", ".dummy")

    monkeypatch.setattr(
        ProcessorRegistry,
        "_registry",
        [ProcessorA, ProcessorB, URLProcessor],
    )

    result = DispatcherReadyResult(
        urls=[],
        file_paths={"local": [first_dummy_file, unsupported_file, second_dummy_file]},
    )
    config = DispatcherConfig(
        output_path=str(tmp_path),
        processor_selection={".dummy": "ProcessorB"},
    )
    dispatcher = Dispatcher(result=result, config=config)

    dispatcher._bucket_files()

    assert dispatcher.intermediate_map[ProcessorA] == []
    assert dispatcher.intermediate_map[ProcessorB] == [
        first_dummy_file,
        second_dummy_file,
    ]
    assert all(
        unsupported_file not in files for files in dispatcher.intermediate_map.values()
    )


# ---------------------------------------------------------------------------
# The pymupdf4llm backend is the default; Marker is opt-in.
# ---------------------------------------------------------------------------


def test_pdf_default_processor_is_pymupdf4llm():
    from mmore.process.processors.pdf_pymupdf4llm_processor import (
        PDFPyMuPDF4LLMProcessor,
    )

    pdf_file = make_file_descriptor("test.pdf", ".pdf")

    assert AutoProcessor.from_file(pdf_file) is PDFPyMuPDF4LLMProcessor


def test_marker_processor_is_opt_in():
    from mmore.process.processors.pdf_processor import PDFProcessor

    pdf_file = make_file_descriptor("test.pdf", ".pdf")

    selected = AutoProcessor.from_file(pdf_file, preferred_processor="PDFProcessor")

    assert selected is PDFProcessor


def test_opt_in_processor_is_skipped_whatever_the_registry_order(monkeypatch):
    from mmore.process.processors.pdf_processor import PDFProcessor
    from mmore.process.processors.pdf_pymupdf4llm_processor import (
        PDFPyMuPDF4LLMProcessor,
    )

    # Marker registered first: the default must still be pymupdf4llm.
    monkeypatch.setattr(
        ProcessorRegistry,
        "_registry",
        [PDFProcessor, PDFPyMuPDF4LLMProcessor],
    )
    pdf_file = make_file_descriptor("test.pdf", ".pdf")

    assert AutoProcessor.from_file(pdf_file) is PDFPyMuPDF4LLMProcessor
    assert (
        AutoProcessor.from_file(pdf_file, preferred_processor="PDFProcessor")
        is PDFProcessor
    )


def test_enabled_marker_is_selected_when_default_is_disabled(monkeypatch, tmp_path):
    from mmore.process.processors.pdf_processor import PDFProcessor
    from mmore.process.processors.pdf_pymupdf4llm_processor import (
        PDFPyMuPDF4LLMProcessor,
    )

    monkeypatch.setattr(
        ProcessorRegistry,
        "_registry",
        [PDFProcessor, PDFPyMuPDF4LLMProcessor, URLProcessor],
    )
    pdf_file = make_file_descriptor("test.pdf", ".pdf")
    result = DispatcherReadyResult(urls=[], file_paths={"local": [pdf_file]})
    dispatcher = Dispatcher(
        result,
        DispatcherConfig(
            output_path=str(tmp_path), enabled_processors=["PDFProcessor"]
        ),
    )

    dispatcher._bucket_files()

    assert dispatcher.intermediate_map[PDFProcessor] == [pdf_file]
    assert dispatcher.intermediate_map[PDFPyMuPDF4LLMProcessor] == []


@pytest.mark.parametrize(("enabled", "expected"), [([], 0), (["URLProcessor"], 1)])
def test_enabled_processors_filter_urls(monkeypatch, tmp_path, enabled, expected):
    monkeypatch.setattr(ProcessorRegistry, "_registry", [URLProcessor])
    result = DispatcherReadyResult(
        urls=[URLDescriptor(url="https://example.com/page")], file_paths={}
    )
    config = DispatcherConfig(output_path=str(tmp_path), enabled_processors=enabled)
    dispatcher = Dispatcher(result, DispatcherConfig.from_dict(config.to_dict()))

    dispatcher._bucket_files()

    assert len(dispatcher.intermediate_map[URLProcessor]) == expected


@pytest.mark.parametrize("pdf_processor", ["PDFPyMuPDF4LLMProcessor", "PDFProcessor"])
def test_api_processing_respects_pdf_processor(monkeypatch, tmp_path, pdf_processor):
    from mmore.process.crawler import Crawler
    from mmore.process.dispatcher import Dispatcher
    from mmore.process.post_processor.pipeline import PPPipeline
    from mmore.utils import process_files_default

    monkeypatch.setattr(Crawler, "crawl", lambda self: None)
    monkeypatch.setattr(Dispatcher, "__call__", lambda self: iter([]))
    monkeypatch.setattr(PPPipeline, "from_config", lambda config: lambda docs: docs)
    configs = []
    monkeypatch.setattr(
        Dispatcher, "__init__", lambda self, result, config: configs.append(config)
    )

    process_files_default(str(tmp_path), "test", pdf_processor=pdf_processor)

    assert configs[0].processor_selection == {".pdf": pdf_processor}
    # fast mode is global, so the PDF choice must not turn it on for other files
    assert configs[0].use_fast_processors is False
