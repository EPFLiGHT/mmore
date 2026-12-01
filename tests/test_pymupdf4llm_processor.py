import base64
import io
from contextlib import nullcontext
from typing import cast

import numpy as np
import pymupdf
import pytest
from PIL import Image

from mmore.process.post_processor.chunker.multimodal import MultimodalChunker
from mmore.process.post_processor.chunker.utils import (
    ChunkMetadata,
    MultimodalChunkerConfig,
)
from mmore.process.processors.base import ProcessorConfig
from mmore.process.processors.pdf_pymupdf4llm_processor import PDFPyMuPDF4LLMProcessor


@pytest.mark.parametrize("fast_mode", [False, True])
def test_pdf_backend_uses_pymupdf4llm_in_both_modes(fast_mode, tmp_path):
    class InlinePool:
        def imap(self, func, files):
            return map(func, files)

    pdf_path = tmp_path / "test.pdf"
    with pymupdf.open() as pdf:
        pdf.new_page().insert_text((50, 50), "contact@example.org")
        pdf.save(str(pdf_path))

    processor = PDFPyMuPDF4LLMProcessor(
        ProcessorConfig(custom_config={"output_path": str(tmp_path)})
    )
    processor.set_shared_pool(InlinePool())

    samples = processor.process_batch([str(pdf_path)], fast_mode=fast_mode)
    assert len(samples) == 1
    assert "contact@example.org" in samples[0].text


def test_pdf_preserves_email_addresses_and_links(monkeypatch):
    from mmore.process.processors import pdf_pymupdf4llm_processor as pdf_module

    text = "Contact contact@example.org or [email](mailto:contact@example.org)."
    monkeypatch.setattr(pdf_module.pymupdf, "Document", lambda _: nullcontext())
    monkeypatch.setattr(
        pdf_module.pymupdf4llm, "to_markdown", lambda *args, **kwargs: [{"text": text}]
    )
    monkeypatch.setattr(
        PDFPyMuPDF4LLMProcessor,
        "create_sample",
        lambda self, texts, images, metadata: texts[0],
    )

    assert PDFPyMuPDF4LLMProcessor().process_fast("test.pdf") == text


def test_pdf_strips_picture_text_markup(monkeypatch):
    from mmore.process.processors import pdf_pymupdf4llm_processor as pdf_module

    text = (
        "Intro <br>\n\n<!-- Start of picture text -->\nAxis<br>Legend<br>"
        "<!-- End of picture text -->\n\nOutro <br>"
    )
    monkeypatch.setattr(pdf_module.pymupdf, "Document", lambda _: nullcontext())
    monkeypatch.setattr(
        pdf_module.pymupdf4llm, "to_markdown", lambda *args, **kwargs: [{"text": text}]
    )
    monkeypatch.setattr(
        PDFPyMuPDF4LLMProcessor,
        "create_sample",
        lambda self, texts, images, metadata: texts[0],
    )

    assert (
        PDFPyMuPDF4LLMProcessor().process_fast("test.pdf")
        == "Intro <br>\n\nAxis\nLegend\n\nOutro <br>"
    )


def test_pdf_extracts_pages_images_and_paragraph_offsets(monkeypatch, tmp_path):
    from mmore.process.processors import pdf_pymupdf4llm_processor as pdf_module

    def image_link(color):
        data = io.BytesIO()
        Image.new("RGB", (2, 2), color).save(data, format="PNG")
        return (
            f"![](data:image/png;base64,{base64.b64encode(data.getvalue()).decode()})"
        )

    red, blue = image_link("red"), image_link("blue")
    pages = [
        {"text": f"# First\n\n- parent\n  - child\n\n{red}\n\n{blue}"},
        {"text": f"# Second\n\n{red}\n\nLast paragraph"},
    ]
    monkeypatch.setattr(pdf_module.pymupdf4llm, "to_markdown", lambda *a, **kw: pages)
    monkeypatch.setattr(
        pdf_module, "clean_image", lambda image: image.getpixel((0, 0)) != (0, 0, 255)
    )

    pdf_path = tmp_path / "test.pdf"
    with pymupdf.open() as pdf:
        pdf.new_page()
        pdf.new_page()
        pdf.save(str(pdf_path))

    processor = PDFPyMuPDF4LLMProcessor(
        ProcessorConfig(
            extract_images=True, custom_config={"output_path": str(tmp_path)}
        )
    )
    sample = processor.process_fast(str(pdf_path))
    expected = (
        "# First\n\n- parent\n  - child\n\n<attachment>\n\n"
        "# Second\n\n<attachment>\n\nLast paragraph"
    )
    assert sample.text == expected
    assert [
        Image.open(modality.value).getpixel((0, 0)) for modality in sample.modalities
    ] == [
        (255, 0, 0),
        (255, 0, 0),
    ]
    assert sample.metadata.paragraph_starts == [
        (expected.index("# First"), 0, 0),
        (expected.index("- parent"), 0, 1),
        (expected.index("<attachment>"), 0, 2),
        (expected.index("# Second"), 1, 0),
        (expected.rindex("<attachment>"), 1, 1),
        (expected.index("Last paragraph"), 1, 2),
        (len(expected), -1, -1),
    ]


def test_real_pdf_images_survive_chunking(tmp_path):
    data = io.BytesIO()
    pixels = np.random.default_rng(1).integers(0, 256, (600, 600, 3), dtype=np.uint8)
    Image.fromarray(pixels).save(data, format="PNG")
    pdf_path = tmp_path / "two-pages.pdf"
    with pymupdf.open() as pdf:
        for page_num in range(2):
            page = pdf.new_page()
            page.insert_text((50, 50), f"Page {page_num + 1} contact@example.org")
            page.insert_image(pymupdf.Rect(50, 100, 350, 400), stream=data.getvalue())
        pdf.save(str(pdf_path))

    processor = PDFPyMuPDF4LLMProcessor(
        ProcessorConfig(
            extract_images=True, custom_config={"output_path": str(tmp_path)}
        )
    )
    sample = processor.process_fast(str(pdf_path))
    chunks = MultimodalChunker.from_config(MultimodalChunkerConfig()).chunk(sample)

    assert sample.text.count("contact@example.org") == 2
    assert sample.text.count("<attachment>") == 2
    assert len(sample.modalities) == 2
    assert sum(len(chunk.modalities) for chunk in chunks) == 2
    assert {
        tuple(pos)
        for chunk in chunks
        for pos in cast(ChunkMetadata, chunk.metadata).paragraph_positions
    } >= {
        (0, 0),
        (1, 0),
    }


def test_clean_text_preserves_markdown_whitespace_and_joiners():
    from mmore.process.utils import clean_text

    text = 'می‌روم 👩‍🔬\n\n```python\nprint("a  b")\n```\nline  \nnext'
    assert clean_text(text, keep_two_line_breaks=True) == text
    assert clean_text("A\n  \nB\n\t\n\nC", keep_two_line_breaks=True) == "A\n\nB\n\nC"


def test_clean_text_preserves_blank_lines_in_fenced_code():
    from mmore.process.utils import clean_text

    text = '```python\nmessage = """first\n\n \nlast"""\n```\n\n~~~\n\n\n~~~'
    assert clean_text(text, keep_two_line_breaks=True) == text
    assert (
        clean_text("```\nvalue\n\n\n", keep_two_line_breaks=True) == "```\nvalue\n\n\n"
    )
