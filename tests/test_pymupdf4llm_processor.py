import base64
import io

import pymupdf
from PIL import Image

from mmore.process.processors.base import ProcessorConfig
from mmore.process.processors.pdf_pymupdf4llm_processor import PDFPyMuPDF4LLMProcessor


def test_pdf_preserves_email_addresses_and_links(monkeypatch):
    from mmore.process.processors import pdf_pymupdf4llm_processor as pdf_module

    text = "Contact contact@example.org or [email](mailto:contact@example.org)."
    monkeypatch.setattr(pdf_module.pymupdf, "Document", lambda _: None)
    monkeypatch.setattr(
        pdf_module.pymupdf4llm, "to_markdown", lambda *args, **kwargs: [{"text": text}]
    )
    monkeypatch.setattr(
        PDFPyMuPDF4LLMProcessor,
        "create_sample",
        lambda self, texts, images, metadata: texts[0],
    )

    assert PDFPyMuPDF4LLMProcessor().process_fast("test.pdf") == text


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
