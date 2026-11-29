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
