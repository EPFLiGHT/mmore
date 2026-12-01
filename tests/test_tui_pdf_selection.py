import pytest

pytest.importorskip("questionary")

from mmore.tui import config_builder


@pytest.mark.parametrize(
    ("selected", "expected"),
    [
        (["PDFProcessor"], {".pdf": "PDFProcessor"}),
        (["PDFPyMuPDF4LLMProcessor"], None),
        (["PDFProcessor", "PDFPyMuPDF4LLMProcessor"], None),
        (["DOCXProcessor"], None),
        ([], None),
    ],
)
def test_pdf_processor_choice(monkeypatch, tmp_path, selected, expected):
    monkeypatch.setattr(config_builder, "prompt", lambda *args: str(tmp_path))
    monkeypatch.setattr(config_builder, "confirm", lambda *args, **kwargs: False)
    monkeypatch.setattr(
        config_builder.questionary, "checkbox", lambda *args, **kwargs: None
    )
    monkeypatch.setattr(config_builder, "ask", lambda _: selected)
    saved = {}
    monkeypatch.setattr(
        config_builder, "_save", lambda name, data: saved.update(data) or "config.yaml"
    )

    config_builder.build_process_config_wizard()

    assert saved["dispatcher_config"].get("processor_selection") == expected
    assert saved["dispatcher_config"]["enabled_processors"] == selected
