import json

import yaml

from mmore.run_process import process
from mmore.type import DocumentMetadata, MultimodalSample


def test_selected_processor_only_processes_matching_files(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    (data / "doc.pdf").write_text("not a PDF")
    (data / "doc.txt").write_text("selected text")
    output = tmp_path / "output"
    config = tmp_path / "config.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "data_path": str(data),
                "google_drive_ids": [],
                "dispatcher_config": {
                    "output_path": str(output),
                    "enabled_processors": ["TextProcessor"],
                    "fail_on_error": True,
                },
            }
        )
    )

    process(str(config))

    results = [
        json.loads(line)
        for line in (output / "merged" / "merged_results.jsonl")
        .read_text()
        .splitlines()
    ]
    assert [sample["text"] for sample in results] == ["selected text"]


def test_selected_processors_exclude_previous_results(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    pdf = data / "doc.pdf"
    text = data / "doc.txt"
    pdf.write_text("pdf")
    text.write_text("text")
    previous = tmp_path / "previous.jsonl"
    MultimodalSample.to_jsonl(
        str(previous),
        [
            MultimodalSample(
                text=path.name,
                modalities=[],
                metadata=DocumentMetadata(
                    file_path=str(path),
                    processed_at="2099-01-01T00:00:00",
                    processor_type=processor,
                ),
            )
            for path, processor in [
                (pdf, "PDFPyMuPDF4LLMProcessor"),
                (text, "TextProcessor"),
            ]
        ],
    )
    output = tmp_path / "output"
    config = tmp_path / "config.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "data_path": str(data),
                "google_drive_ids": [],
                "previous_results": str(previous),
                "dispatcher_config": {
                    "output_path": str(output),
                    "enabled_processors": ["TextProcessor"],
                },
            }
        )
    )

    process(str(config))

    results = [
        json.loads(line)
        for line in (output / "merged" / "merged_results.jsonl")
        .read_text()
        .splitlines()
    ]
    assert [sample["text"] for sample in results] == ["doc.txt"]


def test_empty_selection_clears_stale_merged_output(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    (data / "doc.pdf").write_text("pdf")
    merged = tmp_path / "output" / "merged" / "merged_results.jsonl"
    merged.parent.mkdir(parents=True)
    merged.write_text("stale")
    config = tmp_path / "config.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "data_path": str(data),
                "google_drive_ids": [],
                "dispatcher_config": {
                    "output_path": str(merged.parent.parent),
                    "enabled_processors": [],
                },
            }
        )
    )

    process(str(config))

    assert merged.read_text() == ""


def test_processor_change_does_not_reuse_old_result(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    text = data / "doc.txt"
    text.write_text("new processor output")
    previous = tmp_path / "previous.jsonl"
    MultimodalSample.to_jsonl(
        str(previous),
        [
            MultimodalSample(
                text="old output",
                modalities=[],
                metadata=DocumentMetadata(
                    file_path=str(text),
                    processed_at="2099-01-01T00:00:00",
                    processor_type="OtherProcessor",
                ),
            )
        ],
    )
    output = tmp_path / "output"
    config = tmp_path / "config.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "data_path": str(data),
                "google_drive_ids": [],
                "previous_results": str(previous),
                "dispatcher_config": {
                    "output_path": str(output),
                    "enabled_processors": ["TextProcessor"],
                },
            }
        )
    )

    process(str(config))

    result = json.loads((output / "merged" / "merged_results.jsonl").read_text())
    assert result["text"] == "new processor output"
