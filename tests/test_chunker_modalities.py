from types import SimpleNamespace
from typing import cast

import pytest
from chonkie import BaseChunker

from mmore.process.post_processor.chunker.multimodal import MultimodalChunker
from mmore.type import MultimodalRawInput, MultimodalSample


@pytest.mark.parametrize("count", [1, 2])
def test_chunker_keeps_all_images_in_order(count):
    text = " ".join(["<attachment>"] * count)
    images = [MultimodalRawInput("image", str(i)) for i in range(count)]
    sample = MultimodalSample(text=text, modalities=images)
    text_chunks = [
        SimpleNamespace(text="<attachment>", start_index=match, end_index=match + 12)
        for match in (i for i in range(len(text)) if text.startswith("<attachment>", i))
    ]
    chunker = MultimodalChunker(
        text_chunker=cast(BaseChunker, SimpleNamespace(chunk=lambda _: text_chunks)),
        table_handling="none",
    )

    chunks = chunker.chunk(sample)

    assert [chunk.modalities for chunk in chunks] == [[image] for image in images]
