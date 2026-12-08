"""`uint8_resize` resizes with torchvision's uint8 kernel: within one level of the float resize."""
import os

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from molmo3_vllm.document import load_processor  # noqa: E402

MODEL = os.environ.get("MOLMO3_TEST_MODEL", "allenai/Molmo3-4B")


def _image():
    from PIL import Image
    return Image.fromarray(np.random.default_rng(0).integers(0, 256, (300, 500, 3), dtype=np.uint8))


def _inputs(processor):
    return processor(text=processor.image_token, images=[_image()], return_tensors="pt")


def test_uint8_resize_is_within_one_level():
    a = _inputs(load_processor(MODEL))
    b = _inputs(load_processor(MODEL, uint8_resize=True))
    # One level of a uint8 value, after rescaling to [0, 1] and normalizing with std 0.5
    torch.testing.assert_close(b["pixel_values"], a["pixel_values"], atol=2 / 255 + 1e-6, rtol=0)
    assert not torch.equal(a["pixel_values"], b["pixel_values"])
    for key in a:
        if key != "pixel_values":
            assert torch.equal(a[key], b[key]), key


def test_other_processors_resize_as_before():
    from transformers import AutoProcessor

    before = _inputs(AutoProcessor.from_pretrained(MODEL))
    load_processor(MODEL, uint8_resize=True)   # patches transformers if it needs to
    after = _inputs(AutoProcessor.from_pretrained(MODEL))
    for key in before:
        assert torch.equal(before[key], after[key]), key
