"""An image given as an array or tensor, channels-first or channels-last, must be laid out the same
as the PIL image it came from: the prompt's placeholder, the processed tokens and the size points
are placed and decoded against all have to agree."""
import os
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("vllm")
torch = pytest.importorskip("torch")

from PIL import Image  # noqa: E402

from molmo3_vllm.processing import (  # noqa: E402
    Molmo3MultiModalProcessor, Molmo3ProcessingInfo, image_size, image_token_ids,
)

MODEL = os.environ.get("MOLMO3_TEST_MODEL", "allenai/Molmo3-4B")
H, W = 300, 500
CONFIG = SimpleNamespace(low_res_image_start_token_id=1, image_low_res_id=2, image_end_token_id=3,
                         image_start_token_id=4, image_patch_id=5, image_col_id=6)


def processor():
    info = object.__new__(Molmo3ProcessingInfo)
    info.ctx = SimpleNamespace(model_config=SimpleNamespace(model=MODEL))
    info.get_hf_config = lambda: CONFIG
    proc = object.__new__(Molmo3MultiModalProcessor)
    proc.info = info
    return proc


def _hwc():
    return np.random.default_rng(0).integers(0, 256, (H, W, 3), dtype=np.uint8)


@pytest.mark.parametrize("make", [
    lambda a: Image.fromarray(a),
    lambda a: a,                                              # HWC numpy
    lambda a: torch.from_numpy(a),                            # HWC tensor
    lambda a: torch.from_numpy(a).permute(2, 0, 1).contiguous(),   # CHW tensor
    lambda a: np.ascontiguousarray(a.transpose(2, 0, 1)),     # CHW numpy
], ids=["pil", "hwc-numpy", "hwc-tensor", "chw-tensor", "chw-numpy"])
def test_array_images_match_their_pil_layout(make):
    assert image_size(make(_hwc())) == (W, H)

    proc = processor()
    out = proc._process_images([make(_hwc())], 8, {})
    assert out["image_original_sizes"].tolist() == [[W, H]]
    # What `_get_prompt_updates` inserts for this image must be what the processor tokenized
    size = image_size(make(_hwc()))
    grid = proc.info.get_image_grid(size.width, size.height, 8)
    assert list(grid) == out["image_grids"][0].tolist()
    assert len(image_token_ids(grid, CONFIG)) == int(out["num_image_tokens"][0])
