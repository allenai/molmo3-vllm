"""Video crop metadata survives the payload and decodes to a time-stamped point, as native does."""
import sys
import types

import numpy as np
import torch

# grounding.py -> state.py imports vllm.config only for a type; stub it where vLLM is absent.
if "vllm" not in sys.modules:
    try:
        import vllm.config  # noqa: F401
    except ImportError:
        vllm = types.ModuleType("vllm")
        vllm.config = types.ModuleType("vllm.config")
        vllm.config.VllmConfig = object
        sys.modules.update({"vllm": vllm, "vllm.config": vllm.config})

from molmo3_vllm.grounding import (  # noqa: E402
    build_video_crop_metadata, crop_metadata_from_payload, pack_crop_metadata)


def _video_meta(base=0):
    # 3 frames of a 4x4 ViT grid pooled 2x2: 4 pooled rows per frame, indices offset by `base`.
    frames, h, w = 3, 4, 4
    idx = np.arange(frames * h * w).reshape(frames, h, w) + base
    pooling = np.concatenate([
        idx[t].reshape(2, 2, 2, 2).transpose(0, 2, 1, 3).reshape(4, 4) for t in range(frames)])
    return build_video_crop_metadata(
        torch.tensor(pooling), (frames, h, w), torch.tensor([640, 480]),
        torch.tensor([0.0, 0.5, 1.0]), patch_size=14)


def test_video_metadata_round_trips_the_payload():
    meta = _video_meta(base=100)
    out = crop_metadata_from_payload({f"crop_{k}": v for k, v in pack_crop_metadata([meta]).items()})
    assert len(out) == 1
    got = out[0]
    assert got["vit_patch_mapping"].shape == (3, 4, 4)
    assert got["vit_patch_mapping"].min() == 100  # carries the batch offset of token_pooling
    np.testing.assert_allclose(got["timestamps"], [0.0, 0.5, 1.0])
    assert got["image_size"] == (640, 480)




def test_image_metadata_still_round_trips():
    meta = dict(image_size=torch.tensor([10, 20], dtype=torch.int32),
                resized_size=torch.tensor([28, 28], dtype=torch.int32),
                vit_patch_mapping=torch.arange(4, dtype=torch.int32).reshape(2, 2),
                token_pooling=torch.tensor([[0, 1, 2, 3]], dtype=torch.int32))
    out = crop_metadata_from_payload({f"crop_{k}": v for k, v in pack_crop_metadata([meta]).items()})
    assert out[0]["vit_patch_mapping"].shape == (2, 2) and "timestamps" not in out[0]




def test_timestamps_come_back_as_clean_floats():
    meta = build_video_crop_metadata(
        torch.tensor([[0, 1, 2, 3]]), (1, 2, 2), torch.tensor([28, 28]),
        torch.tensor([0.3], dtype=torch.float32), patch_size=14)
    out = crop_metadata_from_payload({f"crop_{k}": v for k, v in pack_crop_metadata([meta]).items()})
    assert out[0]["timestamps"] == [0.3]
