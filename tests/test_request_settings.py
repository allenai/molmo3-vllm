"""A request's `mm_processor_kwargs` must reach every place that lays out its images.

The multimodal processor preprocesses with the request's `max_crops`; placing an input point and
decoding a `json_objects` answer both rebuild the same crop layout, so they have to use it too.
"""
import json
from types import SimpleNamespace

import pytest

pytest.importorskip("vllm")

from molmo3_vllm.grounding import media_from_crops  # noqa: E402
from molmo3_vllm.hf.processing_molmo3 import (  # noqa: E402
    Molmo3Processor, image_layout, media_metadata,
)
from molmo3_vllm.processing import (  # noqa: E402
    _processor_config, processor_settings, request_max_crops,
)

W, H = 1600, 1200


@pytest.fixture
def checkpoint(tmp_path):
    (tmp_path / "processor_config.json").write_text(json.dumps({"max_crops": 8}))
    _processor_config.cache_clear()
    yield str(tmp_path)
    _processor_config.cache_clear()


def test_request_max_crops(checkpoint):
    assert request_max_crops(checkpoint, SimpleNamespace(mm_processor_kwargs={"max_crops": 2})) == 2
    assert request_max_crops(checkpoint, SimpleNamespace(mm_processor_kwargs=None)) == 8
    assert request_max_crops(checkpoint, SimpleNamespace(mm_processor_kwargs={"max_fps": 1})) == 8
    assert request_max_crops(checkpoint, SimpleNamespace()) == 8
    assert request_max_crops(checkpoint, None) == 8


def test_input_point_lands_where_it_was_given(checkpoint):
    request = SimpleNamespace(mm_processor_kwargs={"max_crops": 2})
    # What `Molmo3MultiModalProcessor` preprocesses the image with
    served = processor_settings(checkpoint, request.mm_processor_kwargs)["max_crops"]
    processor = Molmo3Processor(None, max_crops=request_max_crops(checkpoint, request))
    _, grounding = processor.encode_document(
        {"type": "points", "coordinates": [{"mm_ix": 0, "x": 100, "y": 100}]}, images=[(W, H)])
    seen = processor._point_to_pixels(tuple(grounding.point_ids[0]),
                                      media_metadata([(W, H)], max_crops=served))
    assert seen["image"] == 0
    assert abs(seen["x"] - 100) < 20 and abs(seen["y"] - 100) < 20


def test_json_objects_decode_uses_request_layout(checkpoint):
    request = SimpleNamespace(mm_processor_kwargs={"max_crops": 2})
    crops = [dict(image_size=(W, H), token_pooling=image_layout(H, W, 2)["token_pooling"])]
    images, video = media_from_crops(crops, request_max_crops(checkpoint, request))
    assert images == [(W, H)] and video is None
    with pytest.raises(ValueError, match="processed with other settings"):
        media_from_crops(crops, processor_settings(checkpoint)["max_crops"])


def _model_config(checkpoint, **server_kwargs):
    """A model config as vLLM builds it for `--mm-processor-kwargs '<server_kwargs>'`."""
    from vllm.config.multimodal import MultiModalConfig
    return SimpleNamespace(model=checkpoint,
                           multimodal_config=MultiModalConfig(mm_processor_kwargs=server_kwargs))


def test_server_mm_processor_kwargs_reach_preprocessing(checkpoint):
    """`--mm-processor-kwargs` must change what the multimodal processor preprocesses with.

    vLLM merges them into the kwargs only inside `ctx.call_hf_processor`, which
    `Molmo3MultiModalProcessor._call_hf_processor` does not use.
    """
    from molmo3_vllm.processing import Molmo3ProcessingInfo

    info = object.__new__(Molmo3ProcessingInfo)
    info.ctx = SimpleNamespace(model_config=_model_config(checkpoint, max_crops=2, max_frames=16))
    assert info.get_settings() == {"max_crops": 2, "max_frames": 16, "max_fps": 2.0}
    # A request's own kwargs still win, and one it leaves unset keeps the deployment's
    assert info.get_settings(max_crops=4)["max_crops"] == 4
    assert info.get_settings(max_crops=None)["max_crops"] == 2


def test_server_mm_processor_kwargs_reach_grounding(checkpoint):
    """Placing and decoding points must use the deployment's `max_crops` too, or a
    `json_objects` answer is refused as "processed with other settings"."""
    model_config = _model_config(checkpoint, max_crops=2)
    assert request_max_crops(model_config, SimpleNamespace(mm_processor_kwargs=None)) == 2
    assert request_max_crops(model_config, SimpleNamespace(mm_processor_kwargs={"max_crops": 4})) == 4
    crops = [dict(image_size=(W, H), token_pooling=image_layout(H, W, 2)["token_pooling"])]
    images, _ = media_from_crops(crops, request_max_crops(model_config, SimpleNamespace()))
    assert images == [(W, H)]


def test_server_mm_processor_kwargs_reach_video_loader(checkpoint):
    from molmo3_vllm.model import VIDEO_LOADER_KEY, _video_loader_defaults

    defaults = _video_loader_defaults(_model_config(checkpoint, max_frames=16, max_fps=1.0))
    assert defaults[VIDEO_LOADER_KEY] == {"max_frames": 16, "max_fps": 1.0}
