"""A request's `mm_processor_kwargs` must reach every place that lays out its images.

The multimodal processor preprocesses with the request's `max_crops`; placing an input point and
decoding a `json_objects` answer both rebuild the same crop layout, so they have to use it too.
"""
import json
import os
import re
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("vllm")

from molmo3_vllm.document import (  # noqa: E402
    _image_inputs, image_layout, layout_from_crops, load_processor, render_document)
from molmo3_vllm.processing import (  # noqa: E402
    _processor_config, processor_settings, request_max_crops,
)

MODEL = os.environ.get("MOLMO3_TEST_MODEL", "allenai/Molmo3-4B")
W, H = 1600, 1200


@pytest.fixture
def checkpoint(tmp_path):
    """The checkpoint's processor and tokenizer files, with `max_crops` set to 6."""
    from huggingface_hub import snapshot_download
    source = Path(snapshot_download(MODEL, allow_patterns=["*.json", "*.jinja"]))
    for name in os.listdir(source):
        shutil.copy(source / name, tmp_path / name)
    path = tmp_path / "processor_config.json"
    config = json.loads(path.read_text())
    config["image_processor"]["max_crops"] = 6
    path.write_text(json.dumps(config))
    _processor_config.cache_clear()
    yield str(tmp_path)
    _processor_config.cache_clear()


def test_request_max_crops(checkpoint):
    assert request_max_crops(checkpoint, SimpleNamespace(mm_processor_kwargs={"max_crops": 2})) == 2
    assert request_max_crops(checkpoint, SimpleNamespace(mm_processor_kwargs=None)) == 6
    assert request_max_crops(checkpoint, SimpleNamespace(mm_processor_kwargs={"max_fps": 1})) == 6
    assert request_max_crops(checkpoint, SimpleNamespace()) == 6
    assert request_max_crops(checkpoint, None) == 6


@pytest.mark.parametrize("value,expected", [(True, True), ("true", True), ("0", False), (False, False),
                                            ("false", False)])
def test_uint8_resize_setting(checkpoint, value, expected):
    assert processor_settings(checkpoint)["uint8_resize"] is True
    assert processor_settings(checkpoint, {"uint8_resize": value})["uint8_resize"] is expected


def test_input_point_lands_where_it_was_given(checkpoint):
    request = SimpleNamespace(mm_processor_kwargs={"max_crops": 2})
    processor = load_processor(checkpoint)
    # What `Molmo3MultiModalProcessor` preprocesses the image with
    served = processor_settings(checkpoint, request.mm_processor_kwargs)["max_crops"]
    layout = image_layout(processor, [(W, H)], request_max_crops(checkpoint, request))
    rendered = render_document(processor, {"type": "points", "coordinates": [{"mm_ix": 0, "x": 100, "y": 100}]},
                               layout)
    point = re.search(r"<\|PATCH_(\d+)\|><\|SUBPATCH_(\d+)\|><\|LOC_(\d+)\|>", rendered)
    seen = processor._locate_point([int(v) for v in point.groups()],
                                   image_layout(processor, [(W, H)], served).visuals)
    assert seen["image"] == 0
    assert abs(seen["x"] - 100) < 20 and abs(seen["y"] - 100) < 20


def test_json_objects_decode_uses_request_layout(checkpoint):
    request = SimpleNamespace(mm_processor_kwargs={"max_crops": 2})
    processor = load_processor(checkpoint)
    crops = [dict(image_size=(W, H), token_pooling=_image_inputs(processor, W, H, 2)["image_token_pooling"])]
    layout = layout_from_crops(processor, crops, request_max_crops(checkpoint, request))
    assert layout.metadata == [dict(size=(W, H))]
    with pytest.raises(ValueError, match="processed with other settings"):
        layout_from_crops(processor, crops, processor_settings(checkpoint)["max_crops"])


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
    settings = info.get_settings()
    assert {k: settings[k] for k in ("max_crops", "max_frames", "max_fps")} == {
        "max_crops": 2, "max_frames": 16, "max_fps": 2.0}
    # A request's own kwargs still win, and one it leaves unset keeps the deployment's
    assert info.get_settings(max_crops=4)["max_crops"] == 4
    assert info.get_settings(max_crops=None)["max_crops"] == 2


def test_server_mm_processor_kwargs_reach_grounding(checkpoint):
    """Placing and decoding points must use the deployment's `max_crops` too, or a
    `json_objects` answer is refused as "processed with other settings"."""
    model_config = _model_config(checkpoint, max_crops=2)
    assert request_max_crops(model_config, SimpleNamespace(mm_processor_kwargs=None)) == 2
    assert request_max_crops(model_config, SimpleNamespace(mm_processor_kwargs={"max_crops": 4})) == 4
    processor = load_processor(checkpoint)
    crops = [dict(image_size=(W, H), token_pooling=_image_inputs(processor, W, H, 2)["image_token_pooling"])]
    layout = layout_from_crops(processor, crops, request_max_crops(model_config, SimpleNamespace()))
    assert layout.metadata == [dict(size=(W, H))]


def test_server_mm_processor_kwargs_reach_video_loader(checkpoint):
    from molmo3_vllm.model import VIDEO_LOADER_KEY, _video_loader_defaults

    defaults = _video_loader_defaults(_model_config(checkpoint, max_frames=16, max_fps=1.0))
    assert defaults[VIDEO_LOADER_KEY] == {"max_frames": 16, "max_fps": 1.0}
