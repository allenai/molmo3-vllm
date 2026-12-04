"""A completion and its payload decode, through molmo3-hf, back to the pixels a point was put at."""
import json
import sys
import types
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

# grounding.py -> state.py imports vllm.config only for a type; stub it where vLLM is absent.
if "vllm" not in sys.modules:
    try:
        import vllm.config  # noqa: F401
    except ImportError:
        vllm = types.ModuleType("vllm")
        vllm.config = types.ModuleType("vllm.config")
        vllm.config.VllmConfig = object
        sys.modules.update({"vllm": vllm, "vllm.config": vllm.config})

from molmo3_vllm.hf import Molmo3Processor  # noqa: E402
from molmo3_vllm.hf.processing_molmo3 import (  # noqa: E402
    GRID, N_PATCHES, VIDEO_POOLING, image_layout, pool_windows)

from molmo3_vllm.crop_layout import build_crop_metadata  # noqa: E402
from molmo3_vllm.grounding import (  # noqa: E402
    build_video_crop_metadata, decode_request, pack_crop_metadata)

SPECIALS = ("<|POINT_PATCH|>", "<|POINT_SUBPATCH|>", "<|POINT_LOC|>", "<|SEG_MASK|>")


class PieceTokenizer:
    """Each id is one piece of a text: a grounding token or the text between two of them."""
    eos_token_id = -1

    def __init__(self, text):
        import re
        self.pieces = [p for p in re.split("(" + "|".join(map(re.escape, SPECIALS)) + ")", text) if p]

    def ids(self):
        return list(range(len(self.pieces)))

    def decode(self, ids, skip_special_tokens=False):
        return "".join(self.pieces[i] for i in ids)


def completion(text, triples, crops):
    """The engine's output for `text`: one id per piece, and the payload rows that go with it."""
    tokenizer = PieceTokenizer(text)
    payload = {f"crop_{k}": v for k, v in pack_crop_metadata(crops).items()}
    if triples:
        payload["point_triples"] = torch.tensor(triples, dtype=torch.int32)
    return SimpleNamespace(token_ids=tokenizer.ids(), multimodal_output=payload), tokenizer


def answer_for(document, **media):
    """`document`'s points as an answer: standard tokens plus the triples the head would record."""
    rendered = Molmo3Processor(None).render_document(document, **media)
    return Molmo3Processor._parse_extended(rendered)


def image_crop(width, height, max_crops=8):
    layout = image_layout(height, width, max_crops)
    return build_crop_metadata(torch.tensor(layout["token_pooling"]), torch.tensor(layout["grid"]),
                               torch.tensor([width, height]), (2, 2), 14)


def test_an_image_point_decodes_back_to_its_pixel():
    text, triples = answer_for({"multi_modal": [{"type": "points", "label": "cat", "coordinates": [
        {"mm_ix": 0, "x": 100.0, "y": 200.0}]}]}, images=[(640, 480)])
    output, tokenizer = completion(text, triples, [image_crop(640, 480)])
    document = decode_request(output, tokenizer, max_crops=8)
    assert document["text"] == '<points id="1">cat</points>'
    (element,) = document["multi_modal"]
    assert element["type"] == "points" and element["label"] == "cat"
    (c,) = element["coordinates"]
    assert c["mm_ix"] == 0 and abs(c["x"] - 100) < 5 and abs(c["y"] - 200) < 5
    assert c["x_norm"] == pytest.approx(c["x"] / 640)
    assert element["text"].startswith('<points coords="<|PATCH_')


def test_points_on_a_second_image_decode_onto_it():
    text, triples = answer_for({"multi_modal": [{"type": "points", "coordinates": [
        {"mm_ix": 1, "x": 50.0, "y": 60.0}]}]}, images=[(640, 480), (300, 900)])
    output, tokenizer = completion(text, triples, [image_crop(640, 480), image_crop(300, 900)])
    (c,) = decode_request(output, tokenizer, max_crops=8)["multi_modal"][0]["coordinates"]
    assert c["mm_ix"] == 1 and abs(c["x"] - 50) < 5 and abs(c["y"] - 60) < 5


def test_a_video_point_decodes_with_its_frame_time():
    times = [0.0, 0.5, 1.0]
    text, triples = answer_for({"multi_modal": [{"type": "points", "label": "rabbit", "coordinates": [
        {"mm_ix": 0, "time": 0.5, "x": 320.0, "y": 100.0}]}]},
        videos=[{"size": (640, 480), "timestamps": times}])
    pooling = pool_windows(np.arange(N_PATCHES).reshape(GRID, GRID), VIDEO_POOLING)
    pooling = np.concatenate([pooling + i * N_PATCHES for i in range(len(times))])
    crop = build_video_crop_metadata(torch.tensor(pooling), (len(times), GRID, GRID),
                                     torch.tensor([640, 480]), torch.tensor(times), 14)
    output, tokenizer = completion(text, triples, [crop])
    (element,) = decode_request(output, tokenizer, max_crops=8)["multi_modal"]
    assert element["type"] == "video_points" and element["label"] == "rabbit"
    (c,) = element["coordinates"]
    assert c["time"] == 0.5 and abs(c["x"] - 320) < 12 and abs(c["y"] - 100) < 12


def test_another_max_crops_is_refused_rather_than_misplaced():
    text, triples = answer_for({"multi_modal": [{"type": "points", "coordinates": [
        {"mm_ix": 0, "x": 100.0, "y": 200.0}]}]}, images=[(1280, 960)])
    output, tokenizer = completion(text, triples, [image_crop(1280, 960, max_crops=24)])
    with pytest.raises(ValueError, match="max_crops"):
        decode_request(output, tokenizer, max_crops=8)


def test_a_cut_off_tag_is_dropped_when_truncated():
    text, triples = answer_for({"multi_modal": [{"type": "points", "label": "cat", "coordinates": [
        {"mm_ix": 0, "x": 100.0, "y": 200.0}]}]}, images=[(640, 480)])
    cut = "Here: " + text[:text.index("1")]
    output, tokenizer = completion(cut, triples, [image_crop(640, 480)])
    document = decode_request(output, tokenizer, max_crops=8, truncated=True)
    assert document == {"text": "Here: ", "multi_modal": [], "type": "text"}


def test_no_image_is_plain_text():
    output = SimpleNamespace(token_ids=[0], multimodal_output=None)
    tokenizer = PieceTokenizer("Hello.")
    assert decode_request(output, tokenizer, max_crops=8) == {
        "text": "Hello.", "multi_modal": [], "type": "text"}


@pytest.mark.parametrize("tag,kind", [
    ('<points coords="<|POINT_PATCH|>">dogs</points>', "points"),
    ('<seg coords="<|POINT_PATCH|>">dogs</seg>', "segmentation"),
    ('<box3d coords="<|CENTER_PATCH|>">dogs</box3d>', "bounding_boxes_3d"),
])
def test_a_found_none_answer_can_be_sent_back(tag, kind):
    """A tag holding only the end-of-points token decodes to an empty element, so the next turn can
    echo the document; left as raw text, its standard token made every later turn a 400."""
    from molmo3_vllm.serving import rewrite_echoed_groundings, validate_extended_text

    output, tokenizer = completion(f"None here: {tag}", [], [image_crop(640, 480)])
    output.multimodal_output["no_point"] = torch.tensor([0.9])
    document = decode_request(output, tokenizer, max_crops=8)
    (element,) = document["multi_modal"]
    assert element["type"] == kind and element["label"] == "dogs"
    assert element["confidence"] == pytest.approx(0.1)

    messages = [{"role": "assistant", "content": json.dumps(document)}]
    assert rewrite_echoed_groundings(messages) == 1
    assert "_32768|>" in messages[0]["content"]
    assert validate_extended_text(messages[0]["content"]) is None
