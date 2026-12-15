"""A completion and its payload decode, through transformers' processor, back to the pixels a point
was put at."""
import json
import os
import re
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

from molmo3_vllm.crop_layout import build_crop_metadata  # noqa: E402
from molmo3_vllm.document import (  # noqa: E402
    _frame_inputs, _image_inputs, image_layout, layout_from_crops, layout_from_inputs, load_processor,
    render_document, video_layout)
from molmo3_vllm.grounding import (  # noqa: E402
    build_video_crop_metadata, decode_request, pack_crop_metadata)

MODEL = os.environ.get("MOLMO3_TEST_MODEL", "allenai/Molmo3-4B")
SPECIALS = ("<|POINT_PATCH|>", "<|POINT_SUBPATCH|>", "<|POINT_LOC|>", "<|SEG_MASK|>")
EXTENDED_POINT_RE = re.compile(r"<\|PATCH_(\d+)\|><\|SUBPATCH_(\d+)\|><\|LOC_(\d+)\|>")


@pytest.fixture(scope="module")
def processor():
    return load_processor(MODEL)


class PieceTokenizer:
    """Each id is one piece of a text: a grounding token or the text between two of them."""
    eos_token_id = -1
    name_or_path = MODEL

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


def answer_for(processor, document, layout):
    """`document`'s points as an answer: standard tokens plus the triples the head would record."""
    rendered = render_document(processor, document, layout)
    triples = [tuple(int(v) for v in m.groups()) for m in EXTENDED_POINT_RE.finditer(rendered)]
    text = EXTENDED_POINT_RE.sub("<|POINT_PATCH|><|POINT_SUBPATCH|><|POINT_LOC|>", rendered)
    return re.sub(r"<\|PATCH_\d+\|>", "<|POINT_PATCH|>", text), triples


def image_crop(processor, width, height, max_crops=8):
    inputs = _image_inputs(processor, width, height, max_crops)
    return build_crop_metadata(inputs["image_token_pooling"], inputs["image_grids"][0],
                               torch.tensor([width, height]), (2, 2), 14)


def test_an_image_point_decodes_back_to_its_pixel(processor):
    text, triples = answer_for(processor, {"multi_modal": [{"type": "points", "label": "cat", "coordinates": [
        {"mm_ix": 0, "x": 100.0, "y": 200.0}]}]}, image_layout(processor, [(640, 480)], 8))
    output, tokenizer = completion(text, triples, [image_crop(processor, 640, 480)])
    document = decode_request(output, tokenizer)
    assert document["text"] == '<points id="1">cat</points>'
    (element,) = document["multi_modal"]
    assert element["type"] == "points" and element["label"] == "cat"
    (c,) = element["coordinates"]
    assert c["mm_ix"] == 0 and abs(c["x"] - 100) < 5 and abs(c["y"] - 200) < 5
    assert c["x_norm"] == pytest.approx(c["x"] / 640)
    assert element["text"].startswith('<points coords="<|PATCH_')


def test_points_on_a_second_image_decode_onto_it(processor):
    text, triples = answer_for(processor, {"multi_modal": [{"type": "points", "coordinates": [
        {"mm_ix": 1, "x": 50.0, "y": 60.0}]}]}, image_layout(processor, [(640, 480), (300, 900)], 8))
    output, tokenizer = completion(text, triples, [image_crop(processor, 640, 480),
                                                   image_crop(processor, 300, 900)])
    (c,) = decode_request(output, tokenizer)["multi_modal"][0]["coordinates"]
    assert c["mm_ix"] == 1 and abs(c["x"] - 50) < 5 and abs(c["y"] - 60) < 5


def test_dopoints_decode_with_their_motion(processor):
    """Each point of a `<dopoints>` tag keeps its motion `dx dy dz`, or None for a part that does not
    move (`0`) or whose motion was cut off, as mm_olmo's `DoPoints` decodes them."""
    from molmo3_vllm.serving import rewrite_echoed_groundings, validate_extended_text

    given = [(100.0, 200.0), (500.0, 80.0), (300.0, 400.0)]
    text, triples = answer_for(processor, {"multi_modal": [{"type": "points", "label": "lever", "coordinates": [
        {"mm_ix": 0, "x": x, "y": y} for x, y in given]}]}, image_layout(processor, [(640, 480)], 8))
    loc = "<|POINT_LOC|>"
    text = (text.replace("<points", "<dopoints").replace("</points>", "</dopoints>")
            .replace(f"{loc}1", f"{loc}1 1 -0.60 0.00 0.80").replace(f"{loc}2", f"{loc}2 0")
            .replace(f"{loc}3", f"{loc}3 1 0.5"))
    output, tokenizer = completion(f"Pull the {text}.", triples, [image_crop(processor, 640, 480)])
    document = decode_request(output, tokenizer)
    assert document["text"] == 'Pull the <dopoints id="1">lever</dopoints>.'
    (element,) = document["multi_modal"]
    assert element["type"] == "dopoints" and element["label"] == "lever"
    first, second, third = element["coordinates"]
    assert (first["dx"], first["dy"], first["dz"]) == (-0.6, 0.0, 0.8)
    assert all(c[k] is None for c in (second, third) for k in ("dx", "dy", "dz"))
    assert sorted(round(c["x"] / 20) for c in element["coordinates"]) == sorted(round(x / 20) for x, _ in given)
    assert first["x_norm"] == pytest.approx(first["x"] / 640) and "dx_norm" not in first
    assert element["text"].startswith('<dopoints coords="<|PATCH_') and "1 -0.60 0.00 0.80" in element["text"]

    messages = [{"role": "assistant", "content": json.dumps(document)}]
    assert rewrite_echoed_groundings(messages) == 1
    assert messages[0]["content"] == f"Pull the {element['text']}."
    assert validate_extended_text(messages[0]["content"]) is None


def test_a_video_point_decodes_with_its_frame_time(processor):
    times = [0.0, 0.5, 1.0]
    text, triples = answer_for(processor, {"multi_modal": [{"type": "points", "label": "rabbit", "coordinates": [
        {"mm_ix": 0, "time": 0.5, "x": 320.0, "y": 100.0}]}]}, video_layout(processor, (640, 480), times))
    frame = _frame_inputs(processor)["image_token_pooling"]
    patches, grid = 27 * 27, 27
    pooling = torch.cat([torch.where(frame >= 0, frame + i * patches, frame) for i in range(len(times))])
    crop = build_video_crop_metadata(pooling, (len(times), grid, grid),
                                     torch.tensor([640, 480]), torch.tensor(times), 14)
    output, tokenizer = completion(text, triples, [crop])
    (element,) = decode_request(output, tokenizer)["multi_modal"]
    assert element["type"] == "video_points" and element["label"] == "rabbit"
    (c,) = element["coordinates"]
    assert c["time"] == 0.5 and abs(c["x"] - 320) < 12 and abs(c["y"] - 100) < 12


def test_an_image_served_with_another_max_crops_decodes_with_its_own_layout(processor):
    text, triples = answer_for(processor, {"multi_modal": [{"type": "points", "coordinates": [
        {"mm_ix": 0, "x": 100.0, "y": 200.0}]}]}, image_layout(processor, [(1280, 960)], 24))
    output, tokenizer = completion(text, triples, [image_crop(processor, 1280, 960, max_crops=24)])
    (c,) = decode_request(output, tokenizer)["multi_modal"][0]["coordinates"]
    assert abs(c["x"] - 100) < 5 and abs(c["y"] - 200) < 5


def _shifted(crop, shift):
    """`crop` as the engine reports it when other images came before it in the batch."""
    return dict(crop, token_pooling=torch.where(crop["token_pooling"] >= 0, crop["token_pooling"] + shift, -1),
                vit_patch_mapping=torch.where(crop["vit_patch_mapping"] >= 0, crop["vit_patch_mapping"] + shift, -1))


def _assert_same_layout(layout, expected):
    assert len(layout.metadata) == len(expected.metadata)
    for meta, reference in zip(layout.metadata, expected.metadata):
        assert set(meta) == set(reference) and meta["size"] == reference["size"]
        if "timestamps" in reference:
            assert np.array_equal(meta["timestamps"], reference["timestamps"])
    assert len(layout.visuals) == len(expected.visuals)
    for visual, reference in zip(layout.visuals, expected.visuals):
        assert set(visual) == set(reference)
        assert torch.equal(visual["positions"].long(), reference["positions"].long())
        for key in ("offset", "grid_size", "size", "timestamps", "image_index"):
            assert visual[key] == reference[key], key


@pytest.mark.parametrize("sizes, max_crops", [
    ([(640, 480)], 8), ([(1920, 1080)], 8), ([(300, 900)], 8), ([(4000, 3000)], 24), ([(17, 1000)], 8),
    ([(640, 480), (300, 900), (1024, 1024)], 8)])
def test_the_crop_layout_matches_the_processor_layout(processor, sizes, max_crops):
    crops = [_shifted(image_crop(processor, w, h, max_crops), 1000 * i) for i, (w, h) in enumerate(sizes)]
    _assert_same_layout(layout_from_crops(crops), image_layout(processor, sizes, max_crops))


def test_the_video_crop_layout_matches_the_processor_layout(processor):
    times = [0.0, 0.5, 1.0, 1.5]
    frame = _frame_inputs(processor)["image_token_pooling"]
    patches, grid = 27 * 27, 27
    pooling = torch.cat([torch.where(frame >= 0, frame + i * patches, frame) for i in range(len(times))])
    crop = build_video_crop_metadata(torch.where(pooling >= 0, pooling + 50, -1), (len(times), grid, grid),
                                     torch.tensor([640, 360]), torch.tensor(times), 14)
    crop = dict(crop, timestamps=[float(t) for t in crop["timestamps"]])
    _assert_same_layout(layout_from_crops([crop]), video_layout(processor, (640, 360), times))


def test_the_layout_from_processor_inputs_matches(processor):
    from PIL import Image
    images = [Image.new("RGB", (640, 480)), Image.new("RGB", (300, 900))]
    inputs = processor(text=processor.image_token * 2, images=images, return_tensors="pt")
    _assert_same_layout(layout_from_inputs(processor, inputs, [(640, 480), (300, 900)]),
                        image_layout(processor, [(640, 480), (300, 900)], 8))


def test_a_cut_off_tag_is_dropped_when_truncated(processor):
    text, triples = answer_for(processor, {"multi_modal": [{"type": "points", "label": "cat", "coordinates": [
        {"mm_ix": 0, "x": 100.0, "y": 200.0}]}]}, image_layout(processor, [(640, 480)], 8))
    cut = "Here: " + text[:text.index("1")]
    output, tokenizer = completion(cut, triples, [image_crop(processor, 640, 480)])
    document = decode_request(output, tokenizer, truncated=True)
    assert document == {"text": "Here: ", "multi_modal": [], "type": "text"}


def test_no_image_is_plain_text():
    output = SimpleNamespace(token_ids=[0], multimodal_output=None)
    tokenizer = PieceTokenizer("Hello.")
    assert decode_request(output, tokenizer) == {
        "text": "Hello.", "multi_modal": [], "type": "text"}


@pytest.mark.parametrize("tag,kind", [
    ('<points coords="<|POINT_PATCH|>">dogs</points>', "points"),
    ('<seg coords="<|POINT_PATCH|>">dogs</seg>', "segmentation"),
    ('<box3d coords="<|CENTER_PATCH|>">dogs</box3d>', "bounding_boxes_3d"),
    ('<dopoints coords="<|POINT_PATCH|>">dogs</dopoints>', "dopoints"),
])
def test_a_found_none_answer_can_be_sent_back(processor, tag, kind):
    """A tag holding only the end-of-points token decodes to an empty element, so the next turn can
    echo the document; left as raw text, its standard token made every later turn a 400."""
    from molmo3_vllm.serving import rewrite_echoed_groundings, validate_extended_text

    output, tokenizer = completion(f"None here: {tag}", [], [image_crop(processor, 640, 480)])
    output.multimodal_output["no_point"] = torch.tensor([0.9])
    document = decode_request(output, tokenizer)
    (element,) = document["multi_modal"]
    assert element["type"] == kind and element["label"] == "dogs"
    assert element["confidence"] == pytest.approx(0.1)

    messages = [{"role": "assistant", "content": json.dumps(document)}]
    assert rewrite_echoed_groundings(messages) == 1
    assert "_32768|>" in messages[0]["content"]
    assert validate_extended_text(messages[0]["content"]) is None


# Malformed tags the 8B wrote after a 3D-box turn: a `<points>` tag holding box tokens
MALFORMED = [
    ('<points coords="<|POINT_PATCH|><|POINT_SUBPATCH|><|POINT_LOC|><|CENTER_PATCH|><|POINT_PATCH|>'
     '<|POINT_LOC|><|POINT_LOC|>-0.033 0.23 0.05 0.23 0.99 0.13 -0.02 -0.03 0.37 0.93 <|POINT_PATCH|>">'
     'where</points>', 3),
    ('<points coords="<|POINT_PATCH|><|POINT_SUBPATCH|><|POINT_LOC|><|CENTER_PATCH|><|POINT_PATCH|>'
     '<|POINT_LOC|><|POINT_LOC|>"><|POINT_PATCH|>">where></points>', 3),
    ('<points coords="<|POINT_PATCH|><|POINT_SUBPATCH|><|POINT_LOC|><|CENTER_PATCH|><|POINT_SUBPATCH|>'
     '<|POINT_LOC|>-0.089 0.20 0.04 0.20 0.99 0.15 -0.03 -0.03 0.38 0.92 <|POINT_PATCH|>">where</points>', 2),
    ('<bboxes coords="<|POINT_PATCH|><|POINT_SUBPATCH|><|POINT_LOC|>1<|POINT_PATCH|>">cup</bboxes>', 1),
]


@pytest.mark.parametrize("tag,n_points", MALFORMED)
def test_a_malformed_tag_never_returns_a_standard_token(processor, tag, n_points):
    """A document is sent back in later turns, where a standard grounding token is refused, so a
    tag that does not decode cleanly is left as its label."""
    from molmo3_vllm.serving import rewrite_echoed_groundings, validate_extended_text

    triples = [(100 + i, 0, 5) for i in range(n_points)]
    output, tokenizer = completion(f"Here: {tag}", triples, [image_crop(processor, 640, 480)])
    document = decode_request(output, tokenizer)
    assert not re.search(r"<\|(POINT_PATCH|POINT_SUBPATCH|POINT_LOC|SEG_MASK|CENTER_PATCH)\|>",
                         json.dumps(document))
    messages = [{"role": "assistant", "content": json.dumps(document)}]
    rewrite_echoed_groundings(messages)
    assert validate_extended_text(messages[0]["content"]) is None


def test_tokens_replay_a_tag_that_decoded_to_nothing(processor):
    """A box with only its anchor point is no element, but `tokens` still carries it, extended."""
    from transformers import AutoTokenizer

    from molmo3_vllm.config import Molmo3VllmConfig
    from molmo3_vllm.serving import rewrite_echoed_groundings, validate_extended_text
    from molmo3_vllm.tokenizer import prepare_tokenizer

    text, triples = answer_for(processor, {"multi_modal": [{"type": "points", "label": "cat", "coordinates": [
        {"mm_ix": 0, "x": 100.0, "y": 200.0}]}]}, image_layout(processor, [(640, 480)], 8))
    box = text.replace("<points", "<box3d").replace("</points>", "</box3d>").replace(
        '<|POINT_LOC|>1', '<|POINT_LOC|>1 1 2.23')
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    prepare_tokenizer(tokenizer, MODEL)
    config = Molmo3VllmConfig.from_pretrained(MODEL)
    payload = {f"crop_{k}": v for k, v in pack_crop_metadata([image_crop(processor, 640, 480)]).items()}
    payload["point_triples"] = torch.tensor(triples, dtype=torch.int32)
    output = SimpleNamespace(token_ids=tokenizer(f"See {box}.", add_special_tokens=False)["input_ids"],
                             multimodal_output=payload)

    document = decode_request(output, tokenizer, config=config)
    assert document["multi_modal"] == [] and list(document)[-1] == "tokens"
    (patch, subpatch, loc), = triples
    assert document["tokens"] == (f'See <box3d coords="<|PATCH_{patch}|><|SUBPATCH_{subpatch}|>'
                                  f'<|LOC_{loc}|>1 1 2.23<|PATCH_32768|>">cat</box3d>.')
    messages = [{"role": "assistant", "content": json.dumps(document)}]
    rewrite_echoed_groundings(messages)
    assert messages[0]["content"] == document["tokens"]
    assert validate_extended_text(document["tokens"], n_patch=config.extended_patch_tokens) is None
    assert "tokens" not in decode_request(output, tokenizer)


def test_the_video_layout_from_processor_inputs_matches(processor):
    from transformers.video_utils import VideoMetadata
    times = [0.0, 0.5, 1.0, 1.5]
    metadata = [VideoMetadata(total_num_frames=4, fps=2.0, frames_indices=[0, 1, 2, 3], width=640, height=360)]
    inputs = processor(text=processor.video_token, videos=[np.zeros((4, 360, 640, 3), dtype=np.uint8)],
                       video_metadata=metadata, do_sample_frames=False, return_tensors="pt")
    _assert_same_layout(layout_from_inputs(processor, inputs, [(640, 360)], metadata),
                        video_layout(processor, (640, 360), times))
