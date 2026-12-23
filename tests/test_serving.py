"""The response packaging behind `molmo3_vllm/serving.py`.

Runs without torch, vLLM or a GPU: `serving.py` only shuffles strings and dicts over an
already-decoded message, which is the reason it is a separate module from `grounding.py`.
"""

import asyncio
import dataclasses
import json
from dataclasses import dataclass, field
from typing import ClassVar, List, Optional

import pytest

from molmo3_vllm.serving import (
    GroundingStreamCollapser,
    JsonObjectsStream,
    name_groundings_in_stream,
    render_grounding_text,
    rewrite_echoed_groundings,
    validate_extended_text,
    parse_extended_input_ids,
    strip_response_format,
    PLACEHOLDER,
    collapse_grounding_stream,
    fallback_max_tokens,
    resolve_max_tokens,
    strip_unclosed_tag,
)




class FakeMessage:
    def __init__(self, text, multi_modal):
        self.text = text
        self.multi_modal = multi_modal

    def to_json_dict(self):
        return {"text": self.text,
                "multi_modal": [e.to_json_dict() for e in self.multi_modal],
                "type": "text"}




# --- slimming ---------------------------------------------------------------------------------









# --- mode packaging ---------------------------------------------------------------------------





















# --- max_completion_tokens ------------------------------------------------------------------------

class FakeRequest:
    """Enough of a pydantic model for `resolve_max_tokens`: what was set, and what it holds."""

    def __init__(self, model_fields_set=(), model_extra=None, **fields):
        self.model_fields_set = set(model_fields_set)
        self.model_extra = model_extra or {}
        for key, value in fields.items():
            setattr(self, key, value)


def test_max_completion_tokens_becomes_max_tokens():
    assert resolve_max_tokens(FakeRequest(
        model_fields_set=["max_completion_tokens"], max_completion_tokens=500)) == 500


def test_a_max_tokens_the_client_sent_itself_wins():
    """Both fields set: the explicit one is the client's intent, whatever the other says."""
    assert resolve_max_tokens(FakeRequest(
        model_fields_set=["max_tokens", "max_completion_tokens"],
        max_tokens=20, max_completion_tokens=500)) is None


def test_a_defaulted_max_tokens_does_not_count_as_the_client_setting_it():
    """The 16 that breaks stock clients is a default, and `model_fields_set` is what tells them apart."""
    assert resolve_max_tokens(FakeRequest(
        model_fields_set=["max_completion_tokens"],
        max_tokens=16, max_completion_tokens=500)) == 500


def test_the_field_is_found_when_pydantic_parked_it_in_extra():
    assert resolve_max_tokens(FakeRequest(model_extra={"max_completion_tokens": 300})) == 300


def test_nothing_to_do_when_neither_field_was_sent():
    assert resolve_max_tokens(FakeRequest()) is None


def test_a_value_that_is_not_a_number_is_left_to_upstream_validation():
    assert resolve_max_tokens(FakeRequest(
        model_fields_set=["max_completion_tokens"], max_completion_tokens="lots")) is None


def test_a_request_that_set_no_limit_gets_the_context_window():
    assert fallback_max_tokens(FakeRequest(max_tokens=None), 1536) == 1536


def test_a_request_that_set_max_tokens_keeps_it():
    assert fallback_max_tokens(FakeRequest(max_tokens=200), 1536) is None


def test_a_request_that_set_max_completion_tokens_keeps_it():
    """The request-side patch maps it onto max_tokens; this must not then overwrite it."""
    assert fallback_max_tokens(FakeRequest(
        model_fields_set=["max_completion_tokens"], max_tokens=None,
        max_completion_tokens=500), 1536) is None


def test_no_default_without_a_context_length_to_use():
    assert fallback_max_tokens(FakeRequest(max_tokens=None), None) is None


def test_a_request_that_set_no_limit_keeps_the_deployments_default():
    """A deploy config's `default_sampling_params: {max_tokens: ...}` is the server's default."""
    assert fallback_max_tokens(FakeRequest(max_tokens=None), 1536, deploy_max_tokens=512) is None


def test_the_patched_overrides_keep_the_deployments_max_tokens():
    pytest.importorskip("vllm_omni.entrypoints.openai.serving_chat")
    from types import SimpleNamespace

    from vllm import SamplingParams
    from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
    from vllm_omni.entrypoints.openai.serving_chat import OmniOpenAIServingChat

    from molmo3_vllm.model import _patch_default_max_tokens

    _patch_default_max_tokens()
    server = SimpleNamespace(model_config=SimpleNamespace(max_model_len=32768),
                             _OPENAI_SAMPLING_FIELDS=OmniOpenAIServingChat._OPENAI_SAMPLING_FIELDS)
    apply = OmniOpenAIServingChat._apply_request_overrides
    unset = ChatCompletionRequest(model="molmo3", messages=[{"role": "user", "content": "hi"}])
    capped = ChatCompletionRequest(model="molmo3", messages=[{"role": "user", "content": "hi"}],
                                   max_tokens=100)
    # The deploy config set 512: a request that asked for nothing gets it
    assert apply(server, SamplingParams(max_tokens=512), unset).max_tokens == 512
    # The deploy config set nothing: the context window, as before
    assert apply(server, SamplingParams(), unset).max_tokens == 32768
    assert apply(server, SamplingParams(max_tokens=512), capped).max_tokens == 100


# --- dropping a cut-off tag -----------------------------------------------------------------------

def test_an_unclosed_tag_is_stripped():
    text = 'Counting the <points coords="<|POINT_PATCH|>'
    assert strip_unclosed_tag(text) == "Counting the "


def test_a_closed_tag_is_left_alone():
    text = 'Counting the <points coords="1">cat</points> shows a total of 1.'
    assert strip_unclosed_tag(text) == text


def test_a_bare_less_than_is_ordinary_text():
    """Only a tag that reached its `coords="` is a tag; anything shorter is text the model wrote."""
    assert strip_unclosed_tag("3 < 4 and <poi") == "3 < 4 and <poi"




def test_a_truncated_stream_drops_the_span_but_only_when_truncated():
    def machine():
        c = a_collapser()
        c.feed('a <points coords="<|POINT_LOC|>', one_triple())
        return c

    assert machine().flush() == ('<points coords="<|POINT_LOC|>', [])
    assert machine().flush(drop_unclosed=True) == ("", [])


def test_a_complete_label_less_tag_is_not_dropped_when_the_model_stopped_on_its_own():
    """`points` may end without a closing tag, so it sits pending forever -- and is still an answer."""
    collapser = a_collapser()
    collapser.feed('<points coords="<|POINT_LOC|>1">', one_triple())
    assert collapser.flush()[0] == '<points coords="<|POINT_LOC|>1">'


# --- self-closing tags: a label-less tag ends at its `"/>` ------------------------------------

NORMAL_TAG = ('<pointsn coords="<|POINT_PATCH|><|POINT_SUBPATCH|><|POINT_LOC|>1 1 -0.4550 -0.0079 '
              '-0.8905<|POINT_PATCH|>"/>')


def test_a_self_closed_tag_is_not_stripped():
    assert strip_unclosed_tag(f"a {NORMAL_TAG} b") == f"a {NORMAL_TAG} b"


def test_a_cut_off_surface_normal_tag_is_stripped():
    assert strip_unclosed_tag('a <pointsn coords="<|POINT_PATCH|>') == "a "


@pytest.mark.parametrize("kind", ["points", "points3d", "pointsn", "dopoints"])
def test_a_self_closed_tag_collapses_as_soon_as_it_closes(kind):
    tag = NORMAL_TAG.replace("pointsn", kind)
    collapser = a_collapser()
    held = [collapser.feed(tag[:-2], one_triple()), collapser.feed("/")]
    assert held == [("", []), ("", [])]
    assert collapser.feed("> done.") == (PLACEHOLDER + " done.", [{"type": "points", "n": 1}])


def test_a_self_closed_tag_streams_like_a_closed_one_between_text():
    text, elements = feed_all(a_collapser(), ["Here ", NORMAL_TAG, " and ", POINTS_TAG],
                              {1: one_triple(), 3: one_triple()})
    assert text == f"Here {PLACEHOLDER} and {PLACEHOLDER}"
    assert len(elements) == 2


# --- collapsing a stream ------------------------------------------------------------------------

POINTS_TAG = ('<points coords="<|POINT_PATCH|><|POINT_SUBPATCH|><|POINT_LOC|>1'
              '<|POINT_PATCH|>">cat</points>')


def fake_parse(span, rows):
    """Stands in for `extract_grounding`: one element per tag, from the rows it was given.

    Mirrors the real contract -- a span that decoded cleanly comes back as a lone placeholder plus
    its element, and anything else comes back as the text the model produced.
    """
    wanted = span.count("<|POINT_LOC|>")
    have = list(rows.get("point_triples", ()))[:wanted]
    if not have:
        return span, []
    return PLACEHOLDER.join([""] * (len(have) + 1)), [{"type": "points", "n": len(have)}]


def a_collapser():
    return GroundingStreamCollapser(fake_parse)


def feed_all(collapser, pieces, rows_at=None):
    """Feed `pieces` in order, delivering `rows_at[i]` with piece i. Returns (text, elements)."""
    text, elements = [], []
    for i, piece in enumerate(pieces):
        out, got = collapser.feed(piece, (rows_at or {}).get(i))
        text.append(out)
        elements.extend(got)
    return "".join(text), elements


def one_triple():
    return {"point_triples": [(1, 2, 3)]}


def test_text_with_no_tags_streams_through_unchanged():
    text, elements = feed_all(a_collapser(), ["There ", "is ", "a cat."])
    assert (text, elements) == ("There is a cat.", [])


def test_a_tag_is_held_back_until_it_closes_then_becomes_one_placeholder():
    collapser = a_collapser()
    before, _ = collapser.feed("Counting the ")
    assert before == "Counting the "
    # Arriving one token at a time, nothing escapes until the closing tag lands.
    held = [collapser.feed(piece)[0] for piece in ("<", "points", ' coords="')]
    assert held == ["", "", ""]
    out, elements = collapser.feed(POINTS_TAG[len('<points coords="'):], one_triple())
    assert out == PLACEHOLDER
    assert elements == [{"type": "points", "n": 1}]


def test_text_after_a_tag_keeps_streaming():
    collapser = a_collapser()
    text, elements = feed_all(collapser, [POINTS_TAG, " shows a total of 1."], {0: one_triple()})
    assert text == PLACEHOLDER + " shows a total of 1."
    assert len(elements) == 1


def test_the_whole_response_matches_what_the_non_streaming_path_would_send():
    text, elements = feed_all(
        a_collapser(), ["Counting the ", POINTS_TAG, " shows a total of 1."], {1: one_triple()})
    assert text == "Counting the <|PLACEHOLDER|> shows a total of 1."
    assert text.count(PLACEHOLDER) == len(elements)


def test_a_less_than_in_ordinary_text_is_released_not_swallowed():
    text, elements = feed_all(a_collapser(), ["a ", "<", " b and 3 ", "<", "4"])
    assert (text, elements) == ("a < b and 3 <4", [])


def test_a_stray_special_outside_a_tag_is_released():
    """It is not a tag opener, so it is text -- which is what the non-streaming path does with it."""
    text, elements = feed_all(a_collapser(), ["<|POINT_PATCH|>", " x"], {0: one_triple()})
    assert (text, elements) == ("<|POINT_PATCH|> x", [])


def test_a_tag_that_decodes_to_nothing_is_released_as_raw_text():
    """No rows arrived, so there is no element to stand behind a placeholder."""
    text, elements = feed_all(a_collapser(), [POINTS_TAG])
    assert (text, elements) == (POINTS_TAG, [])


def test_a_tag_that_decodes_to_several_elements_is_released_as_raw_text():
    collapser = GroundingStreamCollapser(
        lambda span, rows: (PLACEHOLDER * 2, [{"type": "points"}, {"type": "points"}]))
    text, elements = feed_all(collapser, [POINTS_TAG], {0: one_triple()})
    assert (text, elements) == (POINTS_TAG, [])


def test_a_parse_that_raises_releases_the_span_rather_than_failing_the_response():
    def boom(span, rows):
        raise RuntimeError("no crop metadata")

    text, elements = feed_all(GroundingStreamCollapser(boom), [POINTS_TAG], {0: one_triple()})
    assert (text, elements) == (POINTS_TAG, [])


def test_rows_that_arrive_outside_a_tag_are_dropped():
    """Otherwise they would be attached to whichever tag happened to come next."""
    collapser = a_collapser()
    feed_all(collapser, ["plain text"], {0: one_triple()})
    text, elements = collapser.feed(POINTS_TAG)
    assert (text, elements) == (POINTS_TAG, [])


def test_rows_are_spent_by_the_tag_that_consumed_them():
    collapser = a_collapser()
    feed_all(collapser, [POINTS_TAG], {0: one_triple()})
    text, elements = collapser.feed(POINTS_TAG)
    assert (text, elements) == (POINTS_TAG, [])


def test_two_tags_give_two_placeholders_and_two_elements():
    collapser = a_collapser()
    first = collapser.feed(POINTS_TAG, one_triple())
    second = collapser.feed(" and " + POINTS_TAG, one_triple())
    assert first[0] + second[0] == PLACEHOLDER + " and " + PLACEHOLDER
    assert len(first[1] + second[1]) == 2


def test_an_unclosed_tag_is_released_raw_at_the_end_of_the_stream():
    """Out of tokens mid-tag: the text goes out as-is rather than being guessed at or dropped."""
    collapser = a_collapser()
    held, _ = collapser.feed('<points coords="<|POINT_LOC|>', one_triple())
    assert held == ""
    assert collapser.flush() == ('<points coords="<|POINT_LOC|>', [])


def test_flush_leaves_nothing_behind():
    collapser = a_collapser()
    collapser.feed("<points", one_triple())
    collapser.flush()
    assert collapser.flush() == ("", [])
    assert collapser.feed("hi") == ("hi", [])


# --- rewriting the wire -------------------------------------------------------------------------

def chunk(index=0, content="hi", **extra):
    body = {"id": "c-1", "object": "chat.completion.chunk", "created": 1, "model": "m",
            "choices": [{"index": index, "delta": {"content": content}, "finish_reason": None}]}
    body.update(extra)
    return "data: " + json.dumps(body) + "\n\n"


DONE = "data: [DONE]\n\n"


async def stream(*chunks):
    for c in chunks:
        yield c


def collect(sent, update, flush=dict):
    """Run the wrapper to completion. Driven with asyncio.run so the file needs no async plugin."""
    async def run():
        return [c async for c in collapse_grounding_stream(stream(*sent), update, flush)]

    return asyncio.run(run())


def deltas(chunks):
    out = []
    for c in chunks:
        if c.startswith("data: [DONE]") or not c.startswith("data: "):
            continue
        for choice in json.loads(c[len("data: "):])["choices"]:
            out.append(choice["delta"])
    return out


def test_content_is_replaced_by_the_collapsed_text():
    got = collect([chunk(content="raw"), DONE], lambda index: ("collapsed", []))
    assert [d["content"] for d in deltas(got)] == ["collapsed"]


def test_elements_ride_out_with_the_placeholder_that_replaced_their_tag():
    got = collect([chunk(), DONE], lambda index: (PLACEHOLDER, [{"type": "points"}]))
    assert deltas(got) == [{"content": PLACEHOLDER, "grounding": [{"type": "points"}]}]


def test_a_chunk_that_says_nothing_at_all_is_dropped():
    """Otherwise a tag held back for a dozen tokens puts a dozen empty deltas on the wire."""
    got = collect([chunk(), DONE], lambda index: ("", []))
    assert deltas(got) == []
    assert got == [DONE]


def test_a_chunk_is_kept_when_it_still_carries_something_else():
    """finish_reason, usage and logprobs ride on content chunks; losing one would be a real loss."""
    ending = "data: " + json.dumps({
        "id": "c-1", "object": "chat.completion.chunk", "created": 1, "model": "m",
        "choices": [{"index": 0, "delta": {"content": "x"}, "finish_reason": "stop"}],
    }) + "\n\n"
    got = collect([ending, DONE], lambda index: ("", []))
    assert [json.loads(c[len("data: "):])["choices"][0]["finish_reason"]
            for c in got if c.startswith("data: {")] == ["stop"]


def test_the_role_chunk_survives_an_empty_content():
    role = "data: " + json.dumps({
        "id": "c-1", "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""},
                                  "finish_reason": None}],
    }) + "\n\n"
    got = collect([role, DONE], lambda index: ("", []))
    assert len(got) == 2


def test_a_chunk_is_dropped_only_when_every_choice_went_quiet():
    got = collect([chunk(index=0), chunk(index=1), DONE],
                  lambda index: ("" if index == 0 else "x", []))
    assert [d["content"] for d in deltas(got)] == ["x"]


def test_chunks_without_content_are_left_alone():
    usage = "data: " + json.dumps({"id": "c-1", "choices": [], "usage": {"total_tokens": 9}}) + "\n\n"
    got = collect([usage, DONE], lambda index: ("x", []))
    assert got[0] == usage


def test_each_choice_is_rewritten_from_its_own_state():
    got = collect([chunk(index=0), chunk(index=1), DONE], lambda index: (f"c{index}", []))
    assert [d["content"] for d in deltas(got)] == ["c0", "c1"]


def test_what_flush_releases_is_sent_before_done():
    got = collect([chunk(), DONE], lambda index: ("", []),
                  lambda: {0: ("<points unclosed", [])})
    assert got[-1] == DONE
    released = json.loads(got[-2][len("data: "):])
    assert released["choices"] == [
        {"index": 0, "delta": {"content": "<points unclosed"}, "finish_reason": None}]


def test_nothing_extra_is_sent_when_flush_has_nothing():
    got = collect([chunk(), DONE], lambda index: ("x", []), lambda: {0: ("", [])})
    assert len(got) == 2 and got[-1] == DONE


def test_the_released_chunk_inherits_stream_identity():
    got = collect([chunk(), DONE], lambda index: ("", []), lambda: {0: ("tail", [])})
    released = json.loads(got[-2][len("data: "):])
    template = json.loads(chunk()[len("data: "):])
    for key in ("id", "object", "created", "model"):
        assert released[key] == template[key]


def test_usage_is_not_copied_onto_the_released_chunk():
    with_usage = chunk(usage={"total_tokens": 99})
    got = collect([with_usage, DONE], lambda index: ("", []), lambda: {0: ("tail", [])})
    assert "usage" not in json.loads(got[-2][len("data: "):])


def test_a_stream_that_never_carried_a_chunk_is_left_alone():
    """No template to shape the release from, so send nothing rather than invent one."""
    assert collect([DONE], lambda index: ("", []), lambda: {0: ("tail", [])}) == [DONE]


# ---------------------------------------------------------------------------
# Extended grounding tokens: the selection carried in the token id itself.
# ---------------------------------------------------------------------------

class _ExtConfig:
    """The attributes `substitute_extended_token_ids` reads off a converted `Molmo3Config`."""

    point_patch_id = 100
    point_subpatch_id = 101
    point_loc_id = 102
    seg_mask_id = 103
    center_point_id = 104
    corresponding_patch_id = 105

    def __init__(self, n_patch=64, n_subpatch=9, n_loc=16, first=1000, center=False):
        # Mirrors `extended_grounding_layout`: PATCH gets one extra slot for end-of-points.
        self.extended_token_layout = {
            "PATCH": (first, n_patch + 1),
            "SUBPATCH": (first + n_patch + 1, n_subpatch),
            "LOC": (first + n_patch + 1 + n_subpatch, n_loc),
            "MASK": (first + n_patch + 1 + n_subpatch + n_loc, 1),
        }
        if center:
            self.extended_token_layout["CENTER_PATCH"] = (
                first + n_patch + 1 + n_subpatch + n_loc + 1, n_patch + 1)


P, SP, L = _ExtConfig.point_patch_id, _ExtConfig.point_subpatch_id, _ExtConfig.point_loc_id
SEG, CENTER, CORR = (_ExtConfig.seg_mask_id, _ExtConfig.center_point_id,
                     _ExtConfig.corresponding_patch_id)
PATCH_0, EOP, SUBPATCH_0, LOC_0, MASK = 1000, 1064, 1065, 1074, 1090
CENTER_0, CENTER_EOP = 1091, 1155
TXT = 9   # any non-grounding token


def _sub(ids, triples=(), anchors=(), cfg=None):
    from molmo3_vllm.serving import substitute_extended_token_ids

    return substitute_extended_token_ids(ids, list(triples), list(anchors), cfg or _ExtConfig())


def test_extended_substitution_replaces_a_whole_triple():
    ids = [7, P, SP, L, TXT]
    out = _sub(ids, [[34, 2, 9]])
    assert out == [7, PATCH_0 + 34, SUBPATCH_0 + 2, LOC_0 + 9, TXT]
    assert ids == [7, P, SP, L, TXT], "must not mutate the caller's list"


def test_extended_substitution_pairs_each_loc_with_its_own_triple():
    """Two points in one tag: the k-th <|POINT_LOC|> owns the k-th triple."""
    out = _sub([P, SP, L, P, SP, L], [[3, 0, 1], [40, 8, 15]])
    assert out == [PATCH_0 + 3, SUBPATCH_0, LOC_0 + 1,
                   PATCH_0 + 40, SUBPATCH_0 + 8, LOC_0 + 15]


def test_extended_substitution_marks_end_of_points_with_its_own_slot():
    """A patch token that ends a list selected nothing, so it gets the classifier's own eop index.

    Identifying it needs no payload: `constrain` forbids a grounding token after an end-of-points
    patch and requires one after a resolved patch, so what follows decides it.
    """
    out = _sub([P, SP, L, P, TXT], [[5, 1, 2]])
    assert out == [PATCH_0 + 5, SUBPATCH_0 + 1, LOC_0 + 2, EOP, TXT]


def test_extended_substitution_marks_a_trailing_end_of_points_at_the_very_end():
    """Nothing follows it at all, which is the same case as a non-grounding token following."""
    assert _sub([P, SP, L, P], [[5, 1, 2]])[-1] == EOP


def test_extended_substitution_names_a_seg_anchor_from_mask_anchors():
    """A segmentation anchor resolves a patch but never becomes a triple; `mask_anchors` has it."""
    out = _sub([P, SEG, P, TXT], anchors=[41])
    assert out == [PATCH_0 + 41, MASK, EOP, TXT]


def test_extended_substitution_pairs_each_mask_with_its_own_anchor():
    out = _sub([P, SEG, P, SEG, P, TXT], anchors=[7, 12])
    assert out == [PATCH_0 + 7, MASK, PATCH_0 + 12, MASK, EOP, TXT]


def test_extended_substitution_leaves_a_mask_alone_when_no_anchor_was_recorded():
    """An older payload carries no anchors; the mask still decodes, so do not invent a patch."""
    out = _sub([P, SEG, TXT], anchors=[])
    assert out == [P, SEG, TXT]


@pytest.mark.parametrize("anchor", [CENTER, CORR])
def test_extended_substitution_skips_triples_anchored_on_another_patch_kind(anchor):
    """Without an indexed family for its kind, a triple is left untouched, never half extended.

    Here the checkpoint predates `<|CENTER_PATCH_n|>`. The triple is still consumed, so later points
    stay aligned.
    """
    out = _sub([anchor, SP, L, P, SP, L], [[5, 1, 2], [6, 3, 4]])
    assert out[:3] == [anchor, SP, L], "the center/corresponding triple is left standard"
    assert out[3:] == [PATCH_0 + 6, SUBPATCH_0 + 3, LOC_0 + 4], "and its triple was consumed"


def test_extended_substitution_leaves_a_center_patch_end_of_points_standard():
    """Without the center family, a center end-of-points keeps its token rather than its kind."""
    assert _sub([CENTER, TXT]) == [CENTER, TXT]


def test_extended_substitution_names_a_box_center():
    """An anchor point, then its box center, then the list's end: each from its own family."""
    cfg = _ExtConfig(center=True)
    out = _sub([P, SP, L, TXT, CENTER, SP, L, TXT, P, TXT], [[5, 1, 2], [6, 3, 4]], cfg=cfg)
    assert out == [PATCH_0 + 5, SUBPATCH_0 + 1, LOC_0 + 2, TXT,
                   CENTER_0 + 6, SUBPATCH_0 + 3, LOC_0 + 4, TXT, EOP, TXT]
    assert _sub([CENTER, TXT], cfg=cfg) == [CENTER_EOP, TXT], "a direct-format box list's end"
    assert _sub([CORR, SP, L], [[5, 1, 2]], cfg=cfg) == [CORR, SP, L], "no corresponding family"


def test_a_box_center_round_trips_through_the_input_parser():
    """Substituting a box answer and parsing it back recovers the base ids and the center label."""
    from molmo3_vllm.serving import (_LABEL_CENTER_PATCH, _LABEL_PATCH,
                                              _LABEL_STOP_POINTING, parse_extended_input_ids)

    cfg = _ExtConfig(center=True)
    base = [TXT, P, SP, L, TXT, CENTER, SP, L, TXT, P, SP, L, TXT, CENTER, SP, L, P, TXT]
    triples = [[5, 1, 2], [6, 3, 4], [7, 0, 1], [8, 2, 3]]
    ids = _sub(base, triples, cfg=cfg)
    parsed, rows = parse_extended_input_ids(ids, cfg)
    assert parsed == base

    points, seen = [], set()
    for _, _, row in rows:
        if id(row) not in seen:
            seen.add(id(row))
            points.append(row)
    assert [r[:3] for r in points[:-1]] == triples
    assert [r[5] for r in points] == [_LABEL_PATCH, _LABEL_CENTER_PATCH, _LABEL_PATCH,
                                      _LABEL_CENTER_PATCH, _LABEL_STOP_POINTING]
    # As native's `_add_rotate_by`: a center never becomes the rotary source
    assert [r[4] for r in points[:4]] == [0, 5, 5, 7]

    direct = _sub([CENTER, SP, L, TXT, CENTER, TXT], [[9, 1, 1]], cfg=cfg)
    parsed, rows = parse_extended_input_ids(direct, cfg)
    assert parsed == [CENTER, SP, L, TXT, CENTER, TXT]
    assert [r[1] for r in rows] == [CENTER, SP, L, CENTER]


def test_extended_substitution_is_a_noop_without_a_layout():
    """A checkpoint converted without the tokens has no layout, so nothing is rewritten."""
    cfg = _ExtConfig()
    cfg.extended_token_layout = {}
    ids = [P, SP, L]
    assert _sub(ids, [[1, 2, 3]], cfg=cfg) == ids


def test_extended_substitution_raises_when_a_triple_is_missing():
    """Fewer triples than location tokens means a truncated payload; guessing would relabel points."""
    with pytest.raises(ValueError, match="location tokens but 1 recorded triples"):
        _sub([P, SP, L, P, SP, L], [[1, 2, 3]])


@pytest.mark.parametrize("triple,expected", [
    ([64, 0, 0], "patch index 64 is past"),
    ([0, 9, 0], "sub-patch index 9 is past"),
    ([0, 0, 16], "location index 16 is past"),
])
def test_extended_substitution_raises_on_an_index_past_the_minted_range(triple, expected):
    """Must fail loudly rather than wrap onto a neighbouring token's id.

    The patch limit is the REAL patch count, not the minted slot count: index 64 is the
    end-of-points slot and no resolved point may claim it.
    """
    with pytest.raises(ValueError, match=expected):
        _sub([P, SP, L], [triple])


def test_extended_substitution_rejects_a_seg_anchor_past_the_patch_range():
    with pytest.raises(ValueError, match="patch index 64 is past"):
        _sub([P, SEG], anchors=[64])


# ---------------------------------------------------------------------------
# Extended tokens as INPUT: base ids plus the register rows they stand for.
# ---------------------------------------------------------------------------

def _parse(ids, cfg=None):
    """`(base_ids, rows)`."""
    from molmo3_vllm.serving import parse_extended_input_ids

    return parse_extended_input_ids(ids, cfg or _ExtConfig())


def _unique_rows(rows):
    """One entry per point, since a point's three offsets share one row object."""
    out, seen = [], set()
    for _, _, row in rows:
        if id(row) not in seen:
            seen.add(id(row))
            out.append(row)
    return out


def test_extended_input_maps_a_triple_back_to_base_ids():
    base, rows = _parse([TXT, PATCH_0 + 34, SUBPATCH_0 + 2, LOC_0 + 9, TXT])
    assert base == [TXT, P, SP, L, TXT], "the embedding matrix can only gather base ids"
    assert [offset for offset, _, _ in rows] == [1, 2, 3]
    assert [bid for _, bid, _ in rows] == [P, SP, L]
    # [patch, subpatch, loc, weight, rotate_by, label]; weight 0 marks it a prompt point.
    assert _unique_rows(rows) == [[34, 2, 9, 0, 0, 1]]


def test_extended_input_shares_one_row_across_a_points_three_offsets():
    """`feedback_delta` reads only the columns each token needs, so one full row serves all three."""
    _, rows = _parse([PATCH_0 + 5, SUBPATCH_0 + 1, LOC_0 + 2])
    assert len({id(row) for _, _, row in rows}) == 1


def test_extended_input_chains_rotate_by_through_the_points():
    """Column 4 is the previous point's patch: pointing is autoregressive through it."""
    _, rows = _parse([PATCH_0 + 7, SUBPATCH_0, LOC_0,
                      PATCH_0 + 12, SUBPATCH_0, LOC_0])
    assert [row[4] for row in _unique_rows(rows)] == [0, 7]


def test_extended_input_handles_end_of_points():
    base, rows = _parse([PATCH_0 + 5, SUBPATCH_0, LOC_0, EOP])
    assert base == [P, SP, L, P], "the eop slot is still a plain patch token to the model"
    eop_row = _unique_rows(rows)[-1]
    assert eop_row == [0, -1, -1, 0, 0, 0], "stop_pointing selects nothing and resets the chain"


def test_extended_input_is_a_noop_on_a_prompt_with_no_extended_tokens():
    ids = [TXT, P, SP, L]
    base, rows = _parse(ids)
    assert base == ids and rows == []


def test_extended_input_is_a_noop_without_a_layout():
    cfg = _ExtConfig()
    cfg.extended_token_layout = {}
    ids = [PATCH_0, SUBPATCH_0, LOC_0]
    assert _parse(ids, cfg) == (ids, [])


@pytest.mark.parametrize("ids,expected", [
    ([PATCH_0 + 5, TXT], "not followed by a sub-patch and a location"),
    ([PATCH_0 + 5], "not followed by a sub-patch and a location"),
    ([PATCH_0 + 5, SUBPATCH_0, TXT], "not followed by a sub-patch and a location"),
    ([SUBPATCH_0, LOC_0], "does not follow a patch token"),
    ([PATCH_0 + 5, LOC_0], "does not follow a patch and a sub-patch"),
])
def test_extended_input_rejects_a_broken_point(ids, expected):
    """A point is all three tokens or none: the model cannot resolve a patch it was handed."""
    with pytest.raises(ValueError, match=expected):
        _parse(ids)


def test_extended_input_rejects_a_mask_without_its_anchor():
    with pytest.raises(ValueError, match="no anchor"):
        _parse([MASK])
    with pytest.raises(ValueError, match="no anchor"):
        _parse([PATCH_0 + 5, SUBPATCH_0 + 1, MASK])


def test_a_segmentation_answer_round_trips_through_the_input_parser():
    """Each mask is fed its anchor's feature; anchors chain rotation, as native."""
    from molmo3_vllm.serving import (_LABEL_REGION_FOR_MASK, _LABEL_STOP_POINTING,
                                              parse_extended_input_ids)

    base = [TXT, P, SEG, P, SEG, P, TXT]
    ids = _sub(base, anchors=[5, 7])
    assert ids == [TXT, PATCH_0 + 5, MASK, PATCH_0 + 7, MASK, EOP, TXT]
    parsed, rows = parse_extended_input_ids(ids, _ExtConfig())
    assert parsed == base
    assert [(at, b) for at, b, _ in rows] == [(1, P), (2, SEG), (3, P), (4, SEG), (5, P)]
    anchors = [rows[0][2], rows[2][2]]
    assert [r[0] for r in anchors] == [5, 7]
    assert all(r[5] == _LABEL_REGION_FOR_MASK for r in anchors)
    assert rows[4][2][5] == _LABEL_STOP_POINTING
    assert [r[4] for r in anchors] == [0, 5]


# ---------------------------------------------------------------------------
# Streaming: how much of the substitution is final yet.
# ---------------------------------------------------------------------------

def _stream(ids, triples=(), anchors=(), cfg=None):
    from molmo3_vllm.serving import substitute_extended_stream

    return substitute_extended_stream(ids, list(triples), list(anchors), cfg or _ExtConfig())


def test_stream_emits_a_resolved_triple_and_what_follows():
    assert _stream([TXT, P, SP, L, TXT], [[34, 2, 9]]) == [
        TXT, PATCH_0 + 34, SUBPATCH_0 + 2, LOC_0 + 9, TXT]


def test_stream_holds_back_a_patch_token_at_the_very_end():
    """It could still become a triple or an end-of-points marker; the next token decides."""
    assert _stream([TXT, P]) == [TXT]


def test_stream_holds_back_a_run_that_has_no_location_yet():
    """The patch id is only known from the triple, which is recorded at the <|POINT_LOC|> step."""
    assert _stream([TXT, P, SP]) == [TXT]


def test_stream_holds_back_a_location_whose_triple_has_not_arrived():
    """The payload rides its own channel, so the ids can be one step ahead of it."""
    assert _stream([TXT, P, SP, L], triples=[]) == [TXT]


def test_stream_holds_back_a_mask_whose_anchor_has_not_arrived():
    assert _stream([TXT, P, SEG], anchors=[]) == [TXT]


def test_stream_settles_an_end_of_points_once_a_plain_token_follows():
    assert _stream([P, SP, L, P, TXT], [[5, 1, 2]]) == [
        PATCH_0 + 5, SUBPATCH_0 + 1, LOC_0 + 2, EOP, TXT]


def test_stream_releases_an_earlier_point_while_a_later_one_is_pending():
    """A held-back run must not stall text that is already decided before it."""
    assert _stream([P, SP, L, TXT, P, SP], [[5, 1, 2]]) == [
        PATCH_0 + 5, SUBPATCH_0 + 1, LOC_0 + 2, TXT]


def test_stream_and_final_agree_once_the_generation_is_complete():
    """The two entry points must not drift: the same ids, once settled, substitute identically."""
    from molmo3_vllm.serving import substitute_extended_token_ids

    ids = [TXT, P, SP, L, TXT, P, SEG, P, TXT]
    final = substitute_extended_token_ids(ids, [[5, 1, 2]], [41], _ExtConfig())
    assert _stream(ids, [[5, 1, 2]], [41]) == final


# ---------------------------------------------------------------------------
# Mode names: the placeholder/grounding_tokens split, and the old names.
# ---------------------------------------------------------------------------



@pytest.mark.parametrize("mode", ["json_objects", "grounding_tokens"])
def test_every_documented_mode_resolves_to_itself(mode):
    from molmo3_vllm.serving import resolve_grounding_mode

    assert resolve_grounding_mode(mode) == mode


def test_no_mode_is_not_an_error():
    from molmo3_vllm.serving import resolve_grounding_mode

    assert resolve_grounding_mode(None) is None


def test_an_unknown_mode_raises_rather_than_being_ignored():
    from molmo3_vllm.serving import resolve_grounding_mode

    with pytest.raises(ValueError, match="unknown grounding mode 'structered'"):
        resolve_grounding_mode("structered")






# --- json_objects: named coordinate keys ---------------------------------------------------------





























# --- guided decoding must not reach the sampler ---------------------------------------------------

def test_json_objects_clears_a_response_format_before_it_reaches_the_sampler():
    """A grammar-masked sampler emits JSON, so the grounding tags never appear and pointing breaks."""
    request = FakeRequest(response_format={"type": "json_schema"})
    assert strip_response_format(request, "json_objects") is True
    assert request.response_format is None


def test_a_mode_that_does_not_build_its_own_document_keeps_response_format():
    request = FakeRequest(response_format={"type": "json_schema"})
    assert strip_response_format(request, "placeholder") is False
    assert request.response_format == {"type": "json_schema"}




def test_every_document_mode_strips_and_no_other_mode_does():
    from molmo3_vllm.serving import DOCUMENT_MODES, GROUNDING_MODES
    for mode in GROUNDING_MODES:
        request = FakeRequest(response_format={"type": "json_schema"})
        stripped = strip_response_format(request, mode)
        assert stripped is (mode in DOCUMENT_MODES), mode


def test_nothing_to_strip_when_the_client_sent_no_response_format():
    request = FakeRequest(response_format=None)
    assert strip_response_format(request, "json_objects") is False


# --- json_objects: each element carries its tag as `text`, and replay puts it back ------------------

# Recorded from the served v4.2 checkpoint for this exact generation
ORACLE_TAG = ('<points coords="<|PATCH_374|><|SUBPATCH_3|><|LOC_3|>1<|PATCH_32768|>">'
              'blue circle</points>')
ORACLE_TEXT = f"One {ORACLE_TAG}."
ORACLE_DOC = {
    "text": 'One <points id="1">blue circle</points>.',
    "multi_modal": [{
        "type": "points", "label": "blue circle", "grounding_id": 1, "text": ORACLE_TAG,
        "coordinates": [{"mm_ix": 0, "x": 488.69565217391306, "y": 147.01630434782606}]}],
}
























# --- an echoed document becomes the trained text before tokenization ----------------------------

def echoed(doc):
    return [{"role": "user", "content": "point at the circle"},
            {"role": "assistant", "content": json.dumps(doc)},
            {"role": "user", "content": "what colour is it?"}]


def test_an_echoed_document_becomes_the_text_the_model_emitted():
    messages = echoed(ORACLE_DOC)
    assert rewrite_echoed_groundings(messages) == 1
    assert messages[1]["content"] == ORACLE_TEXT


def test_a_document_with_no_groundings_still_loses_its_json_envelope():
    """Raw JSON braces in a prompt are out of distribution even when nothing was grounded."""
    messages = echoed({"text": "just words.", "multi_modal": []})
    assert rewrite_echoed_groundings(messages) == 1
    assert messages[1]["content"] == "just words."


def test_an_ordinary_assistant_turn_is_left_alone():
    messages = echoed(ORACLE_DOC)
    messages[1]["content"] = "It is blue."
    assert rewrite_echoed_groundings(messages) == 0
    assert messages[1]["content"] == "It is blue."




def test_json_that_is_not_one_of_our_documents_is_left_alone():
    messages = echoed(ORACLE_DOC)
    messages[1]["content"] = json.dumps({"some": "other json"})
    assert rewrite_echoed_groundings(messages) == 0


def test_an_echoed_element_without_text_is_refused():
    """Serving a prompt that differs from what the model emitted would quietly worsen the answer."""
    doc = {"text": '<seg id="1">cat</seg>', "multi_modal": [
        {"type": "segmentation", "grounding_id": 1, "masks": []}]}
    with pytest.raises(ValueError, match="no `text`"):
        rewrite_echoed_groundings(echoed(doc))


# --- a tag as the model emitted it, in the extended format ---------------------------------------



_TRIPLE = "<|POINT_PATCH|><|POINT_SUBPATCH|><|POINT_LOC|>"














# --- malformed extended prompts must not reach the engine ---------------------------------------
#
# `parse_extended_input_ids` raises inside `embed_input_ids`, which runs in the model runner's
# forward. A raise there is fatal to EngineCore -- observed live: one such request restarted the
# container and killed every request sharing it. So the text is checked before it is tokenized.

GOOD = '<points coords="<|PATCH_374|><|SUBPATCH_3|><|LOC_3|>1<|PATCH_32768|>">x</points>'


def test_a_well_formed_extended_prompt_passes():
    assert validate_extended_text(GOOD) is None


def test_the_end_of_points_index_is_the_checkpoints_own():
    """A directory converted with 4096 patches ends its lists at `<|PATCH_4096|>`."""
    from molmo3_vllm.serving import extended_patch_count

    assert extended_patch_count(_ExtConfig(n_patch=4096)) == 4096
    assert validate_extended_text("<|PATCH_4096|>", n_patch=4096) is None
    assert validate_extended_text("<|PATCH_4096|>") is not None, "a real patch with the default"


def test_text_with_no_extended_tokens_passes():
    assert validate_extended_text("just words, and a <|im_end|> too") is None


@pytest.mark.parametrize("token", ["POINT_PATCH", "POINT_SUBPATCH", "POINT_LOC", "SEG_MASK",
                                   "CENTER_PATCH", "CORRESPONDING_PATCH"])
def test_a_standard_grounding_token_is_refused(token):
    """It has no recorded selection, so it would raise inside forward and take down EngineCore."""
    problem = validate_extended_text(f"{GOOD} and a <|{token}|>")
    assert problem and f"<|{token}|>" in problem


def test_a_patch_with_no_subpatch_is_rejected():
    problem = validate_extended_text('<points coords="<|PATCH_374|>">x</points>')
    assert problem and "sub-patch" in problem


def test_a_patch_followed_by_another_patch_is_rejected():
    problem = validate_extended_text("<|PATCH_374|><|PATCH_12|><|SUBPATCH_1|><|LOC_1|>")
    assert problem and "sub-patch" in problem


def test_a_subpatch_without_a_patch_is_rejected():
    problem = validate_extended_text("<|SUBPATCH_3|><|LOC_3|>")
    assert problem and "sub-patch" in problem


def test_a_location_without_a_subpatch_is_rejected():
    problem = validate_extended_text("<|PATCH_374|><|LOC_3|>")
    assert problem and "location" in problem


def test_a_mask_is_accepted_only_after_its_anchor():
    assert validate_extended_text("<|PATCH_374|><|MASK|><|PATCH_32768|>") is None
    for text in ("<|MASK|>", "<|PATCH_374|><|SUBPATCH_1|><|MASK|>",
                 "<|CENTER_PATCH_374|><|MASK|>", "<|PATCH_32768|><|MASK|>"):
        problem = validate_extended_text(text)
        assert problem and "anchor" in problem, text


def test_the_end_of_points_marker_stands_alone():
    """`<|PATCH_32768|>` closes a list and takes no sub-patch, so it must not be flagged."""
    assert validate_extended_text("<|PATCH_32768|>") is None
    assert validate_extended_text(GOOD) is None


def test_a_trailing_patch_at_the_very_end_is_rejected():
    problem = validate_extended_text("some text <|PATCH_374|>")
    assert problem and "sub-patch" in problem


def test_a_box_center_validates_like_a_patch():
    assert validate_extended_text("<|CENTER_PATCH_374|><|SUBPATCH_3|><|LOC_3|>") is None
    assert validate_extended_text("<|CENTER_PATCH_32768|>") is None, "a direct-format list's end"
    problem = validate_extended_text("<|CENTER_PATCH_374|><|LOC_3|>")
    assert problem and "sub-patch" in problem


def test_a_box_center_is_refused_on_a_checkpoint_without_the_family():
    """There it would tokenize as plain text, and the box would quietly lose its center."""
    problem = validate_extended_text("<|CENTER_PATCH_374|><|SUBPATCH_3|><|LOC_3|>",
                                     center_patch=False)
    assert problem and "re-convert" in problem
    assert validate_extended_text(GOOD, center_patch=False) is None


class ExtendedConfig:
    """The token layout `parse_extended_input_ids` reads, with small ranges for legibility."""
    extended_token_layout = {"PATCH": (1000, 5), "SUBPATCH": (2000, 4),
                             "LOC": (3000, 16), "MASK": (4000, 1)}
    point_patch_id = 10
    point_subpatch_id = 11
    point_loc_id = 12
    seg_mask_id = 13


def test_a_malformed_prompt_is_survivable_when_it_reaches_the_engine():
    """Belt and braces: validation is the gate, but a raise in the forward kills EngineCore.

    Non-strict parsing still rewrites every extended id to its base id -- which it must, or the
    embedding lookup runs off the end of the matrix and takes the engine down a different way --
    and simply returns no register rows. The answer is worse; the server lives.
    """
    config = ExtendedConfig()
    lone_patch = [5, 1002, 7]          # an extended patch with no sub-patch or location

    with pytest.raises(ValueError):
        parse_extended_input_ids(lone_patch, config)

    base_ids, rows = parse_extended_input_ids(lone_patch, config, strict=False)
    assert base_ids == [5, config.point_patch_id, 7], "the extended id must still be rewritten"
    assert rows == [], "nothing structural survived, so there is nothing to seed"


def test_non_strict_parsing_still_recovers_whole_points():
    config = ExtendedConfig()
    # One good triple, then a dangling patch. 1004 would be the end-of-points marker (index 4 of
    # 5 slots), which is legitimately standalone -- 1003 is an ordinary patch and so is dangling.
    ids = [1002, 2001, 3003, 9, 1003]
    base_ids, rows = parse_extended_input_ids(ids, config, strict=False)
    assert base_ids == [config.point_patch_id, config.point_subpatch_id, config.point_loc_id,
                        9, config.point_patch_id]
    assert len(rows) == 3, "the complete point still seeds all three of its offsets"


def test_a_mask_in_a_prompt_is_survivable_too():
    """A mask with no anchor patch before it is malformed."""
    config = ExtendedConfig()
    with pytest.raises(ValueError):
        parse_extended_input_ids([4000], config)
    base_ids, rows = parse_extended_input_ids([4000], config, strict=False)
    assert base_ids == [config.seg_mask_id] and rows == []


# --- message_texts: the screen has to see multimodal content too ---------------------------------

def test_message_texts_reads_a_bare_string():
    from molmo3_vllm.serving import message_texts
    assert message_texts("hello") == ["hello"]


def test_message_texts_reads_the_text_parts_of_a_multimodal_turn():
    from molmo3_vllm.serving import message_texts
    content = [{"type": "image_url", "image_url": {"url": "data:image/png;base64,AA"}},
               {"type": "text", "text": "what is at <|SUBPATCH_2|>?"}]
    assert message_texts(content) == ["what is at <|SUBPATCH_2|>?"]


def test_message_texts_reads_parts_that_are_objects_rather_than_dicts():
    from molmo3_vllm.serving import message_texts

    class Part:
        def __init__(self, text=None):
            self.text = text

    assert message_texts([Part(), Part("a point")]) == ["a point"]


def test_message_texts_ignores_a_shape_that_carries_no_parts():
    """A dict would otherwise be walked as a sequence, yielding its keys as though they were text."""
    from molmo3_vllm.serving import message_texts
    assert message_texts({"text": "hi there"}) == []
    assert message_texts(None) == []
    assert message_texts(7) == []


def test_a_malformed_token_in_a_multimodal_turn_is_found():
    """The regression: only the bare-string case used to be screened."""
    from molmo3_vllm.serving import message_texts, validate_extended_text
    content = [{"type": "image_url", "image_url": {"url": "x"}},
               {"type": "text", "text": "what is at <|SUBPATCH_2|> here?"}]
    problems = [validate_extended_text(t) for t in message_texts(content)]
    assert any(problems), "a malformed extended token in a text part must be reported"


# --- phase 4: level 0, streaming the text of a json_objects document ----------------------------
#
# The property that matters is that the deltas concatenate to exactly the document the
# non-streaming path would have sent. A client must not be able to tell which route it took.

DOC = ('{"text": "One <points id=\\"1\\">television</points> here.", '
       '"multi_modal": [{"coordinates": []}], "type": "text"}')


def test_the_first_delta_opens_the_document():
    stream = JsonObjectsStream()
    assert stream.feed("One ") == '{"text": "One '


def test_later_deltas_do_not_reopen_it():
    stream = JsonObjectsStream()
    stream.feed("One ")
    assert stream.feed("more") == "more"


def test_deltas_concatenate_to_the_whole_document():
    stream = JsonObjectsStream()
    out = [stream.feed("One "), stream.feed('<points id="1">television</points>'),
           stream.feed(" here."), stream.finish(DOC)]
    assert "".join(out) == DOC


def test_text_is_escaped_the_way_json_dumps_escapes_it():
    """The client concatenates deltas into one document, so the escaping has to match exactly."""
    stream = JsonObjectsStream()
    quoted = 'a "quoted" word\nand a newline'
    assert stream.feed(quoted) == '{"text": "' + json.dumps(quoted)[1:-1]


def test_a_response_with_no_text_still_sends_the_whole_document():
    stream = JsonObjectsStream()
    assert stream.finish(DOC) == DOC


def test_nothing_is_sent_for_an_empty_fragment():
    stream = JsonObjectsStream()
    assert stream.feed("") == ""
    assert stream.finish(DOC) == DOC


def test_a_stream_that_diverged_still_ends_with_a_valid_document():
    """A delta cannot be retracted, so a mismatch must not leave broken JSON on the wire."""
    stream = JsonObjectsStream()
    stream.feed("text that the final document does not start with")
    tail = stream.finish(DOC)
    whole = '{"text": "text that the final document does not start with' + tail
    parsed = json.loads(whole)
    assert "multi_modal" in parsed, "the document must still parse"


def test_the_divergence_is_reported(capsys):
    stream = JsonObjectsStream()
    stream.feed("diverged")
    stream.finish(DOC)
    assert "diverge" in capsys.readouterr().out.lower()


# --- phase 4: the streamed text must read like the finished document ----------------------------

def test_a_completed_element_becomes_its_marker():
    """The collapser emits a placeholder per closed tag; the document names it by id."""
    text, next_id = name_groundings_in_stream(
        "One <|PLACEHOLDER|> here.", [{"type": "points", "label": "television"}], 1)
    assert text == 'One <points id="1">television</points> here.'
    assert next_id == 2


def test_ids_keep_counting_across_chunks():
    first, next_id = name_groundings_in_stream(
        "a <|PLACEHOLDER|>", [{"type": "points", "label": "x"}], 1)
    second, next_id = name_groundings_in_stream(
        " and <|PLACEHOLDER|>", [{"type": "points", "label": "y"}], next_id)
    assert first + second == 'a <points id="1">x</points> and <points id="2">y</points>'
    assert next_id == 3


def test_text_with_no_placeholder_passes_through():
    text, next_id = name_groundings_in_stream("just prose", [], 4)
    assert text == "just prose" and next_id == 4


def test_a_label_less_element_still_gets_its_marker():
    text, _ = name_groundings_in_stream(
        "<|PLACEHOLDER|>", [{"type": "segmentation", "label": None}], 1)
    assert text == '<seg id="1"></seg>'


def test_a_placeholder_with_no_element_is_left_alone():
    """Counts disagreeing means the pairing is unknown; inventing an id would mislabel it."""
    text, next_id = name_groundings_in_stream("a <|PLACEHOLDER|> b", [], 1)
    assert text == "a <|PLACEHOLDER|> b" and next_id == 1




@pytest.mark.parametrize("mode", ["json", "text", "placeholder", "structured",
                                  "grounding_tokens_normalized"])
def test_the_internal_modes_are_not_served(mode):
    from molmo3_vllm.serving import resolve_grounding_mode

    with pytest.raises(ValueError, match="unknown grounding mode"):
        resolve_grounding_mode(mode)


def test_an_echoed_documents_tokens_win_over_its_text_and_elements():
    """`tokens` is the turn as generated, so it replays even a tag that never became an element."""
    tokens = ('<box3d coords="<|PATCH_50|><|SUBPATCH_1|><|LOC_3|>1 1 2.23<|PATCH_32768|>">'
              'chair</box3d>')
    messages = echoed({**ORACLE_DOC, "text": "edited by the client", "tokens": tokens})
    assert rewrite_echoed_groundings(messages) == 1
    assert messages[1]["content"] == tokens


def test_echoed_tokens_need_no_element_text():
    doc = {"text": '<seg id="1">cat</seg>', "tokens": "a cat", "multi_modal": [
        {"type": "segmentation", "grounding_id": 1, "masks": []}]}
    messages = echoed(doc)
    assert rewrite_echoed_groundings(messages) == 1
    assert messages[1]["content"] == "a cat"
