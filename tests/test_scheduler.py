"""The multimodal-item coverage arithmetic behind `molmo3_vllm/scheduler.py`.

Numbers come from the scheduler dump of a real failure: five requests sitting at
`num_computed_tokens == start_pos == 3` with a 766-token image block, and a 4096-token budget split
`1005, 775, 775, 775, 756`. The 756 share is the one that split the image, and it is the case
upstream's `num_computed_tokens < start_pos` precondition lets through.
"""

from types import SimpleNamespace

from molmo3_vllm.scheduler import clamp_to_whole_items

IMAGE_START = 3
IMAGE_LEN = 766  # 23x24 high-res + 14x15 low-res + 4 delimiters


def feature(offset, length):
    return SimpleNamespace(mm_position=SimpleNamespace(offset=offset, length=length))


def one_image():
    return [feature(IMAGE_START, IMAGE_LEN)]


def test_full_coverage_is_left_alone():
    for scheduled in (IMAGE_LEN, IMAGE_LEN + 100, 1005):
        assert clamp_to_whole_items(one_image(), IMAGE_START, scheduled) is None


def test_sitting_on_the_boundary_defers():
    # The reproduced failure: 756 < 766, and the request already starts at the image.
    assert clamp_to_whole_items(one_image(), IMAGE_START, 756) == 0


def test_before_the_image_stops_short_of_it():
    # What upstream already does, and the patch must not change.
    assert clamp_to_whole_items(one_image(), 0, 500) == IMAGE_START


def test_item_not_reached_this_step():
    assert clamp_to_whole_items(one_image(), 0, IMAGE_START) is None


def test_item_finished_earlier():
    assert clamp_to_whole_items(one_image(), IMAGE_START + IMAGE_LEN, 1) is None


def test_second_image_is_the_one_clamped():
    second = IMAGE_START + IMAGE_LEN + 20
    features = [feature(IMAGE_START, IMAGE_LEN), feature(second, IMAGE_LEN)]
    # Covers the first image and half the second.
    scheduled = second + IMAGE_LEN // 2 - IMAGE_START
    assert clamp_to_whole_items(features, IMAGE_START, scheduled) == second - IMAGE_START


def test_eagle_shift_is_applied():
    assert clamp_to_whole_items(one_image(), 0, 500, shift_computed_tokens=1) == IMAGE_START - 1


def test_no_multimodal_items():
    assert clamp_to_whole_items([], 0, 500) is None
    assert clamp_to_whole_items(None, 0, 500) is None


# ── against vLLM's real scheduler method ──────────────────────────────────────────────────────
# `_try_schedule_encoder_inputs` only touches four attributes on `self` and a handful on the
# request, so it can be driven directly with fakes -- no engine, no GPU, no model. This is what
# demonstrates the fix: the workload-level trigger needs the token budget to bind at the exact step
# a request is parked on an item boundary, which is rare enough that repeated runs of the command
# that originally crashed do not reproduce it.

def _fake_request():
    pos = SimpleNamespace(
        offset=IMAGE_START, length=IMAGE_LEN, is_embed=None,
        get_num_embeds=lambda: 725,
        get_embeds_indices_in_range=lambda a, b: (a, b),
    )
    return SimpleNamespace(
        has_encoder_inputs=True, request_id="r0",
        mm_features=[SimpleNamespace(mm_position=pos, identifier="img0", modality="image")])


def _fake_scheduler():
    return SimpleNamespace(
        scheduler_config=SimpleNamespace(disable_chunked_mm_input=True),
        is_encoder_decoder=False,
        ec_connector=None,
        encoder_cache_manager=SimpleNamespace(
            check_and_update_cache=lambda request, i: False,
            can_allocate=lambda request, i, budget, n: True))


def test_real_scheduler_method_defers_instead_of_splitting():
    try:
        from vllm.v1.core.sched.scheduler import Scheduler
    except ImportError:
        return  # vLLM is GPU-side only; the arithmetic tests above still run everywhere

    from molmo3_vllm.scheduler import install

    unpatched = Scheduler._try_schedule_encoder_inputs
    install()
    patched = Scheduler._try_schedule_encoder_inputs
    assert patched is not unpatched

    def scheduled(fn, num_computed, num_new):
        return fn(_fake_scheduler(), _fake_request(), num_computed, num_new, 100_000, 0)[1]

    # The recorded failure: parked at the boundary, handed a share 10 tokens short of the image.
    assert scheduled(unpatched, IMAGE_START, 756) == 756   # upstream splits it
    assert scheduled(patched, IMAGE_START, 756) == 0       # we defer to a step with room

    # Everything else is untouched.
    for num_computed, num_new in ((0, 500), (0, 900), (IMAGE_START, 800)):
        assert scheduled(patched, num_computed, num_new) == scheduled(unpatched, num_computed, num_new)
