"""Round-tripping per-image crop metadata through the payload channel.

The channel gives one tensor per key per request and CONCAT_DIM0-accumulates across steps, so the
per-image pieces are packed and tagged rather than stacked. What the tests below pin down is that
tagging, because it is what lets a forward emit only the images it saw:

  * several images in one emission, including *ragged* `vit_patch_mapping` widths, which is why the
    mapping is flattened rather than stacked;
  * images spread over two emissions, concatenated the way the output processor concatenates them;
  * a re-primed request re-emitting ids already sent, where the last entry for an id must win.

Needs torch (the packer builds tensors) but no GPU and no engine.
"""

import pytest

torch = pytest.importorskip("torch")

from molmo3_vllm.grounding import (  # noqa: E402
    CROP_PAYLOAD_KEYS,
    crop_metadata_from_payload,
    pack_crop_metadata,
)


def meta(width, height, pooling_rows, rows, cols, seed=0):
    """One image's crop metadata, with recognisable values so a mix-up is visible."""
    return dict(
        image_size=torch.tensor([width, height], dtype=torch.int32),
        resized_size=torch.tensor([cols * 14, rows * 14], dtype=torch.int32),
        token_pooling=torch.arange(
            seed, seed + pooling_rows * 4, dtype=torch.int32).reshape(pooling_rows, 4),
        vit_patch_mapping=torch.arange(
            seed, seed + rows * cols, dtype=torch.int32).reshape(rows, cols),
    )


class Payload:
    """The `.get(key)` surface `crop_metadata_from_payload` reads."""

    def __init__(self, tensors):
        self.tensors = tensors

    def get(self, key, default=None):
        return self.tensors.get(key, default)


def emit(*packed):
    """Concatenate packed dicts the way the output processor accumulates across steps."""
    return Payload({
        f"crop_{key}": torch.cat([p[key] for p in packed], dim=0)
        for key in CROP_PAYLOAD_KEYS
    })


def assert_matches(got, want):
    assert tuple(got["image_size"]) == tuple(int(v) for v in want["image_size"])
    assert tuple(got["resized_size"]) == tuple(int(v) for v in want["resized_size"])
    assert torch.equal(torch.as_tensor(got["token_pooling"]), want["token_pooling"])
    assert torch.equal(torch.as_tensor(got["vit_patch_mapping"]), want["vit_patch_mapping"])


def test_single_image_round_trips_as_a_one_element_list():
    m = meta(640, 426, pooling_rows=5, rows=3, cols=4)
    got = crop_metadata_from_payload(emit(pack_crop_metadata([m])))
    assert len(got) == 1
    assert_matches(got[0], m)


def test_several_images_with_ragged_mapping_widths():
    """Different aspect ratios give different mapping widths, which is why it cannot be stacked."""
    metas = [
        meta(640, 426, pooling_rows=5, rows=3, cols=4, seed=0),
        meta(586, 640, pooling_rows=7, rows=4, cols=2, seed=100),
        meta(800, 200, pooling_rows=3, rows=2, cols=9, seed=200),
    ]
    got = crop_metadata_from_payload(emit(pack_crop_metadata(metas)))
    assert len(got) == 3
    for g, w in zip(got, metas):
        assert_matches(g, w)


def test_images_spread_over_two_emissions():
    """A chunk boundary between images: each forward emits only what it saw."""
    metas = [
        meta(640, 426, pooling_rows=5, rows=3, cols=4, seed=0),
        meta(586, 640, pooling_rows=7, rows=4, cols=2, seed=100),
        meta(800, 200, pooling_rows=3, rows=2, cols=9, seed=200),
    ]
    payload = emit(
        pack_crop_metadata(metas[:2], image_ids=[0, 1]),
        pack_crop_metadata(metas[2:], image_ids=[2]),
    )
    got = crop_metadata_from_payload(payload)
    assert len(got) == 3
    for g, w in zip(got, metas):
        assert_matches(g, w)


def test_a_reprimed_request_reemits_and_the_last_copy_wins():
    """Preemption re-runs the prefill, so ids already sent arrive again."""
    metas = [
        meta(640, 426, pooling_rows=5, rows=3, cols=4, seed=0),
        meta(586, 640, pooling_rows=7, rows=4, cols=2, seed=100),
    ]
    payload = emit(pack_crop_metadata(metas), pack_crop_metadata(metas))
    got = crop_metadata_from_payload(payload)
    assert len(got) == 2
    for g, w in zip(got, metas):
        assert_matches(g, w)


def test_a_partial_reprime_still_resolves_every_image():
    """Only some ids re-emitted: the survivors come from the first emission."""
    metas = [
        meta(640, 426, pooling_rows=5, rows=3, cols=4, seed=0),
        meta(586, 640, pooling_rows=7, rows=4, cols=2, seed=100),
    ]
    payload = emit(pack_crop_metadata(metas), pack_crop_metadata(metas[:1], image_ids=[0]))
    got = crop_metadata_from_payload(payload)
    assert len(got) == 2
    for g, w in zip(got, metas):
        assert_matches(g, w)


def test_a_missing_image_is_an_error_not_a_silent_shift():
    """Ids 0 and 2 with no 1: decoding the rest against the wrong grids is the failure to avoid."""
    metas = [meta(640, 426, 5, 3, 4, seed=0), meta(800, 200, 3, 2, 9, seed=200)]
    payload = emit(pack_crop_metadata(metas, image_ids=[0, 2]))
    with pytest.raises(ValueError, match="expected 0"):
        crop_metadata_from_payload(payload)


def test_absent_metadata_is_none_rather_than_an_error():
    assert crop_metadata_from_payload(Payload({})) is None
    assert crop_metadata_from_payload(None) is None


def test_mismatched_ids_and_splits_are_rejected():
    m = meta(640, 426, 5, 3, 4)
    packed = pack_crop_metadata([m])
    packed["image_ids"] = torch.tensor([0, 1], dtype=torch.int32)
    with pytest.raises(ValueError, match="image id"):
        crop_metadata_from_payload(emit(packed))
