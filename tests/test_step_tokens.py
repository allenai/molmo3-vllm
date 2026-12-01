import torch

from molmo3_vllm.step_tokens import StepTokens

IMG = 7


def is_image(ids):
    return ids == IMG


def test_matches_per_request_reads():
    # Two prefill spans (one with image rows) and two decode spans, plus cudagraph padding
    ids = torch.tensor([1, IMG, IMG, 2, 3, 4, 5, 6, IMG, 0, 0])
    positions = torch.tensor([0, 1, 2, 3, 40, 41, 9, 17, 5, 0, 0])
    spans = [(0, 4), (4, 6), (6, 7), (7, 9)]
    step = StepTokens(ids, positions, spans, is_image)
    for start, end in spans:
        row_ids, row_pos = ids[start:end], positions[start:end]
        mask = is_image(row_ids)
        assert step.token(end - 1) == int(row_ids[-1])
        assert step.position(start) == int(row_pos[0])
        assert step.position(end - 1) == int(row_pos[-1])
        assert step.has_image(start, end) == bool(mask.any())
        expected = int(row_pos[mask].min()) if mask.any() else None
        assert step.min_image_position(start, end) == expected
        assert step.device_image_offsets(start, end).tolist() == \
            torch.nonzero(mask, as_tuple=True)[0].tolist()
        assert step.image_offsets(start, end).tolist() == \
            torch.nonzero(mask, as_tuple=True)[0].tolist()
        expected = int(row_pos[mask].max()) if mask.any() else None
        assert step.max_image_position(start, end) == expected


def test_no_positions_and_no_images():
    ids = torch.tensor([1, 2, 3])
    step = StepTokens(ids, None, [(0, 1), (1, 2), (2, 3)], is_image)
    assert step.positions is None
    assert step.token(2) == 3
    assert not step.has_image(0, 3)
    assert step.min_image_position(0, 3) is None
    assert step.max_image_position(0, 3) is None
    assert step.device_image_offsets(0, 3).tolist() == []
