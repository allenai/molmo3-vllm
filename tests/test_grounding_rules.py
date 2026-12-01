"""Decoding rules native Molmo3 applies that the vLLM grounding head has to reproduce."""
from types import SimpleNamespace

import torch

from molmo3_vllm.grounding import SMALL_VALUE, Molmo3GroundingHead

PATCH, SUBPATCH, LOC, MASK, CENTER = 10, 11, 12, 13, 14


def _head():
    config = SimpleNamespace(point_patch_id=PATCH, point_subpatch_id=SUBPATCH, point_loc_id=LOC,
                             seg_mask_id=MASK, center_point_id=CENTER)
    return SimpleNamespace(config=config, grounding_token_ids=[PATCH, SUBPATCH, LOC, MASK, CENTER])


def test_a_center_point_cannot_be_followed_by_another_center():
    logits = torch.zeros(20)
    Molmo3GroundingHead.constrain(_head(), LOC, logits, False, forbid_center=True)
    assert logits[CENTER] == SMALL_VALUE
    assert logits[PATCH] == 0, "the next box's anchor is still allowed"


def test_an_anchor_point_leaves_the_center_allowed():
    logits = torch.zeros(20)
    Molmo3GroundingHead.constrain(_head(), LOC, logits, False, forbid_center=False)
    assert (logits == 0).all()
