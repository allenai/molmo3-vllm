"""Checkpoint weight names map onto the layout the vLLM model loads."""
from pathlib import Path

from molmo3_vllm.weights import checkpoint_name

DATA = Path(__file__).parent / "data"


def test_every_checkpoint_weight_maps_to_a_name_the_model_loads():
    names = (DATA / "molmo3_hf_weight_names.txt").read_text().split()
    expected = (DATA / "mapped_weight_names.txt").read_text().split()
    assert len(names) == len(expected) == 733
    assert sorted(checkpoint_name(n) for n in names) == sorted(expected)


def test_names_outside_the_moved_modules_are_unchanged():
    for name in ("lm_head.weight", "model.transformer.wte.embedding", "model.patch_q.weight",
                 "model.transformer.ln_f.weight"):
        assert checkpoint_name(name) == name
