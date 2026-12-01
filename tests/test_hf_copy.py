"""The copied HF code in `molmo3_vllm/hf` matches an installed molmo3-hf."""
import importlib.util
from pathlib import Path

import pytest

FILES = ("configuration_molmo3.py", "modeling_molmo3.py", "processing_molmo3.py")


@pytest.mark.parametrize("name", FILES)
def test_copy_matches_molmo3_hf(name):
    spec = importlib.util.find_spec("molmo3_hf")
    if spec is None:
        pytest.skip("molmo3-hf is not installed")
    ours = Path(__file__).parent.parent / "molmo3_vllm" / "hf" / name
    theirs = Path(spec.origin).parent / name
    assert ours.read_text() == theirs.read_text(), f"molmo3_vllm/hf/{name} differs from molmo3-hf's"
