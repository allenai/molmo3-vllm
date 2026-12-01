import pytest
import torch

from molmo3_vllm.state import Molmo3CpuImageStore

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


@cuda
def test_non_blocking_write_reads_back():
    store = Molmo3CpuImageStore(layout=None)
    # Large enough that the copy is still in flight when the host reads, if nothing waits for it
    first = {"a": torch.randn(4096, 1024, device="cuda"), "b": torch.arange(8, device="cuda")}
    handle = store.append(None, None, first)
    assert handle["a"].is_pinned()
    assert torch.equal(store.read_row(handle, "a", (17, 3)).cpu(), first["a"][17, 3].cpu())
    assert torch.equal(store.read(handle, "b").cpu(), first["b"].cpu())

    second = {"a": torch.randn(16, 1024, device="cuda"), "b": torch.arange(8, 10, device="cuda")}
    handle = store.append(handle, None, second)
    assert torch.equal(store.read(handle, "a").cpu(), torch.cat([first["a"], second["a"]]).cpu())
    assert store.read(handle, "b").tolist() == list(range(10))
