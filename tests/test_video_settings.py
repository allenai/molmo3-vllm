"""A request's `max_frames` / `max_fps` must decide both the frames a video shows and the times
its prompt prints, whichever loader sampled it."""
import json
import os
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("vllm")

from molmo3_vllm.processing import (  # noqa: E402
    Molmo3MultiModalProcessor, Molmo3ProcessingInfo, _processor_config, uniform_frame_indices,
)

MODEL = os.environ.get("MOLMO3_TEST_MODEL", "allenai/Molmo3-4B")
N_FRAMES, FPS = 200, 10.0   # 20 s, every frame decoded, as vLLM's generic loaders hand it over


@pytest.fixture
def checkpoint(tmp_path):
    """The checkpoint's processor and tokenizer files, with 128 frames at up to 2 fps."""
    from huggingface_hub import snapshot_download
    source = Path(snapshot_download(MODEL, allow_patterns=["*.json", "*.jinja"]))
    for name in os.listdir(source):
        shutil.copy(source / name, tmp_path / name)
    path = tmp_path / "processor_config.json"
    config = json.loads(path.read_text())
    config["video_processor"].update(num_frames=128, max_fps=2.0)
    path.write_text(json.dumps(config))
    _processor_config.cache_clear()
    yield str(tmp_path)
    _processor_config.cache_clear()


def processor(checkpoint):
    info = object.__new__(Molmo3ProcessingInfo)
    info.ctx = SimpleNamespace(model_config=SimpleNamespace(model=checkpoint))
    info.get_hf_config = lambda: SimpleNamespace(
        frame_start_token_id=1, frame_end_token_id=2, image_patch_id=3)
    proc = object.__new__(Molmo3MultiModalProcessor)
    proc.info = info
    return proc


def video(do_sample_frames=True):
    metadata = dict(fps=FPS, total_num_frames=N_FRAMES, frames_indices=list(range(N_FRAMES)),
                    do_sample_frames=do_sample_frames)
    return np.zeros((N_FRAMES, 14, 14, 3), np.uint8), metadata


@pytest.mark.parametrize("kwargs", [{"max_frames": 8}, {"max_fps": 0.5}])
def test_request_settings_sample_frames_and_times_alike(checkpoint, kwargs):
    proc = processor(checkpoint)
    frames, metadata = video()
    out = proc._process_videos([(frames, metadata)], kwargs)
    # What `_get_prompt_updates` prints into the prompt for the same request
    _, timestamps = proc.info.video_frame_plan(metadata, kwargs)
    shown = int(out["video_num_crops"][0])
    settings = proc.info.get_settings(**kwargs)
    expected = uniform_frame_indices(N_FRAMES, FPS, settings["max_frames"], settings["max_fps"])
    assert shown == len(expected) < 40   # 40 is what the checkpoint's settings sample
    assert len(timestamps) == shown
    np.testing.assert_allclose(out["video_timestamps"].numpy(), expected / FPS, rtol=1e-6)
    np.testing.assert_allclose(timestamps, expected / FPS)


def test_unset_do_sample_frames_follows_the_loader(checkpoint):
    proc = processor(checkpoint)
    frames, metadata = video(do_sample_frames=True)
    kwargs = {"do_sample_frames": None}
    out = proc._process_videos([(frames, metadata)], kwargs)
    # Sampled, as the prompt's times are: the request did not turn sampling off
    assert int(out["video_num_crops"][0]) == 40
    assert len(proc.info.video_frame_plan(metadata, kwargs)[1]) == 40


def test_request_settings_reach_the_molmo3_loader(checkpoint):
    from molmo3_vllm.model import VIDEO_LOADER_KEY, _request_video_loader_kwargs

    request = SimpleNamespace(mm_processor_kwargs={"max_frames": 16},
                              media_io_kwargs={"image": {"x": 1}, "video": {"y": 2}})
    media = _request_video_loader_kwargs(request, checkpoint)
    assert media["video"][VIDEO_LOADER_KEY] == {"max_frames": 16, "max_fps": 2.0}
    assert media["image"] == {"x": 1} and media["video"]["y"] == 2

    assert _request_video_loader_kwargs(SimpleNamespace(mm_processor_kwargs=None), checkpoint) is None
    assert _request_video_loader_kwargs(
        SimpleNamespace(mm_processor_kwargs={"max_crops": 2}), checkpoint) is None
    # The request's own loader kwargs win
    request = SimpleNamespace(mm_processor_kwargs={"max_frames": 16},
                              media_io_kwargs={"video": {VIDEO_LOADER_KEY: {"max_frames": 4}}})
    assert _request_video_loader_kwargs(request, checkpoint)["video"][VIDEO_LOADER_KEY] == {
        "max_frames": 4, "max_fps": 2.0}


def test_deployment_settings_reach_the_molmo3_loader(checkpoint):
    from molmo3_vllm.model import VIDEO_LOADER_KEY, _request_video_loader_kwargs

    # `--mm-processor-kwargs '{"max_fps": 1}'` sits between the checkpoint's and the request's
    config = SimpleNamespace(model=checkpoint,
                             multimodal_config=SimpleNamespace(mm_processor_kwargs={"max_fps": 1.0}))
    request = SimpleNamespace(mm_processor_kwargs={"max_frames": 16})
    assert _request_video_loader_kwargs(request, config)["video"][VIDEO_LOADER_KEY] == {
        "max_frames": 16, "max_fps": 1.0}
