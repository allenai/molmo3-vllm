from types import SimpleNamespace

from molmo3_vllm.serving import mixes_images_and_video


def test_mixes_images_and_video():
    img = {"type": "image_url", "image_url": {"url": "x"}}
    vid = {"type": "video_url", "video_url": {"url": "y"}}
    text = {"type": "text", "text": "hi"}
    assert not mixes_images_and_video([{"role": "user", "content": [img, img, text]}])
    assert not mixes_images_and_video([{"role": "user", "content": [vid, text]}])
    assert not mixes_images_and_video([{"role": "user", "content": "plain"}])
    assert not mixes_images_and_video(None)
    # Across turns, and with parsed (attribute-style) parts.
    assert mixes_images_and_video([{"role": "user", "content": [img]},
                                   {"role": "user", "content": [vid]}])
    parsed = SimpleNamespace(content=[SimpleNamespace(type="image_url"), SimpleNamespace(type="video_url")])
    assert mixes_images_and_video([parsed])
