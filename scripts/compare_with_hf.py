"""Compare a running molmo3-vllm server against transformers' Molmo3 on the same prompts, greedy.

    vllm-omni serve allenai/Molmo3-4B --omni --gpu-memory-utilization 0.5 ...
    python scripts/compare_with_hf.py allenai/Molmo3-4B --url http://127.0.0.1:8000

transformers' answers are turned into documents with `molmo3_vllm.document`, as the server's are.

Both sides run bf16 (or both fp32) with different kernels, so long answers can drift apart on near-tied tokens;
the report gives where the text first differs and, when it matches, how far the elements are apart.
"""
import argparse
import base64
import io
import json
import os
import tempfile
import urllib.request

import numpy as np
import torch
from PIL import Image

from transformers import AutoModelForImageTextToText
from transformers.video_utils import VideoMetadata

from molmo3_vllm.document import decode_text, image_layout, load_processor, rle_to_mask, video_layout
from molmo3_vllm.processing import load_video

IMAGE_URL = "https://raw.githubusercontent.com/scikit-image/scikit-image/v0.19.3/skimage/data/{}"
IMAGES = {"astronaut": "astronaut.png", "cat": "chelsea.png", "coffee": "coffee.png",
          "rocket": "rocket.jpg"}
GIVEN = {"type": "points", "coordinates": [
    {"mm_ix": 0, "x_norm": x, "y_norm": y} for x, y in [(0.4, 0.25), (0.9, 0.2), (0.4, 0.9)]]}

# name -> (images or "video", user turns, max_tokens); a turn is text, or a list of text / GIVEN
CASES = {
    "caption": (["astronaut"], ["Describe this image."], 256),
    "pointing": (["coffee"], ["Point to the spoon."], 128),
    "counting": (["astronaut"], ["How many patches are on the suit? Point to them."], 256),
    "segmentation": (["cat"], ["Cut out the cat."], 128),
    "multi_image_pointing": (["cat", "coffee"], ["Point to the cat's eyes and the cup."], 256),
    "input_points_depth": (["astronaut"], [["How far are these points from the camera? ", GIVEN]], 128),
    "multi_turn": (["cat"], ["Cut out the cat.", "Now point to its nose."], 128),
    "box3d": (["coffee"], ["Find the 3D boxes for cup."], 192),
    "video_pointing": ("video", ["Point to the towers."], 256),
    "video_tracking": ("video", ["Track the rocket."], 512),
    "video_box3d_track": ("video", ["Build 3D boxes for rocket and track them."], 512),
}


def load_image(name, cache_dir):
    path = os.path.join(cache_dir, IMAGES[name])
    if not os.path.exists(path):
        with urllib.request.urlopen(IMAGE_URL.format(IMAGES[name])) as r:
            data = r.read()
        with open(path, "wb") as f:
            f.write(data)
    return Image.open(path).convert("RGB")


def pan_video(image, path, seconds=10, fps=2):
    """A left-to-right pan across `image`, written to `path` as an mp4; returns the path."""
    from torchcodec.encoders import VideoEncoder
    img = np.asarray(image.resize((image.width * 2, image.height * 2)))
    h, w = img.shape[:2]
    fw, fh = (w // 2) // 2 * 2, (h * 3 // 4) // 2 * 2
    n = seconds * fps
    frames = [img[(h - fh) // 2:(h - fh) // 2 + fh, int((w - fw) * i / (n - 1)):][:, :fw] for i in range(n)]
    frames = torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2).contiguous()
    VideoEncoder(frames, frame_rate=fps).to_file(path, crf=0)
    return path


def data_uri(image):
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def run_hf(model, processor, images, video, turns, max_tokens):
    """Each turn's decoded document, the model's previous answers carried as assistant turns."""
    if video is not None:
        size = video["frames"].shape[2], video["frames"].shape[1]
        layout = video_layout(processor, size, video["timestamps"])
        # At fps 1, a frame's index is its time
        metadata = VideoMetadata(total_num_frames=len(video["timestamps"]), fps=1.0,
                                 frames_indices=[float(t) for t in video["timestamps"]])
        media = dict(videos=[video["frames"]], video_metadata=[metadata], do_sample_frames=False)
    else:
        layout = image_layout(processor, [im.size for im in images], processor.image_processor.max_crops)
        media = dict(images=images)
    messages, grounding, docs = [], [], []
    for turn in turns:
        items = [{"type": "image"} for _ in images or []] if not messages else []
        if video is not None and not messages:
            items = [{"type": "video"}]
        for part in ([turn] if isinstance(turn, str) else turn):
            items.append({"type": "text", "text": part} if isinstance(part, str) else part)
            if not isinstance(part, str):
                grounding.append(part)
        messages.append({"role": "user", "content": items})
        prompt = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        inputs = processor(text=[prompt], grounding=[list(grounding)], return_tensors="pt", **media).to("cuda")
        with torch.inference_mode():
            out = model.generate(**inputs, max_new_tokens=max_tokens, do_sample=False,
                                 return_dict_in_generate=True)
        ids = out.sequences[0, inputs["input_ids"].shape[1]:]
        answer = processor.parse_response(ids, prefix=inputs["input_ids"][0], grounding=out.grounding[0])
        g = out.grounding[0]
        docs.append(decode_text(
            processor, answer["content"], layout, point_ids=[t.tolist() for t in g.point_indices],
            mask_anchors=[int(a) for a in g.mask_indices or []], mask_scores=list(g.mask_scores or []),
            no_point=None if g.grounding_end_prob is None else float(g.grounding_end_prob)))
        messages.append({"role": "assistant", "content": answer["content"]})
        if answer.get("grounding"):
            grounding.append(answer["grounding"])
    return docs


def run_vllm(url, images, video_path, turns, max_tokens):
    messages, docs = [], []
    for turn in turns:
        parts = []
        if not messages:
            parts = [{"type": "image_url", "image_url": {"url": data_uri(im)}} for im in images or []]
            if video_path is not None:
                parts = [{"type": "video_url", "video_url": {"url": f"file://{video_path}"}}]
        for part in ([turn] if isinstance(turn, str) else turn):
            text = part if isinstance(part, str) else json.dumps({"multi_modal": [part]})
            parts.append({"type": "text", "text": text})
        messages.append({"role": "user", "content": parts})
        body = dict(model="molmo3", messages=messages, max_tokens=max_tokens, temperature=0.0,
                    vllm_xargs={"grounding": "json_objects"})
        request = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=900) as r:
            content = json.loads(r.read())["choices"][0]["message"]["content"]
        docs.append(json.loads(content))
        messages.append({"role": "assistant", "content": content})   # echoed back as is
    return docs


def first_diff(a, b):
    n = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
    return None if a == b else n


def mask_iou(a, b):
    a, b = rle_to_mask(a).astype(bool), rle_to_mask(b).astype(bool)
    union = (a | b).sum()
    return 1.0 if union == 0 else float((a & b).sum() / union)


def max_abs(a, b, path=""):
    """Largest numeric difference between two nested values, and the first structural mismatch."""
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a) != set(b):
            return 0.0, f"{path} keys {sorted(set(a) ^ set(b))}"
        out = (0.0, None)
        for k in a:
            if k in ("masks", "text"):
                continue
            d, problem = max_abs(a[k], b[k], f"{path}.{k}")
            out = (max(out[0], d), out[1] or problem)
        return out
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        if len(a) != len(b):
            return 0.0, f"{path} length {len(a)} vs {len(b)}"
        out = (0.0, None)
        for i, (x, y) in enumerate(zip(a, b)):
            d, problem = max_abs(x, y, f"{path}[{i}]")
            out = (max(out[0], d), out[1] or problem)
        return out
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
        return abs(float(a) - float(b)), None
    return 0.0, None if a == b else f"{path} {a!r} vs {b!r}"


def compare(hf, vl):
    """One line per turn: text agreement, then element agreement when the text matches."""
    lines = []
    for turn, (h, v) in enumerate(zip(hf, vl), start=1):
        at = first_diff(h["text"], v["text"])
        if at is not None:
            lines.append(f"  turn {turn}: TEXT differs at char {at}: hf={h['text'][at:at + 40]!r} "
                         f"vllm={v['text'][at:at + 40]!r}")
            continue
        he, ve = h["multi_modal"], v["multi_modal"]
        diff, problem = max_abs(he, ve)
        tags = [e.get("text") for e in he] == [e.get("text") for e in ve]
        ious = [mask_iou(x, y) for a, b in zip(he, ve)
                for x, y in zip(a.get("masks") or [], b.get("masks") or [])]
        iou = f", mask IoU min {min(ious):.4f}" if ious else ""
        status = "MATCH" if problem is None and tags and diff < 1e-3 and all(i == 1 for i in ious) else "CLOSE"
        lines.append(f"  turn {turn}: {status} ({len(he)} elements, tags {'same' if tags else 'DIFFER'}, "
                     f"max |diff| {diff:.3g}{iou}{', ' + problem if problem else ''})")
    return lines


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", help="the checkpoint the server is serving")
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--cases", nargs="+", default=list(CASES), choices=list(CASES))
    parser.add_argument("--cache_dir", default="molmo3_compare")
    parser.add_argument("--save", help="write both sides' documents to this JSON file")
    parser.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float32"],
                        help="transformers' dtype; serve with the same --dtype")
    parser.add_argument("--hf_cache", help="JSON file of transformers' documents: read if it exists, "
                        "else written, so the two sides can run one at a time on a small GPU")
    parser.add_argument("--hf_only", action="store_true", help="only run transformers (needs --hf_cache)")
    parser.add_argument("--float_resize", action="store_true",
                        help="resize in float32 on the transformers side; serve with uint8_resize false")
    args = parser.parse_args()
    os.makedirs(args.cache_dir, exist_ok=True)

    hf_docs = {}
    if args.hf_cache and os.path.exists(args.hf_cache):
        with open(args.hf_cache) as f:
            hf_docs = json.load(f)
    processor = load_processor(args.model, uint8_resize=not args.float_resize)
    model = None
    video_path = None
    saved = {}
    for name in args.cases:
        image_names, turns, max_tokens = CASES[name]
        images, video = None, None
        if image_names == "video":
            if video_path is None:
                video_path = pan_video(load_image("rocket", args.cache_dir),
                                       os.path.abspath(os.path.join(args.cache_dir, "pan.mp4")))
            video = load_video(video_path)
        else:
            images = [load_image(n, args.cache_dir) for n in image_names]
        if name not in hf_docs:
            if model is None:
                model = AutoModelForImageTextToText.from_pretrained(
                    args.model, dtype=getattr(torch, args.dtype)).cuda().eval()
            hf_docs[name] = run_hf(model, processor, images, video, turns, max_tokens)
        if args.hf_only:
            continue
        vl = run_vllm(args.url, images, video_path if video is not None else None, turns, max_tokens)
        print(f"=== {name}")
        print("\n".join(compare(hf_docs[name], vl)), flush=True)
        saved[name] = dict(hf=hf_docs[name], vllm=vl)
    if args.hf_cache:
        with open(args.hf_cache, "w") as f:
            json.dump(hf_docs, f)
    if args.save:
        with open(args.save, "w") as f:
            json.dump(saved, f, indent=1)


if __name__ == "__main__":
    main()
