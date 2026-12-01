# Molmo3 for vLLM

A [vLLM](https://github.com/vllm-project/vllm) plugin that serves Molmo3 through [vllm-omni](https://github.com/vllm-project/vllm-omni). 
It integrates Molmo3's pointing
and segmentation and head and can directly return points as image coordinates and masks as 
RLE encoded JSON.
It serves model using the huggingface checkpoint and uses the 
same pre-processing and document format.
## Install

```bash
git clone git@github.com:allenai/molmo3-vllm.git && cd molmo3-vllm
pip install -e .            # vllm==0.26.0, vllm-omni==0.26.0
pip install torchcodec      # for video
```

The plugin includes a copy of the model's Hugging Face processor and config code
(`molmo3_vllm/hf`), so it needs nothing else installed and no `--trust-remote-code`.

Installing the package registers the model with vLLM through its plugin entry points, in every process vLLM starts. 

## Usage 

### Serve

```bash
vllm-omni serve allenai/Molmo3-4B --omni --served-model-name molmo3 \
  --dtype bfloat16 --max-model-len 12800 --max-num-batched-tokens 12800 \
  --limit-mm-per-prompt '{"image": 5, "video": 1}'
```

The server is `vllm-omni serve`, and `--omni` is required: without it the command falls back to
plain vLLM, which cannot carry the grounding outputs. Add `--allowed-local-media-path <dir>` to
send videos or images as `file://` URLs.

### Grounding output

Molmo3's points, masks and boxes are not in its text: they come from the model's grounding head,
alongside the tokens. Choose how a response carries them with `vllm_xargs`:

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="none")
response = client.chat.completions.create(
    model="molmo3",
    messages=[{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": "https://example.com/coffee.png"}},
        {"type": "text", "text": "Point to the spoon."}]}],
    max_tokens=256, temperature=0,
    extra_body={"vllm_xargs": {"grounding": "json_objects"}},
)
document = json.loads(response.choices[0].message.content)
```

- `json_objects`: `content` is the JSON document molmo3-hf's `processor.decode` returns. Its
  `text` names each grounding `<points id="1">spoon</points>`, and `multi_modal` holds the
  elements, with pixel and normalized coordinates (masks as COCO RLE):

  ```python
  {"text": "<points id=\"1\">spoon</points>",
   "multi_modal": [{"type": "points", "label": "spoon", "grounding_id": 1, "confidence": 0.999,
                    "coordinates": [{"mm_ix": 0, "x": 366.8, "y": 281.5, "x_norm": 0.611, "y_norm": 0.704}],
                    "text": "<points coords=\"<|PATCH_578|><|SUBPATCH_0|><|LOC_1|>1<|PATCH_32768|>\">spoon</points>"}],
   "type": "text"}
  ```

  The element types and their fields are listed in the
  [molmo3-hf README](https://github.com/allenai/molmo3-hf#pointing-and-segmentation): points,
  3D points, points with normals, video points and tracks, segmentation masks, 3D boxes and
  predicted cameras. A 3D box's `center` is lifted into camera coordinates when the model predicted
  a camera for the image; otherwise it has its `center_2d` pixel, `depth`, size and rotation.
- `grounding_tokens`: `content` is the generated text with each grounding in extended tokens
  (`<|PATCH_578|><|SUBPATCH_0|><|LOC_1|>`), and the same elements are in `message.grounding`.
- Not set: `content` is the extended-token text alone.

Streaming works in every mode; a grounded span is held back until its tag closes.

### Input points

Points given in a prompt go in a text part as a JSON object with a `multi_modal` list, the same
element format the output uses. Coordinates may be pixels (`x`, `y`) or normalized (`x_norm`,
`y_norm`), and `mm_ix` names the image:

```python
points = {"type": "points", "coordinates": [{"mm_ix": 0, "x_norm": 0.4, "y_norm": 0.25},
                                            {"mm_ix": 0, "x_norm": 0.9, "y_norm": 0.2}]}
content = [{"type": "image_url", "image_url": {"url": image_url}},
           {"type": "text", "text": "How far are these points from the camera? "},
           {"type": "text", "text": json.dumps({"multi_modal": [points]})}]
```

The server renders the object as the model's grounding tokens before the prompt is tokenized. A
point may only name an image that comes before it in the conversation.

### Multi-turn

Send a `json_objects` answer back as the assistant turn exactly as it came:

```python
messages.append({"role": "assistant", "content": response.choices[0].message.content})
messages.append({"role": "user", "content": "Now point to its nose."})
```

The server rebuilds the text the model generated, groundings included, from each element's `text`.

### Video

One video per prompt, as a `video_url` part (an `http(s)://`, `data:` or allowed `file://` URL).
Frames are sampled the way molmo3-hf's `load_video` samples them (up to 128 frames, at most 2 fps),
and each frame's time is printed in the prompt, so video points and tracks carry `time` in seconds.

## Tests

```bash
pip install -e ".[test]"
pytest tests
```

The tests need no GPU.

## Implementation

The plugin registers Molmo3 as a single-stage vllm-omni pipeline. vllm-omni is used rather than plain
vLLM because it lets a model keep state per request across decode steps and return tensors
alongside the tokens, which the grounding head needs.

Supporting the pointing/segmentation heads in vLLM required a significant amount of hacking 
so brace yourself. Here is a high-level overview of the approach here:

1. **Image Embedding** `embed_multimodal` runs the vision encoder and connector, in Molmo3 this builds the
image embeddings, image metadata (like the image size), and some additional image features that are needed for pointing/segmentation. 
The API only supports returning the image embedding tensor; we work around this by packing the extra data with the image 
embeddings into a single large tensor and returning that as an "extended" image embedding tensor. 
Packing this way makes `embed_multimodal` continue to work with vLLM's caching mechanisms for embedding images.
2. **Embedding** `embed_input_ids` uses the outputs of `embed_multimodal` and the text token ids to build the full
input embedding sequence. The embedding happens as usual, but the extra data packed into the image tensor needs to be unpacked and 
preserved as well.
vLLM has no convenient channel to return this extra data (the same packing trick no longer works since 
the output of this function must match the model's embeddings size).
We side-channel the data through a field in the model, the current usage of model in vLLM allows this 
since `embed_input_ids` and `forward` are called in sequence.
3. **Prefilling** `forward` does forward steps for both pre-filling and decoding. For pre-filling,
we collect the side-channel data and compute some additional pieces (like the top-level image location
keys that use the LLM's hidden state), all this auxiliary data is then stored per-request using
vllm-omni's state tracking mechanism. By default the data is all offloaded to the CPU, which is cheap since
it will only be read sparsely, however we also support storing the large tensors in the KV cache
(`MOLMO3_GROUNDING_STORE=kv`).
4. **Decoding** `forward` decoding steps mostly proceeds as normal, with the pointing/segmentation running when the input
token is a pointing/mask special token using the cached image data. 
Decoding returns both the hidden state and the outputs of those heads through vllm-omni's `OmniOutput.multimodal_outputs` field.
5. **Sampling** `compute_logits` builds the logits. We add some additional masking so the grounding tokens are correctly constrained and cannot
be generated out-of-order. This requires side-channeling a little bit of the per-request state from `forward` to this function, we resort 
to doing this through another model field holding one entry per batch row.
6. **Post-processing**  We wrap vllm-omni's OpenAI chat handler to generate output.
We encode the location ids returned by the pointing head in special tokens (e.g., `<|PATCH_578|>`)
so they can be returned as text or token ids, which is convenient for handling multi-turn inputs. 
In the `json_objects` setting the handler decodes the locations into point coordinates, computes RLE encodings of the masks, and returns 
them as a document. When streaming, a grounded span is held back until its tag closes.

### Workarounds in vLLM and vllm-omni

When the plugin registers it will patch running vLLM processes with:

- **Image split across prefill chunks.** vLLM can split an image across two prefill chunks, which changes
  the image's hidden states under its bidirectional attention and breaks our state-tracking mechanism
  ([vllm#52306](https://github.com/vllm-project/vllm/issues/52306); closed upstream, but 0.26.0 still has the bug).
- **vllm-omni single-stage fix.** Patches vllm-omni to allow keeping the payload of any
  single-stage model ([vllm-omni#6218](https://github.com/vllm-project/vllm-omni/issues/6218)).
- **KV cache size fix.** Fixes KV cache sizing when vllm-omni misreads the model's memory use
  ([vllm-omni#6243](https://github.com/vllm-project/vllm-omni/issues/6243); closed upstream, but
  0.26.0 still has the bug).
- **Model runner mismatch.** vllm-omni builds the V1 model runner while vLLM's scheduler assumes V2, which
  crashes the engine when a preempted request resumes. We align the config with the runner actually built.
- **Tokenizer.** We add extended tokens to the tokenizer, which encode the chosen location ids in text.
- **Chat requests.** `max_completion_tokens` (what the OpenAI client sends) is used as `max_tokens`, since
  vllm-omni otherwise ignores it and stops at 16 tokens.
- **Hardcoded vLLM settings.** We force some vLLM settings that are required: `PIECEWISE` cuda graph captures
  and prefix caching off. We also register a custom video loader that matches what the model expects.

## Limitations

- vLLM's default `FULL_AND_PIECEWISE` and `FULL` compilation modes are not supported due to the
difficulty of making them work with the grounding head. `PIECEWISE` is forced instead.
- Prefix caching, pipeline parallelism, and speculative decoding are also not supported for the same reason.
- Requests that ask for `logprobs` fail (vllm-omni's chat path does not return them for this model).
- The plugin patches vLLM and vllm-omni internals, so versions other than 0.26.0 are not supported.
- Beam search is not supported.