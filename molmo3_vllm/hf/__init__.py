# SPDX-License-Identifier: Apache-2.0
"""molmo3-hf's config, model and processor code, copied unchanged from the Hugging Face checkpoint.

Keep the three files identical to the checkpoint's (`tests/test_hf_copy.py` checks this against an
installed molmo3-hf). Unlike molmo3-hf, nothing is registered with the Auto classes here: the plugin
registers its own `Molmo3VllmConfig` for `model_type: molmo3`.
"""
from .configuration_molmo3 import Molmo3Config
from .modeling_molmo3 import Molmo3Grounding
from .processing_molmo3 import Molmo3Processor, load_video, mask_to_rle, rle_to_mask

__all__ = ["Molmo3Config", "Molmo3Grounding", "Molmo3Processor", "load_video", "mask_to_rle", "rle_to_mask"]
