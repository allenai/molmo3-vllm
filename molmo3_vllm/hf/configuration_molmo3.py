"""Molmo3 configuration.

Field names follow the transformers-native Molmo3 config; configs written by older versions of
this repo (`vit_config`, `vit_layers`, ...) still load. Only the architecture of the Molmo3 4B
and 8B stage-2 checkpoints is supported: settings it fixes are checked here and hard-coded in the model.
"""
from typing import Optional

from transformers import PretrainedConfig


def _rename(kwargs: dict, old: str, new: str):
    """Move a legacy key to its current name."""
    if old in kwargs:
        value = kwargs.pop(old)
        kwargs.setdefault(new, value)


def _require(name: str, value, expected):
    if value != expected:
        raise ValueError(f"{name}={value!r} is not supported (only {expected!r})")


class Molmo3VisionConfig(PretrainedConfig):
    """SigLIP2 vision encoder, truncated after the deepest layer the adapter reads."""
    model_type = "molmo3_vision"
    base_config_key = "vision_config"

    def __init__(
        self,
        hidden_size: int = 1152,
        intermediate_size: int = 4304,
        num_hidden_layers: int = 25,
        num_attention_heads: int = 16,
        num_key_value_heads: Optional[int] = None,
        head_dim: int = 72,
        hidden_act: str = "gelu_pytorch_tanh",
        layer_norm_eps: float = 1e-6,
        image_size=(378, 378),
        patch_size: int = 14,
        num_channels: int = 3,
        num_position_embeddings: Optional[int] = None,
        attention_bias: bool = True,
        attention_dropout: float = 0.0,
        initializer_range: float = 0.02,
        **kwargs,
    ):
        kwargs.pop("model_type", None)
        super().__init__(**kwargs)
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads or num_attention_heads
        self.head_dim = head_dim
        self.hidden_act = hidden_act
        self.layer_norm_eps = layer_norm_eps
        self.image_size = [image_size, image_size] if isinstance(image_size, int) else list(image_size)
        self.patch_size = patch_size
        self.num_channels = num_channels
        self.num_position_embeddings = num_position_embeddings or self.grid_size ** 2
        self.attention_bias = attention_bias
        self.attention_dropout = attention_dropout
        self.initializer_range = initializer_range
        _require("vision_config.image_size", self.image_size[0], self.image_size[1])
        _require("vision_config.num_position_embeddings", self.num_position_embeddings, self.grid_size ** 2)
        _require("vision_config.num_key_value_heads", self.num_key_value_heads, num_attention_heads)
        _require("vision_config.num_channels", num_channels, 3)
        _require("vision_config.attention_bias", attention_bias, True)

    @property
    def grid_size(self) -> int:
        return self.image_size[0] // self.patch_size


class Molmo3AdapterConfig(PretrainedConfig):
    """Attention pooling + MLP projector that maps ViT features to LLM tokens."""
    model_type = "molmo3_adapter"
    base_config_key = "adapter_config"

    def __init__(
        self,
        vision_feature_layer: tuple = (24, 18),
        hidden_size: Optional[int] = None,
        num_attention_heads: int = 16,
        num_key_value_heads: Optional[int] = None,
        head_dim: int = 72,
        intermediate_size: int = 9728,
        hidden_act: str = "silu",
        num_pooling_positions: int = 9,
        text_hidden_size: int = 2560,
        attention_bias: bool = True,
        mlp_bias: bool = False,
        attention_dropout: float = 0.0,
        initializer_range: float = 0.02,
        **kwargs,
    ):
        kwargs.pop("model_type", None)
        _rename(kwargs, "max_pooling_size", "num_pooling_positions")
        num_pooling_positions = kwargs.pop("num_pooling_positions", num_pooling_positions)
        # Legacy `vit_layers` may be negative; Molmo3Config makes them absolute
        vision_feature_layer = kwargs.pop("vit_layers", vision_feature_layer)
        super().__init__(**kwargs)
        self.vision_feature_layer = list(vision_feature_layer)
        self.hidden_size = hidden_size or num_attention_heads * head_dim
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads or num_attention_heads
        self.head_dim = head_dim
        self.intermediate_size = intermediate_size
        self.hidden_act = hidden_act
        # Rows of the learned per-slot bias over the pooling window (3x3 video pooling)
        self.num_pooling_positions = num_pooling_positions
        self.text_hidden_size = text_hidden_size
        self.attention_bias = attention_bias
        self.mlp_bias = mlp_bias
        self.attention_dropout = attention_dropout
        self.initializer_range = initializer_range
        _require("adapter_config.hidden_size", self.hidden_size, num_attention_heads * head_dim)
        _require("adapter_config.num_key_value_heads", self.num_key_value_heads, num_attention_heads)
        _require("adapter_config.attention_bias", attention_bias, True)
        _require("adapter_config.mlp_bias", mlp_bias, False)


class Molmo3TextConfig(PretrainedConfig):
    """Qwen3-style decoder.

    `vocab_size` counts every embedding row; the last `additional_vocab_size` rows (the special
    tokens) are stored as a separate `new_embedding` weight.
    """
    additional_vocab_size = 128
    model_type = "molmo3_text"
    base_config_key = "text_config"
    keys_to_ignore_at_inference = ["past_key_values"]

    def __init__(
        self,
        hidden_size: int = 2560,
        num_attention_heads: int = 32,
        num_key_value_heads: int = 8,
        head_dim: int = 128,
        vocab_size: int = 152064,
        num_hidden_layers: int = 36,
        intermediate_size: int = 9728,
        hidden_act: str = "silu",
        max_position_embeddings: int = 16384,
        rope_parameters: Optional[dict] = None,
        rms_norm_eps: float = 1e-6,
        qk_norm_type: str = "qwen3",
        attention_bias: bool = False,
        attention_dropout: float = 0.0,
        initializer_range: float = 0.02,
        use_cache: bool = True,
        **kwargs,
    ):
        kwargs.pop("model_type", None)
        kwargs.pop("tie_word_embeddings", None)
        _rename(kwargs, "layer_norm_eps", "rms_norm_eps")
        rms_norm_eps = kwargs.pop("rms_norm_eps", rms_norm_eps)
        _require("text_config.additional_vocab_size", kwargs.pop("additional_vocab_size", 128), 128)
        legacy_theta = kwargs.pop("rope_theta", None)
        if rope_parameters is None:
            rope_parameters = {"rope_theta": legacy_theta or 5000000.0, "rope_type": "default"}
        super().__init__(tie_word_embeddings=False, **kwargs)
        self.hidden_size = hidden_size
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.head_dim = head_dim
        self.vocab_size = vocab_size
        self.num_hidden_layers = num_hidden_layers
        self.intermediate_size = intermediate_size
        self.hidden_act = hidden_act
        self.max_position_embeddings = max_position_embeddings
        self.rope_parameters = dict(rope_parameters)
        self.rms_norm_eps = rms_norm_eps
        self.qk_norm_type = qk_norm_type
        self.attention_bias = attention_bias
        self.attention_dropout = attention_dropout
        self.initializer_range = initializer_range
        self.use_cache = use_cache
        _require("text_config.rope_type", self.rope_parameters.get("rope_type", "default"), "default")
        _require("text_config.qk_norm_type", qk_norm_type, "qwen3")
        _require("text_config.attention_bias", attention_bias, False)

    @property
    def rope_theta(self) -> float:
        return self.rope_parameters["rope_theta"]

    @rope_theta.setter
    def rope_theta(self, value: float):
        # vLLM assigns it while normalizing rope settings
        self.rope_parameters["rope_theta"] = value

    @property
    def base_vocab_size(self) -> int:
        return self.vocab_size - self.additional_vocab_size


class Molmo3Config(PretrainedConfig):
    model_type = "molmo3"
    sub_configs = {
        "text_config": Molmo3TextConfig,
        "vision_config": Molmo3VisionConfig,
        "adapter_config": Molmo3AdapterConfig,
    }

    def __init__(
        self,
        vision_config=None,
        adapter_config=None,
        text_config=None,
        # Visual token ids
        image_patch_id: Optional[int] = None,
        image_low_res_id: Optional[int] = None,
        image_col_id: Optional[int] = None,
        image_start_token_id: Optional[int] = None,
        low_res_image_start_token_id: Optional[int] = None,
        image_end_token_id: Optional[int] = None,
        frame_start_token_id: Optional[int] = None,
        frame_end_token_id: Optional[int] = None,
        # Grounding token ids
        point_patch_id: Optional[int] = None,
        point_subpatch_id: Optional[int] = None,
        point_loc_id: Optional[int] = None,
        seg_mask_id: Optional[int] = None,
        center_patch_id: Optional[int] = None,
        corresponding_patch_id: Optional[int] = None,   # deprecated: never generated
        # Grounding head dimensions
        point_query_dims: tuple = (512, 512, 32),
        subpatch_location_size: int = 4,
        subpatch_hidden_size: int = 512,
        subpatch_conv_kernel: int = 3,
        patch_position_embedding_size: int = 512,
        mask_diffusion_steps: int = 2,
        pointer_rope_theta: float = 50000.0,
        # Ground only when the model's probability that anything is present exceeds this
        presence_threshold: float = 0.5,
        initializer_range: float = 0.02,
        **kwargs,
    ):
        kwargs.pop("tie_word_embeddings", None)
        use_cache = kwargs.pop("use_cache", True)
        _rename(kwargs, "patch_location", "subpatch_location_size")
        _rename(kwargs, "subpatch_hidden", "subpatch_hidden_size")
        subpatch_location_size = kwargs.pop("subpatch_location_size", subpatch_location_size)
        subpatch_hidden_size = kwargs.pop("subpatch_hidden_size", subpatch_hidden_size)
        legacy_vision = kwargs.pop("vit_config", None)
        if vision_config is None:
            vision_config = legacy_vision
        super().__init__(tie_word_embeddings=False, **kwargs)

        def build(cls, value):
            if value is None:
                return cls()
            return cls(**value) if isinstance(value, dict) else value

        legacy_text = isinstance(text_config, dict) and "rope_theta" in text_config
        self.vision_config = build(Molmo3VisionConfig, vision_config)
        self.adapter_config = build(Molmo3AdapterConfig, adapter_config)
        self.text_config = build(Molmo3TextConfig, text_config)

        if legacy_vision is not None:
            # Old configs list the full 27-layer ViT and index it from the end
            n = self.vision_config.num_hidden_layers
            layers = [l % n for l in self.adapter_config.vision_feature_layer]
            self.adapter_config.vision_feature_layer = layers
            self.vision_config.num_hidden_layers = max(layers) + 1
        if legacy_text:
            # Old configs counted `vocab_size` without the additional rows
            self.text_config.vocab_size += self.text_config.additional_vocab_size
        self.adapter_config.text_hidden_size = self.text_config.hidden_size

        self.image_patch_id = image_patch_id
        self.image_low_res_id = image_low_res_id
        self.image_col_id = image_col_id
        self.image_start_token_id = image_start_token_id
        self.low_res_image_start_token_id = low_res_image_start_token_id
        self.image_end_token_id = image_end_token_id
        self.frame_start_token_id = frame_start_token_id
        self.frame_end_token_id = frame_end_token_id

        self.point_patch_id = point_patch_id
        self.point_subpatch_id = point_subpatch_id
        self.point_loc_id = point_loc_id
        self.seg_mask_id = seg_mask_id
        self.center_patch_id = center_patch_id
        self.corresponding_patch_id = corresponding_patch_id

        self.point_query_dims = list(point_query_dims)
        self.subpatch_location_size = subpatch_location_size
        self.subpatch_hidden_size = subpatch_hidden_size
        self.subpatch_conv_kernel = subpatch_conv_kernel
        self.patch_position_embedding_size = patch_position_embedding_size
        self.mask_diffusion_steps = mask_diffusion_steps
        self.pointer_rope_theta = pointer_rope_theta
        self.presence_threshold = presence_threshold
        self.initializer_range = initializer_range
        self.use_cache = use_cache
        _require("patch_position_embedding_size", patch_position_embedding_size, 512)
        if max(self.adapter_config.vision_feature_layer) >= self.vision_config.num_hidden_layers:
            raise ValueError(f"vision_feature_layer {self.adapter_config.vision_feature_layer} is past "
                             f"the {self.vision_config.num_hidden_layers} ViT layers")

    @property
    def vision_token_ids(self) -> list:
        """Tokens that attend bidirectionally within a contiguous run."""
        return [self.image_patch_id, self.image_low_res_id, self.image_col_id,
                self.image_start_token_id, self.low_res_image_start_token_id,
                self.image_end_token_id, self.frame_start_token_id, self.frame_end_token_id]

    @property
    def grounding_token_ids(self) -> list:
        return [self.point_patch_id, self.point_subpatch_id, self.point_loc_id,
                self.seg_mask_id, self.center_patch_id]

    @property
    def vocab_size(self) -> int:
        return self.text_config.vocab_size

    @property
    def hidden_size(self) -> int:
        return self.text_config.hidden_size

    @property
    def num_hidden_layers(self) -> int:
        return self.text_config.num_hidden_layers


__all__ = ["Molmo3Config", "Molmo3VisionConfig", "Molmo3AdapterConfig", "Molmo3TextConfig"]
