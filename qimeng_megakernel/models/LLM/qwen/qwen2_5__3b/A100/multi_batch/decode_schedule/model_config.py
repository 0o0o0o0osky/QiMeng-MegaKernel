"""A100 multi-batch uses the same model constants as the single-batch route."""

from ...single_batch.decode_schedule.model_config import Qwen2Config

ModelConfig = Qwen2Config

__all__ = ["Qwen2Config", "ModelConfig"]
