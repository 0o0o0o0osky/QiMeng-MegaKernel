"""H100 multi-batch uses the same model constants as the single-batch route."""

from ...single_batch.decode_schedule.model_config import Qwen3Config

ModelConfig = Qwen3Config

__all__ = ["Qwen3Config", "ModelConfig"]
