"""H100 multi-batch uses the same model constants as the single-batch route."""

from ...single_batch.decode_schedule.model_config import QwenMoeConfig

ModelConfig = QwenMoeConfig

__all__ = ["QwenMoeConfig", "ModelConfig"]
