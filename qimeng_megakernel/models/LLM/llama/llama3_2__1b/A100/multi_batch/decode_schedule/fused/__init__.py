"""Hardware-independent fused reference reused by the A100 multi-batch route."""

from ....single_batch.decode_schedule.fused import layer_scheduler, operations

__all__ = ["layer_scheduler", "operations"]
