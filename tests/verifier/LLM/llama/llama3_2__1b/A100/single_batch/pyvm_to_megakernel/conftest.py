"""Fixtures shared by Llama-3.2-1B A100 single-batch PyVM-to-MegaKernel tests."""

import pytest
import torch

from tests.verifier.common.verifier_kernel import get_verifier_kernel
from tests.verifier.LLM.llama.llama3_2__1b.A100.real_data_utils import (
    LOCAL_CHECKPOINT_AVAILABLE,
)
from tests.verifier.LLM.llama.llama3_2__1b.A100.verifier_config import CONFIG


@pytest.fixture(scope="session")
def verifier_kernel():
    """Build and load the A100 single-batch decode kernel for verification."""
    if not LOCAL_CHECKPOINT_AVAILABLE:
        pytest.skip("set MODEL_LLAMA3_2_1B to a local checkpoint directory")
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    assert CONFIG.kernel_dirs is not None
    return get_verifier_kernel(
        CONFIG.kernel_dirs.verifier_side,
        "qimeng_llama3_2_1b_a100_s3_verifier_kernel",
    )
