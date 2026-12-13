# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-only FlashInfer backend selection checks for Turing GPUs."""

import pytest
import torch

from vllm.platforms.interface import DeviceCapability
from vllm.v1.attention.backends.flashinfer import FlashInferBackend

SM74 = DeviceCapability(major=7, minor=4)
SM75 = DeviceCapability(major=7, minor=5)
SM80 = DeviceCapability(major=8, minor=0)


def _supports_combination(head_size: int, capability: DeviceCapability) -> str | None:
    return FlashInferBackend.supports_combination(
        head_size,
        torch.float16,
        None,
        16,
        use_mla=False,
        has_sink=False,
        use_sparse=False,
        use_mm_prefix=False,
        device_capability=capability,
    )


def test_flashinfer_compute_capability_starts_at_sm75():
    assert not FlashInferBackend.supports_compute_capability(SM74)
    assert FlashInferBackend.supports_compute_capability(SM75)
    assert FlashInferBackend.supports_compute_capability(SM80)


@pytest.mark.parametrize("head_size", [64, 128, 256])
def test_flashinfer_sm75_accepts_supported_head_sizes(head_size: int):
    assert _supports_combination(head_size, SM75) is None


def test_flashinfer_sm75_rejects_head_size_above_256():
    reason = _supports_combination(512, SM75)
    assert reason is not None and "SM75" in reason


def test_flashinfer_larger_head_size_remains_available_on_sm80():
    assert _supports_combination(512, SM80) is None
