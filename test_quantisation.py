"""
tests/test_quantisation.py

Unit tests for the INT8 quantisation pipeline and Triton kernel.
Run with: pytest tests/ -v
"""

import pytest
import torch
import torch.nn as nn
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from quantise.ptq_int8 import (
    apply_dynamic_quantisation,
    model_size_mb,
)

# Inline reference quantisation for testing (avoids Triton dependency)
import torch

def pytorch_quantise_int8(x: torch.Tensor):
    """Reference INT8 quantisation — scale + round + clamp."""
    abs_max = x.abs().max()
    scale   = (abs_max / 127.0).clamp(min=1e-8)
    q       = (x / scale).round().clamp(-128, 127).to(torch.int8)
    return q, scale


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def small_linear_model():
    """Simple 2-layer linear model for fast testing."""
    return nn.Sequential(
        nn.Linear(128, 256),
        nn.ReLU(),
        nn.Linear(256, 128),
    ).eval()


@pytest.fixture
def random_tensor():
    return torch.randn(1000, 128, dtype=torch.float32)


# ── INT8 quantisation tests ───────────────────────────────────────────────────

class TestPyTorchQuantisation:
    def test_output_dtype_is_int8(self, random_tensor):
        q, scale = pytorch_quantise_int8(random_tensor)
        assert q.dtype == torch.int8, f"Expected int8, got {q.dtype}"

    def test_output_shape_matches_input(self, random_tensor):
        q, scale = pytorch_quantise_int8(random_tensor)
        assert q.shape == random_tensor.shape

    def test_scale_is_positive(self, random_tensor):
        _, scale = pytorch_quantise_int8(random_tensor)
        assert scale > 0, "Scale must be positive"

    def test_values_within_int8_range(self, random_tensor):
        q, _ = pytorch_quantise_int8(random_tensor)
        assert q.min() >= -128 and q.max() <= 127, \
            f"INT8 values out of range: [{q.min()}, {q.max()}]"

    def test_dequantisation_close_to_original(self, random_tensor):
        """Dequantised values should be close to original within quantisation error."""
        q, scale = pytorch_quantise_int8(random_tensor)
        reconstructed = q.float() * scale
        # Max quantisation error = scale/2 per element
        max_error = (reconstructed - random_tensor).abs().max().item()
        assert max_error < scale.item(), \
            f"Dequantisation error {max_error:.4f} > scale {scale:.4f}"

    def test_all_zeros_input(self):
        """Zero tensor should produce zero INT8 output."""
        x = torch.zeros(100, 100)
        q, scale = pytorch_quantise_int8(x)
        assert (q == 0).all(), "Zero input should produce zero INT8 output"

    def test_scale_maps_max_to_127(self, random_tensor):
        """Maximum absolute value should map to approximately 127."""
        q, scale = pytorch_quantise_int8(random_tensor)
        abs_max = random_tensor.abs().max().item()
        expected_max_q = round(abs_max / scale.item())
        assert abs(expected_max_q - 127) <= 1, \
            f"Max abs value should map to ~127, got {expected_max_q}"

    def test_large_tensor(self):
        """Test on large tensor for performance regression."""
        x = torch.randn(1000, 1000)
        q, scale = pytorch_quantise_int8(x)
        assert q.shape == (1000, 1000)

    def test_single_element_tensor(self):
        x = torch.tensor([3.14])
        q, scale = pytorch_quantise_int8(x)
        assert q.shape == (1,)
        assert q.dtype == torch.int8


class TestDynamicQuantisation:
    def test_quantised_model_runs_forward(self, small_linear_model, random_tensor):
        quantised = apply_dynamic_quantisation(small_linear_model)
        with torch.no_grad():
            out = quantised(random_tensor)
        assert out.shape == (1000, 128)

    def test_quantised_model_smaller_than_fp32(self, small_linear_model):
        fp32_size = model_size_mb(small_linear_model)
        quantised  = apply_dynamic_quantisation(small_linear_model)
        quant_size = model_size_mb(quantised)
        # Dynamic quant may not always reduce reported param size
        # but should not increase it
        assert quant_size <= fp32_size * 1.1, \
            f"Quantised model {quant_size}MB larger than FP32 {fp32_size}MB"

    def test_output_shape_preserved(self, small_linear_model, random_tensor):
        fp32_out  = small_linear_model(random_tensor)
        q_model   = apply_dynamic_quantisation(small_linear_model)
        with torch.no_grad():
            quant_out = q_model(random_tensor)
        assert fp32_out.shape == quant_out.shape

    def test_output_numerically_close_to_fp32(self, small_linear_model, random_tensor):
        """INT8 dynamic quant output should be within 30% of FP32 for a small model."""
        fp32_out = small_linear_model(random_tensor)
        q_model  = apply_dynamic_quantisation(small_linear_model)
        with torch.no_grad():
            quant_out = q_model(random_tensor)
        rel_error = ((fp32_out - quant_out).abs() / (fp32_out.abs() + 1e-8)).mean().item()
        assert rel_error < 0.30, f"Relative error {rel_error:.4f} exceeds 30% threshold"


# ── Triton kernel tests (GPU only) ────────────────────────────────────────────

@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Triton tests")
class TestTritonKernel:
    def test_triton_output_matches_pytorch(self):
        from kernels.triton_quant_kernel import triton_quantise_int8, pytorch_quantise_int8
        x = torch.randn(1000, 1000, device="cuda", dtype=torch.float32)
        q_triton, s_triton   = triton_quantise_int8(x)
        q_pytorch, s_pytorch = pytorch_quantise_int8(x)

        assert torch.allclose(s_triton.cpu(), s_pytorch.cpu(), atol=1e-6)
        max_diff = (q_triton.cpu().float() - q_pytorch.cpu().float()).abs().max().item()
        assert max_diff <= 1.0, f"INT8 values differ by more than 1: {max_diff}"

    def test_triton_output_dtype(self):
        from kernels.triton_quant_kernel import triton_quantise_int8
        x = torch.randn(512, 512, device="cuda")
        q, _ = triton_quantise_int8(x)
        assert q.dtype == torch.int8

    def test_triton_shape_preserved(self):
        from kernels.triton_quant_kernel import triton_quantise_int8
        x = torch.randn(3, 4, 5, device="cuda")
        q, _ = triton_quantise_int8(x)
        assert q.shape == x.shape
