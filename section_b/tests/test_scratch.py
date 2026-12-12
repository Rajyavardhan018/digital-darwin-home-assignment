"""Unit tests for section_b/scratch.py apply_rope."""

from __future__ import annotations

import math
import torch
import pytest

from scratch import apply_rope


def test_rope_shapes_and_dtypes() -> None:
    for dtype in (torch.float32, torch.float16, torch.bfloat16):
        x = torch.randn(2, 4, 7, 16, dtype=dtype)
        pos_1d = torch.arange(7)
        y1 = apply_rope(x, pos_1d)
        assert y1.shape == x.shape
        assert y1.dtype == dtype

        pos_2d = torch.tensor([[0, 1, 2, 3, 4, 5, 6], [2, 3, 4, 5, 6, 7, 8]])
        y2 = apply_rope(x, pos_2d)
        assert y2.shape == x.shape
        assert y2.dtype == dtype


def test_rope_position_zero_is_identity() -> None:
    x = torch.randn(1, 2, 3, 8, dtype=torch.float32)
    pos = torch.zeros(3, dtype=torch.long)
    y = apply_rope(x, pos)
    assert torch.allclose(y, x, atol=1e-6)


def test_rope_norm_preservation_and_relative_offset() -> None:
    torch.manual_seed(0)
    q = torch.randn(1, 2, 5, 16, dtype=torch.float32)
    k = torch.randn(1, 2, 5, 16, dtype=torch.float32)
    pos = torch.arange(5)

    q_rot = apply_rope(q, pos)
    k_rot = apply_rope(k, pos)

    # Orthogonal rotation preserves vector L2 norm per head/token
    assert torch.allclose(q_rot.norm(dim=-1), q.norm(dim=-1), atol=1e-5)

    # Relative position invariance: dot(R_m q, R_n k) == dot(R_{m+c} q, R_{n+c} k)
    q_shift = apply_rope(q, pos + 10)
    k_shift = apply_rope(k, pos + 10)
    dot1 = (q_rot[0, 0, 1] * k_rot[0, 0, 3]).sum()
    dot2 = (q_shift[0, 0, 1] * k_shift[0, 0, 3]).sum()
    assert torch.allclose(dot1, dot2, atol=1e-4)


def test_rope_exact_formula_pair() -> None:
    # head_dim=4 -> i=0 pairs (0, 2) with freq 1.0, i=1 pairs (1, 3) with freq 10000^(-0.5)=0.01
    x = torch.tensor([[[[1.0, 2.0, 3.0, 4.0]]]])
    pos = torch.tensor([1])
    y = apply_rope(x, pos, base=10000.0)
    t0, t1 = 1.0, 0.01
    exp = torch.tensor(
        [
            [
                [
                    [
                        1.0 * math.cos(t0) - 3.0 * math.sin(t0),
                        2.0 * math.cos(t1) - 4.0 * math.sin(t1),
                        3.0 * math.cos(t0) + 1.0 * math.sin(t0),
                        4.0 * math.cos(t1) + 2.0 * math.sin(t1),
                    ]
                ]
            ]
        ]
    )
    assert torch.allclose(y, exp, atol=1e-6)


def test_rope_invalid_inputs() -> None:
    with pytest.raises(ValueError):
        apply_rope(torch.randn(1, 2, 3, 7), torch.arange(3))
    with pytest.raises(ValueError):
        apply_rope(torch.randn(1, 2, 3, 8), torch.zeros(1, 2, 3, dtype=torch.long))
