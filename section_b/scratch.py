"""Rotary Position Embedding (RoPE) with Hugging Face Llama rotate-half layout."""

import torch


def apply_rope(
    x: torch.Tensor,
    positions: torch.Tensor,
    base: float = 10000.0,
) -> torch.Tensor:
    """Apply rotary position embedding to x of shape (batch, heads, seq, head_dim)."""
    if x.ndim != 4:
        raise ValueError(f"Expected 4D tensor (batch, heads, seq, head_dim), got {x.shape}")
    head_dim = x.shape[-1]
    if head_dim % 2 != 0:
        raise ValueError(f"head_dim must be even, got {head_dim}")
    if positions.ndim not in (1, 2):
        raise ValueError(f"positions must have shape (seq,) or (batch, seq), got {positions.shape}")

    half = head_dim // 2
    idx = torch.arange(half, device=x.device, dtype=torch.float32)
    inv_freq = base ** (-2.0 * idx / head_dim)

    pos = positions.to(device=x.device, dtype=torch.float32)
    angles = pos.unsqueeze(-1) * inv_freq
    if angles.ndim == 2:
        angles = angles.unsqueeze(0).unsqueeze(0)
    else:
        angles = angles.unsqueeze(1)

    cos = angles.cos()
    sin = angles.sin()
    x1 = x[..., :half].to(torch.float32)
    x2 = x[..., half:].to(torch.float32)
    out = torch.cat((x1 * cos - x2 * sin, x2 * cos + x1 * sin), dim=-1)
    return out.to(dtype=x.dtype)
