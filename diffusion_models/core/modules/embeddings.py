import math

import torch
from torch import nn


class SinusoidalPositionEmbeddings(nn.Module):
  def __init__(self, dim):
    super().__init__()
    self.dim = dim

  def forward(self, time):
    device = time.device
    half_dim = self.dim // 2
    embeddings = math.log(10000) / (half_dim - 1)
    embeddings = torch.exp(torch.arange(half_dim, device=device) * -embeddings)
    embeddings = time[:, None] * embeddings[None, :]
    embeddings = torch.cat((embeddings.sin(), embeddings.cos()), dim=-1)
    # TODO: Double check the ordering here
    return embeddings


class AttributeEmbedding(nn.Module):
  def __init__(self, num_attributes: int, dim: int):
    """Embeds a condition of attributes that are present, absent or unspecified.

    Args:
      num_attributes: The number of attributes ``A``.
      dim: The size of the embedding.
    """
    super().__init__()
    self.present = nn.Linear(num_attributes, dim, bias=False)
    """The embedding of every attribute asked for."""
    self.absent = nn.Linear(num_attributes, dim, bias=False)
    """The embedding of every attribute asked to be missing."""

  def forward(self, labels: torch.Tensor) -> torch.Tensor:
    """Embeds ``(B, A)`` labels of ``+1``, ``-1`` or ``0`` (unspecified)."""
    dtype = self.present.weight.dtype
    return self.present((labels > 0).to(dtype)) + self.absent(
      (labels < 0).to(dtype)
    )
