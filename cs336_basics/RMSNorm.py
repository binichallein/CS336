import os
from numpy import float32
import regex as re
from collections import Counter
from typing import List, Dict, Tuple, BinaryIO, Any
import torch
from einops import rearrange, einsum
from math import sqrt

class RMSNorm(torch.nn.Module):
    def __init__(self, d_model: int, eps: float=1e-5, device=None, dtype=None):
        super().__init__()
        self.d_model = d_model
        self.eps = eps
        self.device = device
        self.dtype = dtype
        self.weight = torch.nn.Parameter(torch.empty((d_model), device=device, dtype=dtype))
        self.reset_parameters()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        in_dtype = x.dtype
        x = x.to(torch.float32)

        x= x / torch.sqrt(torch.mean(x**2, dim=-1, keepdim=True) + self.eps) * self.weight
        return x.to(in_dtype)

    def reset_parameters(self):
        torch.nn.init.ones_(self.weight)