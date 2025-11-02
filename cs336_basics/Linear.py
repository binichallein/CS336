import os
import regex as re
from collections import Counter
from typing import List, Dict, Tuple, BinaryIO, Any
import torch
from einops import rearrange, einsum
from math import sqrt

class Linear(torch.nn.Module):
    def __init__(self, d_in: int, d_out: int, device=None, dtype=None):
        super().__init__()
        self.d_in = d_in
        self.d_out = d_out
        self.device = device
        self.dtype = dtype
        self.weight = torch.nn.Parameter(torch.empty((d_out, d_in), device=device, dtype=dtype))
        self.reset_parameters()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return einsum(x, self.weight, "... d_in, d_out d_in -> ... d_out")

    def reset_parameters(self):
        sigma = sqrt(2.0/(self.d_in+self.d_out))
        torch.nn.init.trunc_normal_(self.weight,std=sigma,a=-3*sigma,b=3*sigma)