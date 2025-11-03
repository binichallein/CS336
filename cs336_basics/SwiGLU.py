import os
from numpy import float32
import regex as re
from collections import Counter
from typing import List, Dict, Tuple, BinaryIO, Any
import torch
from einops import rearrange, einsum
from math import sqrt



class SwiGLU(torch.nn.Module):
    def __init__(self, d_model: int, d_ff: int, w1_weight: torch.Tensor,w2_weight: torch.Tensor, w3_weight: torch.Tensor,device=None, dtype=None):
        super().__init__()
        self.d_model = d_model
        self.d_ff = d_ff
        self.device = device
        self.dtype = dtype
        self.w1 = w1_weight
        self.w2 = w2_weight
        self.w3 = w3_weight
        

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # SwiGLU(x) = (SiLU(xW1) ⊙ xW3)W2
        # SiLU(z) = z * sigmoid(z)
        w1x = einsum(x, self.w1, "... d_model, d_ff d_model -> ... d_ff")
        silu_w1x = w1x * torch.sigmoid(w1x)  # SiLU = x * sigmoid(x)
        w3x = einsum(x, self.w3, "... d_model, d_ff d_model -> ... d_ff")
        silu_w1x_w3x = silu_w1x * w3x  # 逐元素乘法
        return einsum(silu_w1x_w3x, self.w2, "... d_ff, d_model d_ff -> ... d_model")
