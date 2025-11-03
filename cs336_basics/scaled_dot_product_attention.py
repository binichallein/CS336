import torch
import torch.nn as nn
from einops import rearrange, einsum
import math
from cs336_basics.softmax import Softmax

class ScaledDotProductAttention(nn.Module):
    def __init__(self, Q,K,V,mask):
        super().__init__()
        self.Q = Q
        self.K = K
        self.V = V
        self.mask = mask

    def forward(self) -> torch.Tensor:
        """
         Args:
        Q (Float[Tensor, " ... queries d_k"]): Query tensor
        K (Float[Tensor, " ... keys d_k"]): Key tensor
        V (Float[Tensor, " ... values d_v"]): Values tensor
        mask (Bool[Tensor, " ... queries keys"] | None): Mask tensor
         Returns:
        Float[Tensor, " ... queries d_v"]: Output of SDPA
        """
        # 计算 Q @ K^T，得到 attention scores
        qTk = einsum(self.Q, self.K, "... queries d_k, ... keys d_k -> ... queries keys")

        # 缩放
        dk = self.K.shape[-1]
        scaled_qTk = qTk / math.sqrt(dk)

        # 应用 mask（如果有）
        # mask=False 的位置表示应该被屏蔽（设为 -inf）
        if self.mask is not None:
            scaled_qTk = scaled_qTk.masked_fill(~self.mask, -float('inf'))

        # Softmax 得到 attention weights
        softmax_qTk = Softmax().forward(scaled_qTk, dim=-1)

        # 用 attention weights 加权 V
        # softmax_qTk: [..., queries, keys]
        # V: [..., keys, d_v]  (keys == values)
        # 输出: [..., queries, d_v]
        return einsum(softmax_qTk, self.V, "... queries keys, ... keys d_v -> ... queries d_v")