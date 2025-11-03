import torch
import torch.nn as nn
from einops import rearrange, repeat

class RotaryPositionalEmbedding(nn.Module):
    def __init__(self, theta: float, d_k: int, max_seq_len: int, device=None):
        """
        初始化 Rotary Positional Embedding

        Args:
            theta: RoPE 的 base 参数（通常是 10000）
            d_k: 嵌入维度，必须是偶数
            max_seq_len: 最大序列长度
            device: PyTorch 设备
        """
        super().__init__()
        self.theta = theta
        self.d_k = d_k
        self.max_seq_len = max_seq_len

        # 计算频率：inv_freq[i] = theta^(-2i/d_k)
        # 对于维度对 (2i, 2i+1)，i = 0, 1, 2, ..., d_k//2 - 1
        inv_freq = 1.0 / (theta ** (torch.arange(0, d_k, 2, device=device).float() / d_k))
        self.register_buffer("inv_freq", inv_freq)

        # 预计算所有位置的 cos 和 sin 值
        t = torch.arange(max_seq_len, device=device).type_as(inv_freq)
        # freqs[m, i] = m * theta^(-2i/d_k)
        freqs = torch.outer(t, inv_freq)  # [max_seq_len, d_k//2]

        # 将频率重复两次以匹配完整的 d_k 维度
        # 使用 einops 的 repeat: 每个频率对应两个维度 (2i, 2i+1)
        emb = repeat(freqs, 'seq_len half_d -> seq_len (half_d two)', two=2)

        self.register_buffer("cos_cached", emb.cos())
        self.register_buffer("sin_cached", emb.sin())

    def forward(self, x: torch.Tensor, token_positions: torch.Tensor) -> torch.Tensor:
        """
        应用 Rotary Positional Embedding

        Args:
            x: [..., seq_len, d_k] 输入张量
            token_positions: [..., seq_len] 每个 token 的位置索引
        Returns:
            [..., seq_len, d_k] 应用 RoPE 后的张量
        """
        # 根据 token_positions 选择对应位置的 cos 和 sin 值
        cos = self.cos_cached[token_positions]  # [..., seq_len, d_k]
        sin = self.sin_cached[token_positions]  # [..., seq_len, d_k]

        # 使用 einops 将 x 重塑为成对的形式
        # [..., seq_len, d_k] -> [..., seq_len, d_k//2, 2]
        x_pairs = rearrange(x, '... (half_d two) -> ... half_d two', two=2)

        # 提取偶数和奇数索引的值
        x_even = x_pairs[..., 0]  # [..., seq_len, d_k//2]
        x_odd = x_pairs[..., 1]   # [..., seq_len, d_k//2]

        # 将 cos 和 sin 重塑为成对形式并提取第一个元素（每对值相同）
        cos_pairs = rearrange(cos, '... (half_d two) -> ... half_d two', two=2)
        sin_pairs = rearrange(sin, '... (half_d two) -> ... half_d two', two=2)

        cos_even = cos_pairs[..., 0]  # [..., seq_len, d_k//2]
        sin_even = sin_pairs[..., 0]  # [..., seq_len, d_k//2]

        # 应用旋转变换
        # x'_{2i} = x_{2i} * cos(θ) - x_{2i+1} * sin(θ)
        # x'_{2i+1} = x_{2i} * sin(θ) + x_{2i+1} * cos(θ)
        out_even = x_even * cos_even - x_odd * sin_even
        out_odd = x_even * sin_even + x_odd * cos_even

        # 使用 einops 重新组合: stack 然后 rearrange
        # [..., seq_len, d_k//2, 2] -> [..., seq_len, d_k]
        out_pairs = torch.stack([out_even, out_odd], dim=-1)  # [..., seq_len, d_k//2, 2]
        out = rearrange(out_pairs, '... half_d two -> ... (half_d two)') 

        return out