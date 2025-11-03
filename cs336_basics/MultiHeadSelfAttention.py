import torch
import torch.nn as nn
from einops import rearrange
from cs336_basics.scaled_dot_product_attention import ScaledDotProductAttention
from cs336_basics.RotaryPositionalEmbedding import RotaryPositionalEmbedding
from cs336_basics.Linear import Linear


class MultiHeadSelfAttention(nn.Module):
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        max_seq_len: int = 2048,
        theta: float = 10000.0,
        use_rope: bool = False,
        device=None
    ):
        """
        Multi-Head Self-Attention with optional RoPE and causal masking.

        Args:
            d_model: Dimensionality of the model (input and output)
            num_heads: Number of attention heads
            max_seq_len: Maximum sequence length (for RoPE pre-computation)
            theta: RoPE theta parameter
            use_rope: Whether to use Rotary Position Embeddings
            device: Device to place the module on
        """
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.use_rope = use_rope

        # dk = dv = d_model / num_heads (following Vaswani et al., 2017)
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        self.d_k = d_model // num_heads
        self.d_v = d_model // num_heads

        # 投影矩阵: WQ, WK, WV ∈ R^(h*dk × d_model), WO ∈ R^(d_model × h*dv)
        # 使用自定义 Linear 层，权重形状: (d_out, d_in)
        self.q_proj = Linear(d_in=d_model, d_out=num_heads * self.d_k, device=device)
        self.k_proj = Linear(d_in=d_model, d_out=num_heads * self.d_k, device=device)
        self.v_proj = Linear(d_in=d_model, d_out=num_heads * self.d_v, device=device)
        self.output_proj = Linear(d_in=num_heads * self.d_v, d_out=d_model, device=device)

        # RoPE (如果使用)
        if use_rope:
            self.rope = RotaryPositionalEmbedding(
                theta=theta,
                d_k=self.d_k,
                max_seq_len=max_seq_len,
                device=device
            )

    def forward(
        self,
        x: torch.Tensor,
        token_positions: torch.Tensor = None,
        mask: torch.Tensor = None
    ) -> torch.Tensor:
        """
        Forward pass of Multi-Head Self-Attention.

        Args:
            x: Input tensor of shape [..., seq_len, d_model]
            token_positions: Token positions for RoPE, shape [..., seq_len]
            mask: Optional attention mask of shape [..., seq_len, seq_len]
                  If None, causal mask will be applied automatically

        Returns:
            Output tensor of shape [..., seq_len, d_model]
        """
        # 获取序列长度
        seq_len = x.shape[-2]

        # 1. 投影到 Q, K, V (三次矩阵乘法)
        # [..., seq_len, d_model] -> [..., seq_len, num_heads * d_k]
        Q = self.q_proj(x)
        K = self.k_proj(x)
        V = self.v_proj(x)

        # 2. 重塑为多头形式
        # [..., seq_len, num_heads * d_k] -> [..., num_heads, seq_len, d_k]
        Q = rearrange(Q, '... seq (heads d_k) -> ... heads seq d_k', heads=self.num_heads)
        K = rearrange(K, '... seq (heads d_k) -> ... heads seq d_k', heads=self.num_heads)
        V = rearrange(V, '... seq (heads d_v) -> ... heads seq d_v', heads=self.num_heads)

        # 3. 应用 RoPE (如果使用)
        # RoPE 应用到 Q 和 K，不应用到 V
        # head 维度作为 batch 维度处理
        if self.use_rope and token_positions is not None:
            Q = self.rope(Q, token_positions)
            K = self.rope(K, token_positions)

        # 4. 构造 causal mask (如果没有提供)
        if mask is None:
            # token i 只能关注位置 j <= i
            # mask[i, j] = True if j <= i else False
            causal_mask = torch.tril(
                torch.ones(seq_len, seq_len, device=x.device, dtype=torch.bool)
            )
            # 不需要手动扩展，ScaledDotProductAttention 会广播
            mask = causal_mask

        # 5. 应用 Scaled Dot-Product Attention
        # Q, K, V: [..., num_heads, seq_len, d_k/d_v]
        # mask 会自动广播到正确的形状
        attn = ScaledDotProductAttention(Q, K, V, mask)
        attn_output = attn.forward()  # [..., num_heads, seq_len, d_v]

        # 6. Concat heads
        # [..., num_heads, seq_len, d_v] -> [..., seq_len, num_heads * d_v]
        attn_output = rearrange(attn_output, '... heads seq d_v -> ... seq (heads d_v)')

        # 7. 输出投影
        # [..., seq_len, num_heads * d_v] -> [..., seq_len, d_model]
        output = self.output_proj(attn_output)

        return output
